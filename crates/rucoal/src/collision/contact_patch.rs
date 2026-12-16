//! Contact patches: the polygons where two colliding shapes touch, expanded from the
//! contacts of a collision query.
//!
//! A contact patch lies in the plane through `Contact::pos` normal to `Contact::normal`.
//! Its vertices belong to that plane and to both shapes, so for two flat faces in contact
//! it is the overlap of the faces; for a strictly convex shape it is the contact point.

use super::collide::{check_pair, collision_supported, swaps};
use super::collision_data::{CollisionRequest, CollisionResult, Contact};
use super::collision_object::{AnyGeometryRef, CollisionGeometryRef, CollisionObject, NodeType};
use super::contact_patch_solver::ContactPatchSolver;
use crate::Error;
use crate::math::transform::construct_orthonormal_basis_from_vector;
use crate::math::{DUMMY_PRECISION, Transform3s, Vec2s, Vec3s};
use crate::narrowphase::support_functions::{ShapeRef, SupportOptions, get_shape_support_set};
use crate::traversal::AnyShapeRef;

/// Which way a contact patch or support set points.
///
/// A patch points from the first shape to the second ([`PatchDirection::Default`]).
/// [`PatchDirection::Inverted`] is for internal support sets of the second shape, which
/// share the frame of the patch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PatchDirection {
    /// Along the z-axis of the frame.
    #[default]
    Default,
    /// Against the z-axis of the frame.
    Inverted,
}

/// Convex polygon in a plane, stored counter-clockwise as 2D points of its frame.
///
/// For a patch with normal `n` and penetration depth `d`, each point `p` gives the witness
/// points `p - d/2 n` on the first shape and `p + d/2 n` on the second.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContactPatch {
    /// Frame of the polygon in world coordinates; its z-axis is the patch normal.
    pub tf: Transform3s,
    /// Direction of the patch.
    pub direction: PatchDirection,
    /// Signed distance between the shapes, in metres; negative when they overlap.
    pub penetration_depth: f64,
    points: Vec<Vec2s>,
}

/// A support set of a shape is stored as a contact patch: the polygon of the shape's
/// points furthest along the z-axis of the frame ([`PatchDirection::Default`]) or against
/// it ([`PatchDirection::Inverted`]).
pub type SupportSet = ContactPatch;

const EMPTY_PATCH: Error = Error::Runtime("Patch is empty.");

impl Default for ContactPatch {
    fn default() -> Self {
        Self::new(Self::DEFAULT_PREALLOCATED_SIZE)
    }
}

impl ContactPatch {
    /// Number of points reserved by default.
    pub const DEFAULT_PREALLOCATED_SIZE: usize = 12;

    /// Empty patch at the identity frame with room for `preallocated_size` points; it
    /// grows past that as needed.
    #[must_use]
    pub fn new(preallocated_size: usize) -> Self {
        Self {
            tf: Transform3s::identity(),
            direction: PatchDirection::Default,
            penetration_depth: 0.0,
            points: Vec::with_capacity(preallocated_size),
        }
    }

    /// Normal of the patch in world coordinates.
    #[must_use]
    pub fn get_normal(&self) -> Vec3s {
        let n = self.tf.rotation().column(2).into_owned();
        if self.direction == PatchDirection::Inverted {
            -n
        } else {
            n
        }
    }

    /// Number of points.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.points.len()
    }

    /// Adds the world point `point_3d`, projected onto the plane of the patch.
    pub fn add_point(&mut self, point_3d: &Vec3s) {
        let point = self.tf.inverse_transform(point_3d);
        self.points.push(Vec2s::new(point.x, point.y));
    }

    /// 2D point `p` of the frame in world coordinates.
    fn to_world(&self, p: &Vec2s) -> Vec3s {
        self.tf.transform(&Vec3s::new(p.x, p.y, 0.0))
    }

    /// Point `i` in world coordinates, or the last point if `i` is out of range.
    ///
    /// # Errors
    /// [`Error::Runtime`] if the patch is empty.
    pub fn get_point(&self, i: usize) -> Result<Vec3s, Error> {
        Ok(self.to_world(self.point(i)?))
    }

    /// Point `i` moved back onto the first shape, in world coordinates.
    ///
    /// # Errors
    /// [`Error::Runtime`] if the patch is empty.
    pub fn get_point_shape1(&self, i: usize) -> Result<Vec3s, Error> {
        Ok(self.get_point(i)? - (self.penetration_depth / 2.0) * self.get_normal())
    }

    /// Point `i` moved onto the second shape, in world coordinates.
    ///
    /// # Errors
    /// [`Error::Runtime`] if the patch is empty.
    pub fn get_point_shape2(&self, i: usize) -> Result<Vec3s, Error> {
        Ok(self.get_point(i)? + (self.penetration_depth / 2.0) * self.get_normal())
    }

    /// The 2D points.
    #[must_use]
    pub fn points(&self) -> &[Vec2s] {
        &self.points
    }

    /// The 2D points, to fill.
    pub const fn points_mut(&mut self) -> &mut Vec<Vec2s> {
        &mut self.points
    }

    /// 2D point `i`, or the last point if `i` is out of range.
    ///
    /// # Errors
    /// [`Error::Runtime`] if the patch is empty.
    pub fn point(&self, i: usize) -> Result<&Vec2s, Error> {
        self.points.get(i).or(self.points.last()).ok_or(EMPTY_PATCH)
    }

    /// 2D point `i`, or the last point if `i` is out of range, to change.
    ///
    /// # Errors
    /// [`Error::Runtime`] if the patch is empty.
    pub fn point_mut(&mut self, i: usize) -> Result<&mut Vec2s, Error> {
        let last = self.points.len().checked_sub(1).ok_or(EMPTY_PATCH)?;
        Ok(&mut self.points[i.min(last)])
    }

    /// Removes the points and resets the frame and depth; keeps the direction.
    pub fn clear(&mut self) {
        self.points.clear();
        self.tf.set_identity();
        self.penetration_depth = 0.0;
    }

    /// Whether both patches have the same normal, depth, direction and points within
    /// `tol`, whatever the order of the points and the frame's x and y axes.
    #[must_use]
    pub fn is_same(&self, other: &Self, tol: f64) -> bool {
        if !is_approx(&self.get_normal(), &other.get_normal(), tol) {
            return false;
        }
        if (self.penetration_depth - other.penetration_depth).abs() > tol {
            return false;
        }
        if self.direction != other.direction {
            return false;
        }
        if self.size() != other.size() {
            return false;
        }
        self.points.iter().all(|p| {
            let pi = self.to_world(p);
            other
                .points
                .iter()
                .any(|q| is_approx(&pi, &other.to_world(q), tol))
        })
    }
}

/// Fuzzy equality relative to the smaller norm, as Eigen's `isApprox`.
fn is_approx(a: &Vec3s, b: &Vec3s, prec: f64) -> bool {
    (a - b).norm_squared() <= prec * prec * a.norm_squared().min(b.norm_squared())
}

/// Sets the frame of `contact_patch` at `contact.pos` with z-axis `contact.normal`, its
/// depth and its default direction.
pub fn construct_contact_patch_frame_from_contact(
    contact: &Contact,
    contact_patch: &mut ContactPatch,
) {
    contact_patch.penetration_depth = contact.penetration_depth;
    contact_patch.tf.set_translation(contact.pos);
    contact_patch
        .tf
        .set_rotation(construct_orthonormal_basis_from_vector(&contact.normal));
    contact_patch.direction = PatchDirection::Default;
}

/// Contact patch query settings.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContactPatchRequest {
    /// Maximum number of patches, one per contact of the collision result.
    pub max_num_patch: usize,
    num_samples_curved_shapes: usize,
    patch_tolerance: f64,
}

impl Default for ContactPatchRequest {
    fn default() -> Self {
        Self::new(1, ContactPatch::DEFAULT_PREALLOCATED_SIZE, 1e-3)
    }
}

impl ContactPatchRequest {
    /// Request for up to `max_num_patch` patches, sampling `num_samples_curved_shapes`
    /// points on curved bases and keeping points within `patch_tolerance` metres of the
    /// separating plane.
    #[must_use]
    pub fn new(
        max_num_patch: usize,
        num_samples_curved_shapes: usize,
        patch_tolerance: f64,
    ) -> Self {
        let mut request = Self {
            max_num_patch,
            num_samples_curved_shapes: 0,
            patch_tolerance: 0.0,
        };
        request.set_num_samples_curved_shapes(num_samples_curved_shapes);
        request.set_patch_tolerance(patch_tolerance);
        request
    }

    /// Request with one patch per contact `collision_request` allows.
    #[must_use]
    pub fn from_collision_request(
        collision_request: &CollisionRequest,
        num_samples_curved_shapes: usize,
        patch_tolerance: f64,
    ) -> Self {
        Self::new(
            collision_request.num_max_contacts,
            num_samples_curved_shapes,
            patch_tolerance,
        )
    }

    /// Sets the number of points sampled on the circular bases of cones and cylinders when
    /// the normal is along their axis; at least 3.
    pub fn set_num_samples_curved_shapes(&mut self, num_samples_curved_shapes: usize) {
        self.num_samples_curved_shapes = num_samples_curved_shapes.max(3);
    }

    /// Points sampled on curved bases.
    #[must_use]
    pub const fn num_samples_curved_shapes(&self) -> usize {
        self.num_samples_curved_shapes
    }

    /// Sets the distance in metres below which a shape point counts as on the separating
    /// plane; a negative value sets the default fuzzy precision instead.
    pub const fn set_patch_tolerance(&mut self, patch_tolerance: f64) {
        self.patch_tolerance = if patch_tolerance < 0.0 {
            DUMMY_PRECISION
        } else {
            patch_tolerance
        };
    }

    /// Thickness of the separating plane in metres.
    #[must_use]
    pub const fn patch_tolerance(&self) -> f64 {
        self.patch_tolerance
    }
}

/// Contact patches found by a query.
///
/// Patches are kept between queries so their point storage is reused.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContactPatchResult {
    data: Vec<ContactPatch>,
    num_used: usize,
}

const NO_PATCH: Error = Error::InvalidArgument(
    "The number of contact patches is zero. No ContactPatch can be returned.",
);

impl Default for ContactPatchResult {
    fn default() -> Self {
        Self::new(&ContactPatchRequest::default())
    }
}

impl ContactPatchResult {
    /// Empty result sized for `request`.
    #[must_use]
    pub fn new(request: &ContactPatchRequest) -> Self {
        let mut result = Self {
            data: Vec::new(),
            num_used: 0,
        };
        result.set(request);
        result
    }

    /// Number of patches.
    #[must_use]
    pub const fn num_contact_patches(&self) -> usize {
        self.num_used
    }

    /// A cleared patch appended to the result; grows the storage past `max_num_patch` if
    /// needed.
    pub fn get_unused_contact_patch(&mut self) -> &mut ContactPatch {
        if self.num_used >= self.data.len() {
            let mut patch = self.data.last().cloned().unwrap_or_default();
            patch.clear();
            self.data.push(patch);
        }
        let patch = &mut self.data[self.num_used];
        patch.clear();
        self.num_used += 1;
        patch
    }

    /// Patch `i`, or the last patch if `i` is out of range.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if there are no patches.
    pub fn get_contact_patch(&self, i: usize) -> Result<&ContactPatch, Error> {
        let last = self.num_used.checked_sub(1).ok_or(NO_PATCH)?;
        Ok(&self.data[i.min(last)])
    }

    /// Patch `i`, or the last patch if `i` is out of range, to change.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if there are no patches.
    pub fn contact_patch_mut(&mut self, i: usize) -> Result<&mut ContactPatch, Error> {
        let last = self.num_used.checked_sub(1).ok_or(NO_PATCH)?;
        Ok(&mut self.data[i.min(last)])
    }

    /// The patches.
    #[must_use]
    pub fn contact_patches(&self) -> &[ContactPatch] {
        &self.data[..self.num_used]
    }

    /// Removes every patch, keeping the storage.
    pub fn clear(&mut self) {
        self.num_used = 0;
        for patch in &mut self.data {
            patch.clear();
        }
    }

    /// Sizes the storage for `request` and clears the result.
    pub fn set(&mut self, request: &ContactPatchRequest) {
        if self.data.len() < request.max_num_patch {
            self.data
                .resize_with(request.max_num_patch, ContactPatch::default);
        }
        for patch in &mut self.data {
            reserve_total(&mut patch.points, request.num_samples_curved_shapes());
        }
        self.clear();
    }

    /// Whether the storage fits `request`.
    #[must_use]
    pub fn check(&self, request: &ContactPatchRequest) -> bool {
        self.data.len() >= request.max_num_patch
            && self
                .data
                .iter()
                .all(|p| p.points.capacity() >= request.num_samples_curved_shapes())
    }

    /// Turns patches computed with the shapes swapped back to the caller's order: the
    /// frames are turned half a turn about their y-axis.
    pub fn swap_objects(&mut self) {
        for i in 0..self.num_used {
            let patch = &mut self.data[i];
            let r = patch.tf.rotation_mut();
            r.column_mut(0).neg_mut();
            r.column_mut(2).neg_mut();
            // Kept for parity: this flips point `i`, the patch index, once per point,
            // rather than every point once.
            let last = patch.points.len().saturating_sub(1);
            for _ in 0..patch.points.len() {
                patch.points[i.min(last)].x *= -1.0;
            }
        }
    }
}

/// Compares the patches in use.
impl PartialEq for ContactPatchResult {
    fn eq(&self, other: &Self) -> bool {
        self.contact_patches() == other.contact_patches()
    }
}

/// Reserves room for `total` elements in all, as C++ `reserve`.
pub(crate) fn reserve_total<T>(v: &mut Vec<T>, total: usize) {
    v.reserve(total.saturating_sub(v.len()));
}

/// Whether a contact patch query exists from node type `n1` to `n2`: for the pairs that
/// collide, and for any pair with an octree, whose query is not implemented.
fn patch_supported(n1: NodeType, n2: NodeType) -> bool {
    collision_supported(n1, n2) || n1 == NodeType::GeomOctree || n2 == NodeType::GeomOctree
}

/// Whether the pair needs swapping, or the error if no contact patch query exists for it.
fn check_patch_pair(o1: AnyGeometryRef<'_>, o2: AnyGeometryRef<'_>) -> Result<bool, Error> {
    check_pair("Collision", patch_supported, o1, o2).map_err(|e| match e {
        Error::UnsupportedPair {
            node_type1,
            node_type2,
            ..
        } => Error::UnsupportedContactPatchPair {
            lead: if swaps(o1, o2) {
                "Computing contact patches"
            } else {
                "Contact patch computation"
            },
            node_type1,
            node_type2,
        },
        e => e,
    })
}

/// Patch of a half-space or plane against the shape `s1` at `tf1`: the support set of
/// `s1` along the contact normal, or against it if `invert_shapes` (the plane is first).
fn compute_patch_plane_or_halfspace(
    invert_shapes: bool,
    s1: ShapeRef<'_>,
    tf1: &Transform3s,
    csolver: &mut ContactPatchSolver,
    contact: &Contact,
    contact_patch: &mut ContactPatch,
) {
    construct_contact_patch_frame_from_contact(contact, contact_patch);
    if is_strictly_convex(s1) {
        contact_patch.add_point(&contact.pos);
        return;
    }
    let rt = tf1.rotation().transpose();
    let support_set = &mut csolver.support_set_shape1;
    support_set
        .tf
        .set_rotation(rt * contact_patch.tf.rotation());
    support_set
        .tf
        .set_translation(rt * (contact_patch.tf.translation() - tf1.translation()));
    let k = usize::from(invert_shapes);
    support_set.direction = if invert_shapes {
        PatchDirection::Inverted
    } else {
        PatchDirection::Default
    };
    // The swept-sphere radius does not change the set yet; it is passed for when the
    // set keeps each point's offset to the support plane.
    get_shape_support_set(
        s1,
        support_set,
        &mut csolver.support_guess[k],
        &mut csolver.supports_data[k],
        csolver.num_samples_curved_shapes,
        csolver.patch_tolerance,
        SupportOptions::WithSweptSphere,
    );
    ContactPatchSolver::get_result(contact, support_set.points(), contact_patch);
}

/// Whether the support set of `s` in any direction is a single point.
pub(crate) const fn is_strictly_convex(s: ShapeRef<'_>) -> bool {
    matches!(s, ShapeRef::Sphere(_) | ShapeRef::Ellipsoid(_))
}

/// Patches of two shapes, one per contact up to `request.max_num_patch`.
#[expect(
    clippy::too_many_arguments,
    reason = "the contact patch query arguments plus the solver"
)]
fn shape_shape_contact_patch(
    s1: AnyShapeRef<'_>,
    tf1: &Transform3s,
    s2: AnyShapeRef<'_>,
    tf2: &Transform3s,
    collision_result: &CollisionResult,
    csolver: &mut ContactPatchSolver,
    request: &ContactPatchRequest,
    result: &mut ContactPatchResult,
) {
    for contact in collision_result
        .contacts()
        .iter()
        .take(request.max_num_patch)
    {
        let contact_patch = result.get_unused_contact_patch();
        // `None` is a plane or half-space.
        match (s1.as_convex(), s2.as_convex()) {
            (None, None) => {
                construct_contact_patch_frame_from_contact(contact, contact_patch);
                contact_patch.add_point(&contact.pos);
            }
            (Some(s1), None) => {
                csolver.set_support_guess(collision_result.query.cached_support_func_guess);
                compute_patch_plane_or_halfspace(false, s1, tf1, csolver, contact, contact_patch);
            }
            (None, Some(s2)) => {
                csolver.set_support_guess(collision_result.query.cached_support_func_guess);
                compute_patch_plane_or_halfspace(true, s2, tf2, csolver, contact, contact_patch);
            }
            (Some(s1), Some(s2)) => {
                csolver.set_support_guess(collision_result.query.cached_support_func_guess);
                csolver.compute_patch(s1, tf1, s2, tf2, contact, contact_patch);
            }
        }
    }
}

/// Patches of a mesh pair, or of a mesh or height field and a shape: the contact frame
/// and point only.
fn bvh_contact_patch(
    collision_result: &CollisionResult,
    request: &ContactPatchRequest,
    result: &mut ContactPatchResult,
) {
    for contact in collision_result
        .contacts()
        .iter()
        .take(request.max_num_patch)
    {
        let contact_patch = result.get_unused_contact_patch();
        construct_contact_patch_frame_from_contact(contact, contact_patch);
        contact_patch.add_point(&contact.pos);
    }
}

/// Patches of `o1` and `o2` in this order; the pair is supported.
#[expect(
    clippy::too_many_arguments,
    reason = "the contact patch query arguments plus the solver"
)]
fn dispatch(
    o1: AnyGeometryRef<'_>,
    tf1: &Transform3s,
    o2: AnyGeometryRef<'_>,
    tf2: &Transform3s,
    collision_result: &CollisionResult,
    csolver: &mut ContactPatchSolver,
    request: &ContactPatchRequest,
    result: &mut ContactPatchResult,
) {
    if !collision_result.is_collision() {
        return;
    }
    if let (AnyGeometryRef::Shape(s1), AnyGeometryRef::Shape(s2)) = (o1, o2) {
        shape_shape_contact_patch(s1, tf1, s2, tf2, collision_result, csolver, request, result);
    } else {
        bvh_contact_patch(collision_result, request, result);
    }
}

/// The query in the caller's order.
#[expect(
    clippy::too_many_arguments,
    reason = "the contact patch query arguments plus the solver and the swap"
)]
fn run(
    o1: AnyGeometryRef<'_>,
    tf1: &Transform3s,
    o2: AnyGeometryRef<'_>,
    tf2: &Transform3s,
    swap: bool,
    collision_result: &CollisionResult,
    csolver: &mut ContactPatchSolver,
    request: &ContactPatchRequest,
    result: &mut ContactPatchResult,
) -> Result<(), Error> {
    let (n1, n2) = (o1.node_type(), o2.node_type());
    if n1 == NodeType::GeomOctree || n2 == NodeType::GeomOctree {
        return Err(Error::UnsupportedContactPatchPair {
            lead: "Contact patch function",
            node_type1: n1,
            node_type2: n2,
        });
    }
    if swap {
        dispatch(o2, tf2, o1, tf1, collision_result, csolver, request, result);
        result.swap_objects();
    } else {
        dispatch(o1, tf1, o2, tf2, collision_result, csolver, request, result);
    }
    Ok(())
}

/// Contact patches of `o1` at `tf1` and `o2` at `tf2` from the contacts of
/// `collision_result`, which `collide` computed for them; written to `result`.
///
/// Does nothing without a collision or if `request.max_num_patch` is 0. Meshes and height
/// fields only get the contact point.
///
/// # Errors
/// [`Error::UnsupportedContactPatchPair`] for a pair of types without a contact patch
/// query, and for any pair with an octree that collides;
/// [`Error::InvalidArgument`] if a geometry lacks the data a query needs, see
/// [`AnyGeometryRef::missing_data`].
pub fn compute_contact_patch<'a, 'b>(
    o1: impl Into<CollisionGeometryRef<'a>>,
    tf1: &Transform3s,
    o2: impl Into<CollisionGeometryRef<'b>>,
    tf2: &Transform3s,
    collision_result: &CollisionResult,
    request: &ContactPatchRequest,
    result: &mut ContactPatchResult,
) -> Result<(), Error> {
    if !collision_result.is_collision() || request.max_num_patch == 0 {
        return Ok(());
    }
    result.set(request);
    let mut csolver = ContactPatchSolver::new(request);
    let (o1, o2) = (o1.into().geometry, o2.into().geometry);
    let swap = check_patch_pair(o1, o2)?;
    run(
        o1,
        tf1,
        o2,
        tf2,
        swap,
        collision_result,
        &mut csolver,
        request,
        result,
    )
}

/// [`compute_contact_patch`] of two objects at their poses.
///
/// # Errors
/// The errors of [`compute_contact_patch`].
pub fn compute_contact_patch_objects(
    o1: &CollisionObject<'_>,
    o2: &CollisionObject<'_>,
    collision_result: &CollisionResult,
    request: &ContactPatchRequest,
    result: &mut ContactPatchResult,
) -> Result<(), Error> {
    compute_contact_patch(
        o1.collision_geometry(),
        o1.transform(),
        o2.collision_geometry(),
        o2.transform(),
        collision_result,
        request,
        result,
    )
}

/// Contact patch query between two fixed geometries, checked once and run at any poses.
///
/// The solver persists between calls.
#[derive(Clone, Debug)]
pub struct ComputeContactPatch<'a> {
    o1: AnyGeometryRef<'a>,
    o2: AnyGeometryRef<'a>,
    swap_geoms: bool,
    /// Contact patch solver, set from the request on each call.
    pub csolver: ContactPatchSolver,
}

impl<'a> ComputeContactPatch<'a> {
    /// Query between `o1` and `o2`.
    ///
    /// # Errors
    /// [`Error::UnsupportedPair`] for a pair of types without a contact patch query;
    /// [`Error::InvalidArgument`] if a geometry lacks the data a query needs, see
    /// [`AnyGeometryRef::missing_data`].
    pub fn new(
        o1: impl Into<CollisionGeometryRef<'a>>,
        o2: impl Into<CollisionGeometryRef<'a>>,
    ) -> Result<Self, Error> {
        let (o1, o2) = (o1.into().geometry, o2.into().geometry);
        let swap_geoms = check_pair("Collision", patch_supported, o1, o2)?;
        Ok(Self {
            o1,
            o2,
            swap_geoms,
            csolver: ContactPatchSolver::default(),
        })
    }

    /// Patches of the geometries at `tf1` and `tf2`, as [`compute_contact_patch`].
    ///
    /// A colliding pair with an octree has no contact patch query and gets no patches
    /// without an error; use [`Self::try_call`] to get that error.
    pub fn call(
        &mut self,
        tf1: &Transform3s,
        tf2: &Transform3s,
        collision_result: &CollisionResult,
        request: &ContactPatchRequest,
        result: &mut ContactPatchResult,
    ) {
        // The only error is the missing query of octree pairs, which leaves no patches.
        let _ = self.try_call(tf1, tf2, collision_result, request, result);
    }

    /// [`Self::call`], with the error of [`compute_contact_patch`] for a colliding pair
    /// with an octree.
    ///
    /// # Errors
    /// [`Error::UnsupportedContactPatchPair`] for a colliding pair with an octree.
    pub fn try_call(
        &mut self,
        tf1: &Transform3s,
        tf2: &Transform3s,
        collision_result: &CollisionResult,
        request: &ContactPatchRequest,
        result: &mut ContactPatchResult,
    ) -> Result<(), Error> {
        self.csolver.set(request);
        if !collision_result.is_collision() || request.max_num_patch == 0 {
            return Ok(());
        }
        result.set(request);
        run(
            self.o1,
            tf1,
            self.o2,
            tf2,
            self.swap_geoms,
            collision_result,
            &mut self.csolver,
            request,
            result,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bv::obbrss::Obbrss;
    use crate::bvh::BvhModel;
    use crate::collision::collide;
    use crate::math::Matrix3s;
    use crate::shape::{Box, Halfspace, Sphere};

    fn collide_pair<'a>(
        o1: impl Into<CollisionGeometryRef<'a>>,
        tf1: &Transform3s,
        o2: impl Into<CollisionGeometryRef<'a>>,
        tf2: &Transform3s,
    ) -> CollisionResult {
        let mut req = CollisionRequest::default();
        let mut res = CollisionResult::default();
        collide(o1, tf1, o2, tf2, &mut req, &mut res).unwrap();
        res
    }

    fn sorted(mut pts: Vec<Vec3s>) -> Vec<Vec3s> {
        pts.sort_by(|p, q| (p.x, p.y).partial_cmp(&(q.x, q.y)).unwrap());
        pts
    }

    #[test]
    fn stacked_boxes_give_the_overlap_square() {
        let b = Box::new(1.0, 1.0, 1.0);
        let tf2 = Transform3s::from_translation(Vec3s::new(0.5, 0.5, 0.99));
        let res = collide_pair(&b, &Transform3s::identity(), &b, &tf2);
        let req = ContactPatchRequest::default();
        let mut patches = ContactPatchResult::new(&req);
        compute_contact_patch(
            &b,
            &Transform3s::identity(),
            &b,
            &tf2,
            &res,
            &req,
            &mut patches,
        )
        .unwrap();
        assert_eq!(patches.num_contact_patches(), 1);
        let p = patches.get_contact_patch(0).unwrap();
        assert!((p.penetration_depth + 0.01).abs() < 1e-9);
        assert!((p.get_normal() - Vec3s::z()).norm() < 1e-9);
        let got = sorted((0..p.size()).map(|i| p.get_point(i).unwrap()).collect());
        let want = sorted(vec![
            Vec3s::new(0.0, 0.0, 0.495),
            Vec3s::new(0.5, 0.0, 0.495),
            Vec3s::new(0.5, 0.5, 0.495),
            Vec3s::new(0.0, 0.5, 0.495),
        ]);
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).norm() < 1e-9, "{g} vs {w}");
        }
        let s1 = p.get_point_shape1(0).unwrap();
        assert!((s1.z - 0.5).abs() < 1e-9);
        let s2 = p.get_point_shape2(0).unwrap();
        assert!((s2.z - 0.49).abs() < 1e-9);
        assert!(p.is_same(p, 1e-9));
    }

    #[test]
    fn functor_matches_function_and_sphere_gives_a_point() {
        let bx = Box::new(1.0, 1.0, 1.0);
        let hs = Halfspace::new(Vec3s::z(), 0.0);
        let id = Transform3s::identity();
        let tf1 = Transform3s::from_translation(Vec3s::new(0.0, 0.0, 0.49));
        let res = collide_pair(&bx, &tf1, &hs, &id);
        let req = ContactPatchRequest::new(3, 12, 1e-3);
        let mut by_fn = ContactPatchResult::new(&req);
        compute_contact_patch(&bx, &tf1, &hs, &id, &res, &req, &mut by_fn).unwrap();
        assert_eq!(by_fn.get_contact_patch(0).unwrap().size(), 4);
        let mut functor = ComputeContactPatch::new(&bx, &hs).unwrap();
        let mut by_functor = ContactPatchResult::default();
        functor.call(&tf1, &id, &res, &req, &mut by_functor);
        assert_eq!(by_fn, by_functor);

        let sphere = Sphere::new(0.5);
        let res = collide_pair(&sphere, &tf1, &hs, &id);
        compute_contact_patch(&sphere, &tf1, &hs, &id, &res, &req, &mut by_fn).unwrap();
        assert_eq!(by_fn.get_contact_patch(0).unwrap().size(), 1);
    }

    #[test]
    fn mesh_and_shape_are_swapped_back() {
        let b = Box::new(1.0, 1.0, 1.0);
        let mut m = BvhModel::<Obbrss>::default();
        m.begin_model(0, 0).unwrap();
        m.base
            .add_triangle(
                &Vec3s::new(-1.0, -1.0, 0.0),
                &Vec3s::new(1.0, -1.0, 0.0),
                &Vec3s::new(0.0, 1.0, 0.0),
            )
            .unwrap();
        m.end_model().unwrap();
        let tf1 = Transform3s::from_translation(Vec3s::new(0.0, 0.0, 0.49));
        let res = collide_pair(&b, &tf1, &m, &Transform3s::identity());
        let req = ContactPatchRequest::default();
        let mut out = ContactPatchResult::default();
        compute_contact_patch(&b, &tf1, &m, &Transform3s::identity(), &res, &req, &mut out)
            .unwrap();
        let p = out.get_contact_patch(0).unwrap();
        assert_eq!(p.size(), 1);
        // The frame is built from the caller-order contact, then flipped by the swap back.
        assert!((p.get_normal() + res.contacts()[0].normal).norm() < 1e-12);
        assert!(ComputeContactPatch::new(&m, &m).is_ok());
    }

    #[test]
    fn height_field_and_shape_give_the_contact_point() {
        let heights = crate::math::MatrixXs::from_element(3, 3, 0.2);
        let hf = crate::hfield::HeightField::<Obbrss>::new(1.0, 1.0, &heights, 0.0).unwrap();
        let b = Box::new(0.2, 0.2, 0.2);
        let id = Transform3s::identity();
        let tf = Transform3s::from_translation(Vec3s::new(0.1, 0.1, 0.29));
        let res = collide_pair(&hf, &id, &b, &tf);
        let req = ContactPatchRequest::default();
        let mut out = ContactPatchResult::default();
        compute_contact_patch(&hf, &id, &b, &tf, &res, &req, &mut out).unwrap();
        let p = out.get_contact_patch(0).unwrap();
        assert_eq!(p.size(), 1);
        assert!((p.get_point(0).unwrap() - res.contacts()[0].pos).norm() < 1e-12);
        let res = collide_pair(&b, &tf, &hf, &id);
        compute_contact_patch(&b, &tf, &hf, &id, &res, &req, &mut out).unwrap();
        let p = out.get_contact_patch(0).unwrap();
        assert!((p.get_normal() + res.contacts()[0].normal).norm() < 1e-12);
        let t = crate::shape::TriangleP::new(Vec3s::zeros(), Vec3s::x(), Vec3s::y());
        assert!(ComputeContactPatch::new(&hf, &t).is_err());
    }

    #[test]
    fn requests_clamp_and_results_grow() {
        let mut r = ContactPatchRequest::default();
        assert_eq!((r.max_num_patch, r.num_samples_curved_shapes()), (1, 12));
        r.set_num_samples_curved_shapes(1);
        r.set_patch_tolerance(-1.0);
        assert_eq!(r.num_samples_curved_shapes(), 3);
        assert!((r.patch_tolerance() - DUMMY_PRECISION).abs() < f64::EPSILON);
        let c = ContactPatchRequest::from_collision_request(&CollisionRequest::default(), 5, 0.1);
        assert_eq!(c.max_num_patch, 1);

        let mut res = ContactPatchResult::new(&r);
        assert!(res.get_contact_patch(0).is_err());
        assert!(res.check(&r));
        res.get_unused_contact_patch()
            .add_point(&Vec3s::new(1.0, 2.0, 3.0));
        res.get_unused_contact_patch();
        assert_eq!(res.num_contact_patches(), 2);
        assert!(!res.check(&ContactPatchRequest::new(3, 12, 1e-3)));
        assert_eq!(
            res.get_contact_patch(0).unwrap().get_point(9).unwrap(),
            Vec3s::new(1.0, 2.0, 0.0)
        );
        assert!(res.get_contact_patch(1).unwrap().get_point(0).is_err());
        res.contact_patch_mut(0)
            .unwrap()
            .tf
            .set_rotation(Matrix3s::identity());
        res.swap_objects();
        let p = res.get_contact_patch(0).unwrap();
        assert_eq!(p.get_normal(), -Vec3s::z());
        assert_eq!(*p.point(0).unwrap(), Vec2s::new(-1.0, 2.0));
        res.clear();
        assert_eq!(res.num_contact_patches(), 0);
    }

    #[test]
    fn unsupported_pairs_are_rejected() {
        let b = Box::new(1.0, 1.0, 1.0);
        let m = BvhModel::<Obbrss>::default();
        let t = crate::shape::TriangleP::new(Vec3s::zeros(), Vec3s::x(), Vec3s::y());
        let mut res = CollisionResult::default();
        res.add_contact(Contact::default());
        let err = compute_contact_patch(
            &t,
            &Transform3s::identity(),
            &m,
            &Transform3s::identity(),
            &res,
            &ContactPatchRequest::default(),
            &mut ContactPatchResult::default(),
        )
        .unwrap_err();
        assert_eq!(
            err.to_string(),
            "Computing contact patches between node type GEOM_TRIANGLE and node type \
             BV_OBBRSS is not yet supported."
        );
        let err = compute_contact_patch(
            &m,
            &Transform3s::identity(),
            &t,
            &Transform3s::identity(),
            &res,
            &ContactPatchRequest::default(),
            &mut ContactPatchResult::default(),
        )
        .unwrap_err();
        assert_eq!(
            err.to_string(),
            "Contact patch computation between node type BV_OBBRSS and node type \
             GEOM_TRIANGLE is not yet supported."
        );
        assert_eq!(
            ComputeContactPatch::new(&t, &m).unwrap_err().to_string(),
            "Collision function between node type GEOM_TRIANGLE and node type BV_OBBRSS \
             is not yet supported."
        );
        assert!(ComputeContactPatch::new(&m, &t).is_err());
        assert!(ComputeContactPatch::new(&b, &m).is_ok());
    }
}
