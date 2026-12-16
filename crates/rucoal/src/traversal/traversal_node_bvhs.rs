//! Traversal nodes for pairs of triangle meshes: collision through triangle distance with
//! GJK, distance through the exact triangle-triangle distance.

use std::marker::PhantomData;

use super::traversal_node_base::{
    CollisionTraversalNode, DistanceTraversalNode, TraversalNode, TraversalStatistics,
};
use crate::Error;
use crate::bv::aabb::{self, Aabb};
use crate::bv::kdop::Kdop;
use crate::bv::kios::{self, Kios};
use crate::bv::obb::{self, Obb};
use crate::bv::obbrss::{self, Obbrss};
use crate::bv::rss::{self, Rss};
use crate::bvh::{Bv, BvhModel, BvhModelType};
use crate::collision::{
    CollisionRequest, CollisionRequestFlag, CollisionResult, Contact, DistanceRequest,
    DistanceResult, GeometryId, update_distance_lower_bound_from_bv,
    update_distance_lower_bound_from_leaf,
};
use crate::math::{DUMMY_PRECISION, Matrix3s, Transform3s, Vec3s};
use crate::narrowphase::distance::triangle_triangle::triangle_triangle_distance;
use crate::narrowphase::gjk_solver::GjkSolver;
use crate::narrowphase::intersect::{sqr_tri_distance, sqr_tri_distance_rt};
use crate::shape::TriangleP;

/// Marker: both objects are expressed in one frame, so their volumes are compared as
/// they are. Models are moved into the world frame before the traversal.
#[derive(Clone, Copy, Debug, Default)]
pub struct Aligned;

/// Marker: the volumes of the second object are placed in the frame of the first by a
/// relative transform at each test; the models stay untouched.
#[derive(Clone, Copy, Debug, Default)]
pub struct Oriented;

/// Bounding volume operations the BVH traversal needs.
pub trait TraversalBv: Bv {
    /// Size used to choose which tree to descend first.
    fn size(&self) -> f64;

    /// Whether the volumes overlap, with the security margin and break distance of
    /// `request`; writes a lower bound of the squared distance into `sqr_dist_lower_bound`.
    fn overlap_with_request(
        &self,
        other: &Self,
        request: &CollisionRequest,
        sqr_dist_lower_bound: &mut f64,
    ) -> bool;

    /// Distance between the volumes, 0 where the volume type does not compute it.
    fn distance(&self, other: &Self) -> f64;

    /// Lower bound of the distance between the volumes for a distance traversal: the
    /// distance, or -1 on overlap and the separating-axis bound otherwise for boxes.
    fn distance_lower_bound(&self, other: &Self) -> f64 {
        self.distance(other)
    }
}

/// Volumes that can be tested in different frames.
pub trait OrientedBv: TraversalBv {
    /// [`TraversalBv::overlap_with_request`] of `b1` placed at `(r, t)` and `b2`.
    fn overlap_relative(
        r: &Matrix3s,
        t: &Vec3s,
        b1: &Self,
        b2: &Self,
        request: &CollisionRequest,
        sqr_dist_lower_bound: &mut f64,
    ) -> bool;
}

/// Volumes whose distance can be computed in different frames.
pub trait OrientedDistanceBv: OrientedBv {
    /// Distance between `b1` and `b2` placed at `(r, t)`.
    fn distance_relative(r: &Matrix3s, t: &Vec3s, b1: &Self, b2: &Self) -> f64;
}

/// Lower bound of a box pair from the separating-axis test: -1 on overlap.
fn overlap_lower_bound(overlap: impl FnOnce(&CollisionRequest, &mut f64) -> bool) -> f64 {
    let mut sqr_dist_lower_bound = 0.0;
    let request = CollisionRequest::with_flag(CollisionRequestFlag::DISTANCE_LOWER_BOUND, 0);
    if overlap(&request, &mut sqr_dist_lower_bound) {
        -1.0
    } else {
        sqr_dist_lower_bound.sqrt()
    }
}

macro_rules! traversal_bv {
    ($($bv:ty),* $(,)?) => {$(
        impl TraversalBv for $bv {
            fn size(&self) -> f64 {
                <$bv>::size(self)
            }

            fn overlap_with_request(
                &self,
                other: &Self,
                request: &CollisionRequest,
                sqr_dist_lower_bound: &mut f64,
            ) -> bool {
                <$bv>::overlap_with_request(self, other, request, sqr_dist_lower_bound)
            }

            fn distance(&self, other: &Self) -> f64 {
                <$bv>::distance(self, other, None)
            }
        }
    )*};
}

traversal_bv!(Rss, Kios, Obbrss, Kdop<16>, Kdop<18>, Kdop<24>);

macro_rules! box_traversal_bv {
    ($($bv:ty),* $(,)?) => {$(
        impl TraversalBv for $bv {
            fn size(&self) -> f64 {
                <$bv>::size(self)
            }

            fn overlap_with_request(
                &self,
                other: &Self,
                request: &CollisionRequest,
                sqr_dist_lower_bound: &mut f64,
            ) -> bool {
                <$bv>::overlap_with_request(self, other, request, sqr_dist_lower_bound)
            }

            fn distance(&self, other: &Self) -> f64 {
                <$bv>::distance(self, other, None)
            }

            fn distance_lower_bound(&self, other: &Self) -> f64 {
                overlap_lower_bound(|request, sqr| {
                    <$bv>::overlap_with_request(self, other, request, sqr)
                })
            }
        }
    )*};
}

box_traversal_bv!(Aabb, Obb);

macro_rules! oriented_bv {
    ($($bv:ty => $module:ident),* $(,)?) => {$(
        impl OrientedBv for $bv {
            fn overlap_relative(
                r: &Matrix3s,
                t: &Vec3s,
                b1: &Self,
                b2: &Self,
                request: &CollisionRequest,
                sqr_dist_lower_bound: &mut f64,
            ) -> bool {
                $module::overlap_with_request(r, t, b1, b2, request, sqr_dist_lower_bound)
            }
        }
    )*};
}

oriented_bv!(Aabb => aabb, Obb => obb, Rss => rss, Kios => kios, Obbrss => obbrss);

macro_rules! oriented_distance_bv {
    ($($bv:ty => $module:ident),* $(,)?) => {$(
        impl OrientedDistanceBv for $bv {
            fn distance_relative(r: &Matrix3s, t: &Vec3s, b1: &Self, b2: &Self) -> f64 {
                $module::distance(r, t, b1, b2, None)
            }
        }
    )*};
}

oriented_distance_bv!(Rss => rss, Kios => kios, Obbrss => obbrss);

pub(crate) const MODEL1_NOT_TRIANGLES: Error =
    Error::InvalidArgument("model1 should be of type BVHModelType::BVH_MODEL_TRIANGLES.");
const MODEL2_NOT_TRIANGLES: Error =
    Error::InvalidArgument("model2 should be of type BVHModelType::BVH_MODEL_TRIANGLES.");

/// Fails unless `model` is a triangle mesh.
pub(crate) fn check_triangles<BV>(model: &BvhModel<BV>, error: Error) -> Result<(), Error> {
    if model.base.model_type() == BvhModelType::Triangles {
        Ok(())
    } else {
        Err(error)
    }
}

/// Moves the vertices of `model` into the frame of `tf` and rebuilds (or refits) its
/// hierarchy, then sets `tf` to the identity. Does nothing for an identity `tf`.
pub(crate) fn move_to_world<BV: Bv>(
    model: &mut BvhModel<BV>,
    tf: &mut Transform3s,
    use_refit: bool,
    refit_bottomup: bool,
) {
    if tf.is_identity(DUMMY_PRECISION) {
        return;
    }
    let Some(vertices) = model.base.vertices.clone() else {
        return;
    };
    let transformed: Vec<Vec3s> = vertices.iter().map(|p| tf.transform(p)).collect();
    // The sequence is valid for a built model, so its status codes are ignored.
    let _ = model.base.begin_replace_model();
    let _ = model.base.replace_sub_model(&transformed);
    let _ = model.end_replace_model(use_refit, refit_bottomup);
    tf.set_identity();
}

/// The three vertices of triangle `primitive_id` of `model`.
pub(crate) fn triangle_points<BV>(model: &BvhModel<BV>, primitive_id: usize) -> [Vec3s; 3] {
    let tri = model.base.triangles()[primitive_id];
    let vertices = model.base.vertices();
    [vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]]
}

/// Primitive index as stored in contacts and distance results.
pub(crate) fn primitive_index(primitive_id: usize) -> i32 {
    i32::try_from(primitive_id).unwrap_or(i32::MAX)
}

/// Tree structure of two BVH models.
macro_rules! bvh_bvh_tree {
    () => {
        fn is_first_node_leaf(&self, b: usize) -> bool {
            self.model1.get_bv(b).base.is_leaf()
        }

        fn is_second_node_leaf(&self, b: usize) -> bool {
            self.model2.get_bv(b).base.is_leaf()
        }

        /// Descends the first tree if the second node is a leaf, or if the first node is
        /// an inner node with the larger volume.
        fn first_over_second(&self, b1: usize, b2: usize) -> bool {
            let n1 = self.model1.get_bv(b1);
            let n2 = self.model2.get_bv(b2);
            let sz1 = n1.bv.size();
            let sz2 = n2.bv.size();
            let l1 = n1.base.is_leaf();
            let l2 = n2.base.is_leaf();
            l2 || (!l1 && (sz1 > sz2))
        }

        fn first_left_child(&self, b: usize) -> usize {
            self.model1.get_bv(b).base.left_child()
        }

        fn first_right_child(&self, b: usize) -> usize {
            self.model1.get_bv(b).base.right_child()
        }

        fn second_left_child(&self, b: usize) -> usize {
            self.model2.get_bv(b).base.left_child()
        }

        fn second_right_child(&self, b: usize) -> usize {
            self.model2.get_bv(b).base.right_child()
        }
    };
}

/// Pose of the second object in the frame of the first: `R = R1^T R2`,
/// `T = R1^T (T2 - T1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelativeTransformation {
    /// Rotation.
    pub r: Matrix3s,
    /// Translation.
    pub t: Vec3s,
}

impl Default for RelativeTransformation {
    fn default() -> Self {
        Self {
            r: Matrix3s::identity(),
            t: Vec3s::zeros(),
        }
    }
}

impl RelativeTransformation {
    /// Pose of `tf2` in the frame of `tf1`.
    #[must_use]
    pub fn new(tf1: &Transform3s, tf2: &Transform3s) -> Self {
        let r1t = tf1.rotation().transpose();
        Self {
            r: r1t * tf2.rotation(),
            t: r1t * (tf2.translation() - tf1.translation()),
        }
    }
}

/// Collision traversal of two triangle meshes.
///
/// [`Aligned`] works on models already moved into the world frame;
/// [`Oriented`] tests the volumes through the relative transform of the poses.
#[derive(Debug)]
pub struct MeshCollisionTraversalNode<'a, BV, RT> {
    /// First mesh.
    pub model1: &'a BvhModel<BV>,
    /// Second mesh.
    pub model2: &'a BvhModel<BV>,
    /// Pose of the first mesh.
    pub tf1: Transform3s,
    /// Pose of the second mesh.
    pub tf2: Transform3s,
    /// Collision request.
    pub request: &'a CollisionRequest,
    /// Result being filled.
    pub result: &'a mut CollisionResult,
    /// Test counters.
    pub stats: TraversalStatistics,
    /// Pose of the second mesh in the frame of the first; used by [`Oriented`] only.
    pub rt: RelativeTransformation,
    marker: PhantomData<RT>,
}

impl<'a, BV: Bv> MeshCollisionTraversalNode<'a, BV, Aligned> {
    /// Node for `model1` at `tf1` against `model2` at `tf2`; moves both models into the
    /// world frame (refitting instead of rebuilding if `use_refit`) and sets the poses to
    /// the identity.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] unless both models are triangle meshes.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the setup of the other node types"
    )]
    pub fn new(
        model1: &'a mut BvhModel<BV>,
        tf1: &mut Transform3s,
        model2: &'a mut BvhModel<BV>,
        tf2: &mut Transform3s,
        request: &'a CollisionRequest,
        result: &'a mut CollisionResult,
        use_refit: bool,
        refit_bottomup: bool,
    ) -> Result<Self, Error> {
        check_triangles(model1, MODEL1_NOT_TRIANGLES)?;
        check_triangles(model2, MODEL2_NOT_TRIANGLES)?;
        move_to_world(model1, tf1, use_refit, refit_bottomup);
        move_to_world(model2, tf2, use_refit, refit_bottomup);
        Ok(Self {
            model1,
            model2,
            tf1: *tf1,
            tf2: *tf2,
            request,
            result,
            stats: TraversalStatistics::default(),
            rt: RelativeTransformation::default(),
            marker: PhantomData,
        })
    }
}

impl<'a, BV: OrientedBv> MeshCollisionTraversalNode<'a, BV, Oriented> {
    /// Node for `model1` at `tf1` against `model2` at `tf2`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] unless both models are triangle meshes.
    pub fn new(
        model1: &'a BvhModel<BV>,
        tf1: &Transform3s,
        model2: &'a BvhModel<BV>,
        tf2: &Transform3s,
        request: &'a CollisionRequest,
        result: &'a mut CollisionResult,
    ) -> Result<Self, Error> {
        check_triangles(model1, MODEL1_NOT_TRIANGLES)?;
        check_triangles(model2, MODEL2_NOT_TRIANGLES)?;
        Ok(Self {
            model1,
            model2,
            tf1: *tf1,
            tf2: *tf2,
            request,
            result,
            stats: TraversalStatistics::default(),
            rt: RelativeTransformation::new(tf1, tf2),
            marker: PhantomData,
        })
    }
}

impl<BV: TraversalBv, RT> MeshCollisionTraversalNode<'_, BV, RT> {
    /// Updates the lower bound after a disjoint volume test.
    fn bv_disjoint_result(&mut self, disjoint: bool, sqr_dist_lower_bound: f64) -> bool {
        if disjoint {
            update_distance_lower_bound_from_bv(self.result, sqr_dist_lower_bound);
        }
        disjoint
    }

    /// Collision of the triangles of leaves `b1` and `b2` in their poses, with a fresh
    /// solver per leaf.
    fn leaf_collides_impl(&mut self, b1: usize, b2: usize, sqr_dist_lower_bound: &mut f64) {
        if self.stats.enable_statistics {
            self.stats.num_leaf_tests += 1;
        }
        let primitive_id1 = self.model1.get_bv(b1).base.primitive_id();
        let primitive_id2 = self.model2.get_bv(b2).base.primitive_id();
        let [p1, p2, p3] = triangle_points(self.model1, primitive_id1);
        let [q1, q2, q3] = triangle_points(self.model2, primitive_id2);
        let tri1 = TriangleP::new(p1, p2, p3);
        let tri2 = TriangleP::new(q1, q2, q3);

        let mut solver = GjkSolver::from_collision_request(self.request);
        let (distance, p1, p2, normal) =
            triangle_triangle_distance(&tri1, &self.tf1, &tri2, &self.tf2, &mut solver);
        let dist_to_collision = distance - self.request.security_margin;
        update_distance_lower_bound_from_leaf(self.result, dist_to_collision, p1, p2, normal);
        if dist_to_collision <= self.request.query.collision_distance_threshold {
            *sqr_dist_lower_bound = 0.0;
            if self.result.num_contacts() < self.request.num_max_contacts {
                self.result.add_contact(Contact::from_points(
                    primitive_index(primitive_id1),
                    primitive_index(primitive_id2),
                    p1,
                    p2,
                    normal,
                    distance,
                ));
            }
        } else {
            *sqr_dist_lower_bound = dist_to_collision * dist_to_collision;
        }
    }
}

impl<BV: TraversalBv, RT> TraversalNode for MeshCollisionTraversalNode<'_, BV, RT> {
    bvh_bvh_tree!();
}

/// Shared parts of the collision node interface.
macro_rules! collision_result_access {
    () => {
        fn result(&self) -> &CollisionResult {
            self.result
        }

        fn result_mut(&mut self) -> &mut CollisionResult {
            self.result
        }

        fn can_stop(&self) -> bool {
            self.request.is_satisfied(self.result)
        }
    };
}
pub(crate) use collision_result_access;

impl<BV: TraversalBv> CollisionTraversalNode for MeshCollisionTraversalNode<'_, BV, Aligned> {
    fn bv_disjoints(&mut self, b1: usize, b2: usize, sqr_dist_lower_bound: &mut f64) -> bool {
        if self.stats.enable_statistics {
            self.stats.num_bv_tests += 1;
        }
        let disjoint = !self.model1.get_bv(b1).bv.overlap_with_request(
            &self.model2.get_bv(b2).bv,
            self.request,
            sqr_dist_lower_bound,
        );
        self.bv_disjoint_result(disjoint, *sqr_dist_lower_bound)
    }

    fn leaf_collides(
        &mut self,
        b1: usize,
        b2: usize,
        sqr_dist_lower_bound: &mut f64,
    ) -> Result<(), Error> {
        self.leaf_collides_impl(b1, b2, sqr_dist_lower_bound);
        Ok(())
    }

    collision_result_access!();
}

impl<BV: OrientedBv> CollisionTraversalNode for MeshCollisionTraversalNode<'_, BV, Oriented> {
    /// Tests the volume of `b2` placed by the relative transform against that of `b1`.
    fn bv_disjoints(&mut self, b1: usize, b2: usize, sqr_dist_lower_bound: &mut f64) -> bool {
        if self.stats.enable_statistics {
            self.stats.num_bv_tests += 1;
        }
        let disjoint = !BV::overlap_relative(
            &self.rt.r,
            &self.rt.t,
            &self.model2.get_bv(b2).bv,
            &self.model1.get_bv(b1).bv,
            self.request,
            sqr_dist_lower_bound,
        );
        self.bv_disjoint_result(disjoint, *sqr_dist_lower_bound)
    }

    fn leaf_collides(
        &mut self,
        b1: usize,
        b2: usize,
        sqr_dist_lower_bound: &mut f64,
    ) -> Result<(), Error> {
        self.leaf_collides_impl(b1, b2, sqr_dist_lower_bound);
        Ok(())
    }

    collision_result_access!();
}

/// Distance traversal of two triangle meshes.
///
/// [`Aligned`] works on models already moved into the world frame; [`Oriented`] computes
/// in the frame of the first mesh and moves the nearest points to the world frame at the
/// end.
#[derive(Debug)]
pub struct MeshDistanceTraversalNode<'a, BV, RT> {
    /// First mesh.
    pub model1: &'a BvhModel<BV>,
    /// Second mesh.
    pub model2: &'a BvhModel<BV>,
    /// Pose of the first mesh.
    pub tf1: Transform3s,
    /// Pose of the second mesh.
    pub tf2: Transform3s,
    /// Distance request.
    pub request: DistanceRequest,
    /// Result being filled.
    pub result: &'a mut DistanceResult,
    /// Test counters.
    pub stats: TraversalStatistics,
    /// Relative error of the stopping test, taken from a default request and not from
    /// `request`.
    pub rel_err: f64,
    /// Absolute error of the stopping test, in metres; see `rel_err`.
    pub abs_err: f64,
    /// Pose of the second mesh in the frame of the first; used by [`Oriented`] only.
    pub rt: RelativeTransformation,
    /// Whether this traversal wrote the result.
    updated_result: bool,
    marker: PhantomData<RT>,
}

impl<'a, BV, RT> MeshDistanceTraversalNode<'a, BV, RT> {
    fn with_models(
        model1: &'a BvhModel<BV>,
        tf1: Transform3s,
        model2: &'a BvhModel<BV>,
        tf2: Transform3s,
        request: &DistanceRequest,
        result: &'a mut DistanceResult,
        rt: RelativeTransformation,
    ) -> Self {
        let defaults = DistanceRequest::default();
        Self {
            model1,
            model2,
            tf1,
            tf2,
            request: *request,
            result,
            stats: TraversalStatistics::default(),
            rel_err: defaults.rel_err,
            abs_err: defaults.abs_err,
            rt,
            updated_result: false,
            marker: PhantomData,
        }
    }

    /// Writes a leaf distance into the result if it is smaller.
    fn update_result(&mut self, distance: f64, b1: usize, b2: usize, p1: Vec3s, p2: Vec3s) {
        if self.result.min_distance > distance {
            self.updated_result = true;
        }
        // The normal is not computed for mesh pairs.
        let normal = Vec3s::repeat(f64::NAN);
        self.result.update_with_points(
            distance,
            primitive_index(b1),
            primitive_index(b2),
            p1,
            p2,
            normal,
        );
    }
}

impl<'a, BV: Bv> MeshDistanceTraversalNode<'a, BV, Aligned> {
    /// Node for `model1` at `tf1` against `model2` at `tf2`; moves both models into the
    /// world frame (refitting instead of rebuilding if `use_refit`) and sets the poses to
    /// the identity.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] unless both models are triangle meshes.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the setup of the other node types"
    )]
    pub fn new(
        model1: &'a mut BvhModel<BV>,
        tf1: &mut Transform3s,
        model2: &'a mut BvhModel<BV>,
        tf2: &mut Transform3s,
        request: &DistanceRequest,
        result: &'a mut DistanceResult,
        use_refit: bool,
        refit_bottomup: bool,
    ) -> Result<Self, Error> {
        check_triangles(model1, MODEL1_NOT_TRIANGLES)?;
        check_triangles(model2, MODEL2_NOT_TRIANGLES)?;
        move_to_world(model1, tf1, use_refit, refit_bottomup);
        move_to_world(model2, tf2, use_refit, refit_bottomup);
        Ok(Self::with_models(
            model1,
            *tf1,
            model2,
            *tf2,
            request,
            result,
            RelativeTransformation::default(),
        ))
    }
}

impl<'a, BV: OrientedDistanceBv> MeshDistanceTraversalNode<'a, BV, Oriented> {
    /// Node for `model1` at `tf1` against `model2` at `tf2`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] unless both models are triangle meshes.
    pub fn new(
        model1: &'a BvhModel<BV>,
        tf1: &Transform3s,
        model2: &'a BvhModel<BV>,
        tf2: &Transform3s,
        request: &DistanceRequest,
        result: &'a mut DistanceResult,
    ) -> Result<Self, Error> {
        check_triangles(model1, MODEL1_NOT_TRIANGLES)?;
        check_triangles(model2, MODEL2_NOT_TRIANGLES)?;
        Ok(Self::with_models(
            model1,
            *tf1,
            model2,
            *tf2,
            request,
            result,
            RelativeTransformation::new(tf1, tf2),
        ))
    }
}

/// Stopping test of distance traversals: skip a pair whose lower bound `c` cannot improve
/// `min_distance` beyond the errors.
pub(crate) fn distance_can_stop(c: f64, min_distance: f64, rel_err: f64, abs_err: f64) -> bool {
    (c >= min_distance - abs_err) && (c * (1.0 + rel_err) >= min_distance)
}

impl<BV: TraversalBv> TraversalNode for MeshDistanceTraversalNode<'_, BV, Aligned> {
    bvh_bvh_tree!();
}

impl<BV: OrientedDistanceBv> TraversalNode for MeshDistanceTraversalNode<'_, BV, Oriented> {
    /// Seeds the result with the distance between the first triangles of both meshes.
    fn preprocess(&mut self) -> Result<(), Error> {
        let init_tri1 = triangle_points(self.model1, 0);
        let init_tri2 = triangle_points(self.model2, 0);
        let (d2, p1, p2) = sqr_tri_distance_rt(&init_tri1, &init_tri2, &self.rt.r, &self.rt.t);
        self.update_result(d2.sqrt(), 0, 0, p1, p2);
        Ok(())
    }

    /// Moves the nearest points from the frame of the first mesh to the world frame if
    /// they came from these meshes: written by this traversal, or recorded for them by an
    /// earlier query into the same result.
    fn postprocess(&mut self) {
        let from_models = self.result.o1 == Some(GeometryId::of(self.model1))
            && self.result.o2 == Some(GeometryId::of(self.model2));
        if self.request.enable_nearest_points && (self.updated_result || from_models) {
            let [p0, p1] = self.result.nearest_points;
            self.result.nearest_points = [self.tf1.transform(&p0), self.tf1.transform(&p1)];
        }
    }

    bvh_bvh_tree!();
}

impl<BV: TraversalBv> DistanceTraversalNode for MeshDistanceTraversalNode<'_, BV, Aligned> {
    fn bv_distance_lower_bound(&mut self, b1: usize, b2: usize) -> f64 {
        if self.stats.enable_statistics {
            self.stats.num_bv_tests += 1;
        }
        self.model1
            .get_bv(b1)
            .bv
            .distance_lower_bound(&self.model2.get_bv(b2).bv)
    }

    fn leaf_compute_distance(&mut self, b1: usize, b2: usize) -> Result<(), Error> {
        if self.stats.enable_statistics {
            self.stats.num_leaf_tests += 1;
        }
        let primitive_id1 = self.model1.get_bv(b1).base.primitive_id();
        let primitive_id2 = self.model2.get_bv(b2).base.primitive_id();
        let t1 = triangle_points(self.model1, primitive_id1);
        let t2 = triangle_points(self.model2, primitive_id2);
        let (d2, p1, p2) = sqr_tri_distance(&t1, &t2);
        self.update_result(d2.sqrt(), primitive_id1, primitive_id2, p1, p2);
        Ok(())
    }

    fn can_stop(&self, c: f64) -> bool {
        distance_can_stop(c, self.result.min_distance, self.rel_err, self.abs_err)
    }
}

impl<BV: OrientedDistanceBv> DistanceTraversalNode for MeshDistanceTraversalNode<'_, BV, Oriented> {
    fn bv_distance_lower_bound(&mut self, b1: usize, b2: usize) -> f64 {
        if self.stats.enable_statistics {
            self.stats.num_bv_tests += 1;
        }
        BV::distance_relative(
            &self.rt.r,
            &self.rt.t,
            &self.model1.get_bv(b1).bv,
            &self.model2.get_bv(b2).bv,
        )
    }

    fn leaf_compute_distance(&mut self, b1: usize, b2: usize) -> Result<(), Error> {
        if self.stats.enable_statistics {
            self.stats.num_leaf_tests += 1;
        }
        let primitive_id1 = self.model1.get_bv(b1).base.primitive_id();
        let primitive_id2 = self.model2.get_bv(b2).base.primitive_id();
        let t1 = triangle_points(self.model1, primitive_id1);
        let t2 = triangle_points(self.model2, primitive_id2);
        let (d2, p1, p2) = sqr_tri_distance_rt(&t1, &t2, &self.rt.r, &self.rt.t);
        self.update_result(d2.sqrt(), primitive_id1, primitive_id2, p1, p2);
        Ok(())
    }

    fn can_stop(&self, c: f64) -> bool {
        distance_can_stop(c, self.result.min_distance, self.rel_err, self.abs_err)
    }
}
