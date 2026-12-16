//! Collision traversal of a height field against a shape.
//!
//! Each cell is split along its diagonal into two triangular prisms, tested against the
//! shape with GJK and EPA. Contacts on the sides of a prism inside the field are moved
//! onto the nearest face of the cell that can touch the shape.

use std::sync::Arc;

use super::collision_node::collide;
use super::shape_shape_func::AsShapeRef;
use super::traversal_node_base::{CollisionTraversalNode, TraversalNode, TraversalStatistics};
use super::traversal_node_bvhs::collision_result_access;
use crate::Error;
use crate::collision::{
    CollisionGeometry, CollisionRequest, CollisionResult, Contact, NONE,
    update_distance_lower_bound_from_bv, update_distance_lower_bound_from_leaf,
};
use crate::hfield::{HeightField, HeightFieldBv, HfNode, face_orientation};
use crate::math::{DUMMY_PRECISION, GjkInitialGuess, Transform3s, Triangle, Vec3s, mat3_mul_vec};
use crate::narrowphase::gjk_solver::GjkSolver;
use crate::narrowphase::intersect::project_triangle;
use crate::narrowphase::support_functions::{ShapeRef, SupportOptions, get_support, normalized};
use crate::shape::Plane;
use crate::shape::convex::Convex;
use crate::shape::geometric_shapes_utility::ComputeBv;

/// Face bits of the first prism of a cell (corners at the first column or row).
mod part1 {
    pub(super) const BOTTOM: i32 = 0;
    pub(super) const TOP: i32 = 1;
    pub(super) const WEST: i32 = 2;
    pub(super) const NORTH: i32 = 8;
}

/// Face bits of the second prism of a cell (corners at the last column or row).
mod part2 {
    pub(super) const BOTTOM: i32 = 0;
    pub(super) const TOP: i32 = 1;
    pub(super) const SOUTH: i32 = 2;
    pub(super) const EAST: i32 = 8;
}

/// The two prisms of the cell of leaf `node`, each with the bits of its faces that can
/// report contacts.
pub(crate) fn build_convex_triangles<BV: HeightFieldBv>(
    node: &HfNode<BV>,
    model: &HeightField<BV>,
) -> Result<[(Convex<Triangle>, i32); 2], Error> {
    let heights = model.heights();
    let (x_grid, y_grid) = (model.x_grid(), model.y_grid());
    let min_height = model.min_height();
    let (x_id, y_id) = (node.base.x_id, node.base.y_id);
    let (x0, x1, y0, y1) = (
        x_grid[x_id],
        x_grid[x_id + 1],
        y_grid[y_id],
        y_grid[y_id + 1],
    );
    let cell = |i: usize, j: usize| heights[(y_id + i, x_id + j)];
    let active = node.base.contact_active_faces;
    let (mut faces1, mut faces2) = (0, 0);
    if active & face_orientation::TOP != 0 {
        faces1 |= part1::TOP;
        faces2 |= part2::TOP;
    }
    if active & face_orientation::BOTTOM != 0 {
        faces1 |= part1::BOTTOM;
        faces2 |= part2::BOTTOM;
    }
    if active & face_orientation::WEST != 0 {
        faces1 |= part1::WEST;
    }
    if active & face_orientation::NORTH != 0 {
        faces1 |= part1::NORTH;
    }
    if active & face_orientation::EAST != 0 {
        faces2 |= part2::EAST;
    }
    if active & face_orientation::SOUTH != 0 {
        faces2 |= part2::SOUTH;
    }
    let t = Triangle::new;
    let convex1 = Convex::new(
        Arc::new(vec![
            Vec3s::new(x0, y0, min_height),
            Vec3s::new(x0, y1, min_height),
            Vec3s::new(x1, y0, min_height),
            Vec3s::new(x0, y0, cell(0, 0)),
            Vec3s::new(x0, y1, cell(1, 0)),
            Vec3s::new(x1, y0, cell(0, 1)),
        ]),
        Arc::new(vec![
            t(0, 2, 1), // bottom
            t(3, 4, 5), // top
            t(0, 1, 3), // west
            t(3, 1, 4),
            t(1, 2, 5), // south-east
            t(1, 5, 4),
            t(0, 5, 2), // north
            t(5, 0, 3),
        ]),
    )?;
    let convex2 = Convex::new(
        Arc::new(vec![
            Vec3s::new(x0, y1, min_height),
            Vec3s::new(x1, y1, min_height),
            Vec3s::new(x1, y0, min_height),
            Vec3s::new(x0, y1, cell(1, 0)),
            Vec3s::new(x1, y1, cell(1, 1)),
            Vec3s::new(x1, y0, cell(0, 1)),
        ]),
        Arc::new(vec![
            t(2, 1, 0), // bottom
            t(3, 4, 5), // top
            t(0, 1, 3), // south
            t(3, 1, 4),
            t(0, 5, 2), // north-west
            t(0, 3, 5),
            t(1, 2, 5), // east
            t(4, 1, 2),
        ]),
    )?;
    Ok([(convex1, faces1), (convex2, faces2)])
}

/// Projection of `point` onto the triangle `a b c`.
fn project_onto_triangle(a: &Vec3s, b: &Vec3s, c: &Vec3s, point: &Vec3s) -> Vec3s {
    let w = project_triangle(a, b, c, point).parameterization;
    w[0] * a + w[1] * b + w[2] * c
}

fn triangle_points(triangle: &Triangle, points: &[Vec3s]) -> [Vec3s; 3] {
    [
        points[triangle[0]],
        points[triangle[1]],
        points[triangle[2]],
    ]
}

/// Unit normal of `triangle`, counter-clockwise outward.
fn triangle_normal(triangle: &Triangle, points: &[Vec3s]) -> Vec3s {
    let [a, b, c] = triangle_points(triangle, points);
    normalized(&(b - a).cross(&(c - a)))
}

fn project_point_on_triangle(point: &Vec3s, triangle: &Triangle, points: &[Vec3s]) -> Vec3s {
    let [a, b, c] = triangle_points(triangle, points);
    project_onto_triangle(&a, &b, &c, point)
}

/// Distance of `point` to `triangle`; infinite for a triangle without area, such as a side
/// of a cell whose corners lie at the minimal height, so such a face is never the nearest.
fn distance_to_triangle(point: &Vec3s, triangle: &Triangle, points: &[Vec3s]) -> f64 {
    let [a, b, c] = triangle_points(triangle, points);
    let projection = project_triangle(&a, &b, &c, point);
    if projection.sqr_distance < 0.0 {
        return f64::INFINITY;
    }
    let w = projection.parameterization;
    (w[0] * a + w[1] * b + w[2] * c - point).norm()
}

/// Distance of `point` to face `face_id` of a prism (the triangle itself for the bottom and
/// top, the nearer of its two triangles for a side) and the index of that triangle.
fn distance_to_face(
    face_id: usize,
    point: &Vec3s,
    polygons: &[Triangle],
    points: &[Vec3s],
) -> (f64, usize) {
    if face_id <= 1 {
        return (
            distance_to_triangle(point, &polygons[face_id], points),
            face_id,
        );
    }
    let d1 = distance_to_triangle(point, &polygons[face_id], points);
    let d2 = distance_to_triangle(point, &polygons[face_id + 1], points);
    if d1 > d2 {
        (d2, face_id + 1)
    } else {
        (d1, face_id)
    }
}

/// Result of a prism-shape test: distance, witness points on the prism and the shape, the
/// normal, and the normal of the face the contact was moved onto.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PrismContact {
    pub(crate) distance: f64,
    pub(crate) c1: Vec3s,
    pub(crate) c2: Vec3s,
    pub(crate) normal: Vec3s,
    pub(crate) face_normal: Vec3s,
    pub(crate) on_bin_side: bool,
}

/// Finds the active face of the prism nearest to the prism witness point; on collision,
/// moves the contact onto that face, with the depth of the shape below it. Returns whether
/// the witness point lies on none of the active faces.
fn bin_correction(
    convex: &Convex<Triangle>,
    convex_active_faces: i32,
    shape: ShapeRef<'_>,
    shape_pose: &Transform3s,
    contact: &mut PrismContact,
    is_collision: bool,
) -> Result<(), Error> {
    const PREC: f64 = 1e-12;
    let points = convex.base.points.as_deref().map_or(&[][..], Vec::as_slice);
    let polygons = convex.polygons.as_deref().map_or(&[][..], Vec::as_slice);
    let mut on_bin_side = true;
    let mut active_faces = vec![0, 1];
    if convex_active_faces & 2 != 0 {
        active_faces.push(2);
    }
    if convex_active_faces & 4 != 0 {
        active_faces.push(4);
    }
    if convex_active_faces & 8 != 0 {
        active_faces.push(6);
    }
    let mut face_triangle = Triangle::default();
    let mut shortest_distance_to_face = f64::MAX;
    contact.face_normal = contact.normal;
    for active_face in active_faces {
        let (distance_to_face, closest_face_id) =
            distance_to_face(active_face, &contact.c1, polygons, points);
        if distance_to_face <= PREC {
            on_bin_side = false;
            face_triangle = polygons[closest_face_id];
            break;
        } else if distance_to_face < shortest_distance_to_face {
            face_triangle = polygons[closest_face_id];
            shortest_distance_to_face = distance_to_face;
        }
    }
    contact.on_bin_side = on_bin_side;
    if is_collision {
        if !face_triangle.is_valid() {
            return Err(Error::Runtime("face_triangle is not initialized"));
        }
        let face_point_a = points[face_triangle[0]];
        let face_normal = triangle_normal(&face_triangle, points);
        let mut hint = 0;
        // The depth below the face counts the swept-sphere radius of the shape.
        let local_support = get_support(
            shape,
            &-(shape_pose.rotation().transpose() * face_normal),
            &mut hint,
            SupportOptions::WithSweptSphere,
        );
        let support =
            mat3_mul_vec(shape_pose.rotation(), &local_support) + shape_pose.translation();
        let projection_plane = Plane::new(face_normal, face_normal.dot(&face_point_a));
        let distance_support_projection_plane = projection_plane.signed_distance(&support);
        let projected_support = support - distance_support_projection_plane * face_normal;
        contact.c1 = project_point_on_triangle(&projected_support, &face_triangle, points);
        contact.c2 = contact.c1 + distance_support_projection_plane * face_normal;
        contact.normal = face_normal;
        contact.face_normal = face_normal;
        contact.distance = -distance_support_projection_plane.abs();
    }
    Ok(())
}

/// Distance between the prism at `tf1` and `shape` at `tf2`, whose local box has centre
/// `shape_aabb_center` if computed, with the contact moved onto the prism's active faces;
/// whether they collide.
#[expect(
    clippy::too_many_arguments,
    reason = "the solver, the request, the prism with its faces and the posed shape"
)]
fn prism_distance(
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    convex: &Convex<Triangle>,
    active_faces: i32,
    tf1: &Transform3s,
    shape: ShapeRef<'_>,
    shape_aabb_center: Option<Vec3s>,
    tf2: &Transform3s,
) -> Result<(bool, PrismContact), Error> {
    if solver.gjk_initial_guess == GjkInitialGuess::BoundingVolumeGuess {
        let mut prism = CollisionGeometry::default();
        prism.compute_local_aabb((&convex.base).into())?;
        solver.aabb_local_centers = shape_aabb_center.map(|c| [prism.aabb_center, c]);
    }
    // The penetration is always computed, as the prisms are compared by it.
    let d = solver.shape_distance(ShapeRef::Convex(&convex.base), tf1, shape, tf2, true)?;
    let collision =
        d.distance - request.security_margin <= request.query.collision_distance_threshold;
    let mut contact = PrismContact {
        distance: d.distance,
        c1: d.p1,
        c2: d.p2,
        normal: d.normal,
        face_normal: d.normal,
        on_bin_side: true,
    };
    bin_correction(convex, active_faces, shape, tf2, &mut contact, collision)?;
    Ok((collision, contact))
}

/// Collision test of a cell's two prisms at `tf1` against `shape` at `tf2`, whose local
/// box has centre `shape_aabb_center` if computed: the deeper colliding prism, else the
/// nearer.
pub(crate) fn prisms_shape_distance(
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    prisms: &[(Convex<Triangle>, i32); 2],
    tf1: &Transform3s,
    shape: ShapeRef<'_>,
    shape_aabb_center: Option<Vec3s>,
    tf2: &Transform3s,
) -> Result<(bool, PrismContact), Error> {
    let [(convex1, faces1), (convex2, faces2)] = prisms;
    let (collision1, contact1) = prism_distance(
        solver,
        request,
        convex1,
        *faces1,
        tf1,
        shape,
        shape_aabb_center,
        tf2,
    )?;
    let (collision2, contact2) = prism_distance(
        solver,
        request,
        convex2,
        *faces2,
        tf1,
        shape,
        shape_aabb_center,
        tf2,
    )?;
    let nearer = if contact1.distance > contact2.distance {
        contact2
    } else {
        contact1
    };
    Ok(match (collision1, collision2) {
        (true, true) => (true, nearer),
        (true, false) => (true, contact1),
        (false, true) => (true, contact2),
        (false, false) => (false, nearer),
    })
}

/// Whether `a` equals `b` up to the default fuzzy precision, relative to the smaller norm.
pub(crate) fn is_approx(a: &Vec3s, b: &Vec3s) -> bool {
    (a - b).norm_squared()
        <= DUMMY_PRECISION * DUMMY_PRECISION * a.norm_squared().min(b.norm_squared())
}

/// Collision traversal of a height field against a shape; the field volumes are placed
/// with the field pose at each test.
#[derive(Debug)]
pub struct HeightFieldShapeCollisionTraversalNode<'a, BV, S> {
    /// Height field.
    pub model1: &'a HeightField<BV>,
    /// Shape.
    pub model2: &'a S,
    /// Volume of the shape in its pose, in the world frame.
    pub model2_bv: BV,
    /// Centre of the shape's local box, for the bounding-volume GJK guess; `None` if
    /// never computed.
    pub model2_aabb_center: Option<Vec3s>,
    /// Pose of the height field.
    pub tf1: Transform3s,
    /// Pose of the shape.
    pub tf2: Transform3s,
    /// Solver of the prism-shape tests, shared by all leaves.
    pub solver: &'a mut GjkSolver,
    /// Collision request.
    pub request: &'a CollisionRequest,
    /// Result being filled.
    pub result: &'a mut CollisionResult,
    /// Test counters.
    pub stats: TraversalStatistics,
}

impl<'a, BV: HeightFieldBv, S: AsShapeRef + ComputeBv<BV>>
    HeightFieldShapeCollisionTraversalNode<'a, BV, S>
{
    /// Node for `model1` at `tf1` against `model2` at `tf2`, whose local box has centre
    /// `model2_aabb_center` if computed.
    ///
    /// # Errors
    /// [`Error::Runtime`] if the shape's volume cannot be computed.
    #[expect(
        clippy::too_many_arguments,
        reason = "the collision query arguments plus the shape's box centre"
    )]
    pub fn new(
        model1: &'a HeightField<BV>,
        tf1: &Transform3s,
        model2: &'a S,
        model2_aabb_center: Option<Vec3s>,
        tf2: &Transform3s,
        solver: &'a mut GjkSolver,
        request: &'a CollisionRequest,
        result: &'a mut CollisionResult,
    ) -> Result<Self, Error> {
        Ok(Self {
            model1,
            model2,
            model2_bv: model2.compute_bv(tf2)?,
            model2_aabb_center,
            tf1: *tf1,
            tf2: *tf2,
            solver,
            request,
            result,
            stats: TraversalStatistics::default(),
        })
    }

    /// Collision test of the cell's two prisms: the deeper colliding one, else the nearer.
    fn shape_distance(&mut self, b1: usize) -> Result<(bool, PrismContact), Error> {
        let shape = self
            .model2
            .as_shape_ref()
            .as_convex()
            .ok_or(Error::Runtime("Unsupported geometric shape"))?;
        let prisms = build_convex_triangles(self.model1.node(b1), self.model1)?;
        prisms_shape_distance(
            self.solver,
            self.request,
            &prisms,
            &self.tf1,
            shape,
            self.model2_aabb_center,
            &self.tf2,
        )
    }
}

impl<BV: HeightFieldBv, S> TraversalNode for HeightFieldShapeCollisionTraversalNode<'_, BV, S> {
    fn is_first_node_leaf(&self, b: usize) -> bool {
        self.model1.node(b).base.is_leaf()
    }

    fn first_left_child(&self, b: usize) -> usize {
        self.model1.node(b).base.left_child()
    }

    fn first_right_child(&self, b: usize) -> usize {
        self.model1.node(b).base.right_child()
    }
}

impl<BV: HeightFieldBv, S: AsShapeRef + ComputeBv<BV>> CollisionTraversalNode
    for HeightFieldShapeCollisionTraversalNode<'_, BV, S>
{
    fn bv_disjoints(&mut self, b1: usize, _b2: usize, sqr_dist_lower_bound: &mut f64) -> bool {
        if self.stats.enable_statistics {
            self.stats.num_bv_tests += 1;
        }
        let disjoint = !BV::overlap_relative(
            self.tf1.rotation(),
            self.tf1.translation(),
            &self.model1.node(b1).bv,
            &self.model2_bv,
            self.request,
            sqr_dist_lower_bound,
        );
        if disjoint {
            update_distance_lower_bound_from_bv(self.result, *sqr_dist_lower_bound);
        }
        debug_assert!(!disjoint || *sqr_dist_lower_bound > 0.0);
        disjoint
    }

    fn leaf_collides(
        &mut self,
        b1: usize,
        _b2: usize,
        sqr_dist_lower_bound: &mut f64,
    ) -> Result<(), Error> {
        if self.stats.enable_statistics {
            self.stats.num_leaf_tests += 1;
        }
        let (collision, c) = self.shape_distance(b1)?;
        let dist_to_collision = c.distance - self.request.security_margin;
        if dist_to_collision <= self.request.query.collision_distance_threshold {
            *sqr_dist_lower_bound = 0.0;
            if self.result.num_contacts() < self.request.num_max_contacts
                && is_approx(&c.face_normal, &c.normal)
                && (collision || !c.on_bin_side)
            {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap,
                    reason = "node indices of a height field fit an i32, as contacts store them"
                )]
                self.result.add_contact(Contact::from_points(
                    b1 as i32, NONE, c.c1, c.c2, c.normal, c.distance,
                ));
                debug_assert!(self.result.is_collision());
            }
        } else {
            *sqr_dist_lower_bound = dist_to_collision * dist_to_collision;
        }
        update_distance_lower_bound_from_leaf(self.result, dist_to_collision, c.c1, c.c2, c.normal);
        debug_assert!(self.result.is_collision() || *sqr_dist_lower_bound > 0.0);
        Ok(())
    }

    collision_result_access!();
}

/// Collision of `model1` at `tf1` and `shape` at `tf2`, whose local box has centre
/// `shape_aabb_center` if computed; returns the number of contacts. Returns at once if
/// `result` already satisfies `request`.
///
/// # Errors
/// [`Error::Runtime`] for a shape whose volume cannot be computed, for a half-space or a
/// plane, which GJK cannot take, and the narrow phase errors.
#[expect(
    clippy::too_many_arguments,
    reason = "the collision query arguments plus the solver and the shape's box centre"
)]
pub fn height_field_shape_collide<BV: HeightFieldBv, S: AsShapeRef + ComputeBv<BV>>(
    model1: &HeightField<BV>,
    tf1: &Transform3s,
    shape: &S,
    shape_aabb_center: Option<Vec3s>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    if request.is_satisfied(result) {
        return Ok(result.num_contacts());
    }
    let mut node = HeightFieldShapeCollisionTraversalNode::new(
        model1,
        tf1,
        shape,
        shape_aabb_center,
        tf2,
        solver,
        request,
        result,
    )?;
    collide(&mut node, None, true)?;
    Ok(result.num_contacts())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bv::aabb::Aabb;
    use crate::bv::obbrss::Obbrss;
    use crate::math::MatrixXs;
    use crate::shape::{Box, Halfspace, Sphere};

    fn field<BV: HeightFieldBv>() -> HeightField<BV> {
        HeightField::new(1.0, 1.0, &MatrixXs::from_element(3, 3, 0.2), 0.0).unwrap()
    }

    fn collide_sphere<BV: HeightFieldBv>(z: f64) -> CollisionResult
    where
        Sphere: ComputeBv<BV>,
    {
        let hf = field::<BV>();
        let sphere = Sphere::new(0.1);
        let request = CollisionRequest::default();
        let mut result = CollisionResult::default();
        let tf2 = Transform3s::from_translation(Vec3s::new(0.1, 0.1, z));
        let mut solver = GjkSolver::from_collision_request(&request);
        height_field_shape_collide(
            &hf,
            &Transform3s::identity(),
            &sphere,
            None,
            &tf2,
            &mut solver,
            &request,
            &mut result,
        )
        .unwrap();
        result
    }

    #[test]
    fn sphere_on_flat_field() {
        for result in [collide_sphere::<Aabb>(0.25), collide_sphere::<Obbrss>(0.25)] {
            assert!(result.is_collision());
            let c = result.contacts()[0];
            assert!(
                (c.penetration_depth + 0.05).abs() < 1e-6,
                "{}",
                c.penetration_depth
            );
            assert!((c.normal - Vec3s::z()).norm() < 1e-9);
        }
        assert!(!collide_sphere::<Aabb>(0.35).is_collision());
    }

    #[test]
    fn half_space_is_unsupported() {
        let hf = field::<Aabb>();
        let hs = Halfspace::new(Vec3s::z(), 0.1);
        let request = CollisionRequest::default();
        let mut result = CollisionResult::default();
        let mut solver = GjkSolver::default();
        let tf = Transform3s::identity();
        let r = height_field_shape_collide(
            &hf,
            &tf,
            &hs,
            None,
            &tf,
            &mut solver,
            &request,
            &mut result,
        );
        assert_eq!(r, Err(Error::Runtime("Unsupported geometric shape")));
        let b = Box::new(0.1, 0.1, 0.1);
        let far = Transform3s::from_translation(Vec3s::new(0.0, 0.0, 2.0));
        let n = height_field_shape_collide(
            &hf,
            &tf,
            &b,
            None,
            &far,
            &mut solver,
            &request,
            &mut result,
        );
        assert_eq!(n, Ok(0));
    }
}
