//! Distance and collision between two shapes: analytic where a closed form exists, GJK and
//! EPA otherwise.

use crate::Error;
use crate::bv::aabb::Aabb;
use crate::collision::{
    AnyGeometryRef, CollisionRequest, CollisionResult, Contact, DistanceRequest, DistanceResult,
    NONE, update_distance_lower_bound_from_leaf,
};
use crate::math::{Transform3s, Vec3s};
use crate::narrowphase::distance::{
    box_halfspace, box_plane, box_sphere, capsule_capsule, capsule_halfspace, capsule_plane,
    cone_halfspace, cone_plane, convex_halfspace, convex_plane, cylinder_halfspace, cylinder_plane,
    ellipsoid_halfspace, ellipsoid_plane, halfspace_halfspace, halfspace_plane, plane_plane,
    sphere_capsule, sphere_cylinder, sphere_halfspace, sphere_plane, sphere_sphere,
    triangle_halfspace, triangle_plane, triangle_sphere, triangle_triangle,
};
use crate::narrowphase::gjk_solver::{GjkSolver, ShapeDistance};
use crate::narrowphase::support_functions::ShapeRef;
use crate::shape::geometric_shapes_utility::ComputeBv;
use crate::shape::{
    Box, Capsule, Cone, ConvexBase, Cylinder, Ellipsoid, Halfspace, Plane, Sphere, TriangleP,
};

/// Reference to any shape that is not a BVH, height field or octree.
#[derive(Clone, Copy, Debug)]
pub enum AnyShapeRef<'a> {
    /// Triangle.
    Triangle(&'a TriangleP),
    /// Box.
    Box(&'a Box),
    /// Sphere.
    Sphere(&'a Sphere),
    /// Ellipsoid.
    Ellipsoid(&'a Ellipsoid),
    /// Capsule.
    Capsule(&'a Capsule),
    /// Cone.
    Cone(&'a Cone),
    /// Cylinder.
    Cylinder(&'a Cylinder),
    /// Convex polytope.
    Convex(&'a ConvexBase),
    /// Half-space.
    Halfspace(&'a Halfspace),
    /// Plane.
    Plane(&'a Plane),
}

macro_rules! any_shape_ref_from {
    ($($shape:ident => $variant:ident),* $(,)?) => {$(
        impl<'a> From<&'a $shape> for AnyShapeRef<'a> {
            fn from(s: &'a $shape) -> Self {
                Self::$variant(s)
            }
        }
    )*};
}

any_shape_ref_from!(
    TriangleP => Triangle,
    Box => Box,
    Sphere => Sphere,
    Ellipsoid => Ellipsoid,
    Capsule => Capsule,
    Cone => Cone,
    Cylinder => Cylinder,
    ConvexBase => Convex,
    Halfspace => Halfspace,
    Plane => Plane,
);

impl<'a> AnyShapeRef<'a> {
    /// Axis-aligned box around the shape at `tf`, without its swept-sphere radius.
    ///
    /// # Errors
    /// The errors of [`ComputeBv`] for axis-aligned boxes; no shape has any.
    pub fn compute_aabb(self, tf: &Transform3s) -> Result<Aabb, Error> {
        match self {
            Self::Triangle(s) => s.compute_bv(tf),
            Self::Box(s) => s.compute_bv(tf),
            Self::Sphere(s) => s.compute_bv(tf),
            Self::Ellipsoid(s) => s.compute_bv(tf),
            Self::Capsule(s) => s.compute_bv(tf),
            Self::Cone(s) => s.compute_bv(tf),
            Self::Cylinder(s) => s.compute_bv(tf),
            Self::Convex(s) => s.compute_bv(tf),
            Self::Halfspace(s) => s.compute_bv(tf),
            Self::Plane(s) => s.compute_bv(tf),
        }
    }

    /// The shape as a bounded convex shape GJK can use; `None` for half-spaces and planes.
    #[must_use]
    pub const fn as_convex(self) -> Option<ShapeRef<'a>> {
        Some(match self {
            Self::Triangle(s) => ShapeRef::Triangle(s),
            Self::Box(s) => ShapeRef::Box(s),
            Self::Sphere(s) => ShapeRef::Sphere(s),
            Self::Ellipsoid(s) => ShapeRef::Ellipsoid(s),
            Self::Capsule(s) => ShapeRef::Capsule(s),
            Self::Cone(s) => ShapeRef::Cone(s),
            Self::Cylinder(s) => ShapeRef::Cylinder(s),
            Self::Convex(s) => ShapeRef::Convex(s),
            Self::Halfspace(_) | Self::Plane(_) => return None,
        })
    }
}

/// Shapes usable as the second object of a traversal: anything [`AnyShapeRef`] holds.
pub trait AsShapeRef {
    /// The shape as an [`AnyShapeRef`].
    fn as_shape_ref(&self) -> AnyShapeRef<'_>;
}

macro_rules! as_shape_ref {
    ($($shape:ident),* $(,)?) => {$(
        impl AsShapeRef for $shape {
            fn as_shape_ref(&self) -> AnyShapeRef<'_> {
                self.into()
            }
        }
    )*};
}

as_shape_ref!(
    TriangleP, Box, Sphere, Ellipsoid, Capsule, Cone, Cylinder, ConvexBase, Halfspace, Plane
);

type Witness = (f64, Vec3s, Vec3s, Vec3s);

/// The closed-form distance of the pair, or `None` if the pair has none and GJK runs.
fn analytic_distance(
    s1: AnyShapeRef<'_>,
    tf1: &Transform3s,
    s2: AnyShapeRef<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
) -> Option<Witness> {
    use AnyShapeRef as S;
    Some(match (s1, s2) {
        (S::Box(a), S::Halfspace(b)) => box_halfspace::box_halfspace_distance(a, tf1, b, tf2),
        (S::Halfspace(a), S::Box(b)) => box_halfspace::halfspace_box_distance(a, tf1, b, tf2),
        (S::Box(a), S::Plane(b)) => box_plane::box_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Box(b)) => box_plane::plane_box_distance(a, tf1, b, tf2),
        (S::Box(a), S::Sphere(b)) => box_sphere::box_sphere_distance(a, tf1, b, tf2),
        (S::Sphere(a), S::Box(b)) => box_sphere::sphere_box_distance(a, tf1, b, tf2),
        (S::Capsule(a), S::Capsule(b)) => capsule_capsule::capsule_capsule_distance(a, tf1, b, tf2),
        (S::Capsule(a), S::Halfspace(b)) => {
            capsule_halfspace::capsule_halfspace_distance(a, tf1, b, tf2)
        }
        (S::Halfspace(a), S::Capsule(b)) => {
            capsule_halfspace::halfspace_capsule_distance(a, tf1, b, tf2)
        }
        (S::Capsule(a), S::Plane(b)) => capsule_plane::capsule_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Capsule(b)) => capsule_plane::plane_capsule_distance(a, tf1, b, tf2),
        (S::Cone(a), S::Halfspace(b)) => cone_halfspace::cone_halfspace_distance(a, tf1, b, tf2),
        (S::Halfspace(a), S::Cone(b)) => cone_halfspace::halfspace_cone_distance(a, tf1, b, tf2),
        (S::Cone(a), S::Plane(b)) => cone_plane::cone_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Cone(b)) => cone_plane::plane_cone_distance(a, tf1, b, tf2),
        (S::Cylinder(a), S::Halfspace(b)) => {
            cylinder_halfspace::cylinder_halfspace_distance(a, tf1, b, tf2)
        }
        (S::Halfspace(a), S::Cylinder(b)) => {
            cylinder_halfspace::halfspace_cylinder_distance(a, tf1, b, tf2)
        }
        (S::Cylinder(a), S::Plane(b)) => cylinder_plane::cylinder_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Cylinder(b)) => cylinder_plane::plane_cylinder_distance(a, tf1, b, tf2),
        (S::Sphere(a), S::Halfspace(b)) => {
            sphere_halfspace::sphere_halfspace_distance(a, tf1, b, tf2)
        }
        (S::Halfspace(a), S::Sphere(b)) => {
            sphere_halfspace::halfspace_sphere_distance(a, tf1, b, tf2)
        }
        (S::Sphere(a), S::Plane(b)) => sphere_plane::sphere_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Sphere(b)) => sphere_plane::plane_sphere_distance(a, tf1, b, tf2),
        (S::Sphere(a), S::Sphere(b)) => sphere_sphere::sphere_sphere_distance(a, tf1, b, tf2),
        (S::Sphere(a), S::Cylinder(b)) => sphere_cylinder::sphere_cylinder_distance(a, tf1, b, tf2),
        (S::Cylinder(a), S::Sphere(b)) => sphere_cylinder::cylinder_sphere_distance(a, tf1, b, tf2),
        (S::Sphere(a), S::Capsule(b)) => sphere_capsule::sphere_capsule_distance(a, tf1, b, tf2),
        (S::Capsule(a), S::Sphere(b)) => sphere_capsule::capsule_sphere_distance(a, tf1, b, tf2),
        (S::Ellipsoid(a), S::Halfspace(b)) => {
            ellipsoid_halfspace::ellipsoid_halfspace_distance(a, tf1, b, tf2)
        }
        (S::Halfspace(a), S::Ellipsoid(b)) => {
            ellipsoid_halfspace::halfspace_ellipsoid_distance(a, tf1, b, tf2)
        }
        (S::Ellipsoid(a), S::Plane(b)) => ellipsoid_plane::ellipsoid_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Ellipsoid(b)) => ellipsoid_plane::plane_ellipsoid_distance(a, tf1, b, tf2),
        (S::Convex(a), S::Halfspace(b)) => {
            convex_halfspace::convex_halfspace_distance(a, tf1, b, tf2)
        }
        (S::Halfspace(a), S::Convex(b)) => {
            convex_halfspace::halfspace_convex_distance(a, tf1, b, tf2)
        }
        (S::Convex(a), S::Plane(b)) => convex_plane::convex_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Convex(b)) => convex_plane::plane_convex_distance(a, tf1, b, tf2),
        (S::Triangle(a), S::Halfspace(b)) => {
            triangle_halfspace::triangle_halfspace_distance(a, tf1, b, tf2)
        }
        (S::Halfspace(a), S::Triangle(b)) => {
            triangle_halfspace::halfspace_triangle_distance(a, tf1, b, tf2)
        }
        (S::Triangle(a), S::Plane(b)) => triangle_plane::triangle_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Triangle(b)) => triangle_plane::plane_triangle_distance(a, tf1, b, tf2),
        (S::Triangle(a), S::Triangle(b)) => {
            triangle_triangle::triangle_triangle_distance(a, tf1, b, tf2, solver)
        }
        (S::Triangle(a), S::Sphere(b)) => triangle_sphere::triangle_sphere_distance(a, tf1, b, tf2),
        (S::Sphere(a), S::Triangle(b)) => triangle_sphere::sphere_triangle_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Halfspace(b)) => halfspace_plane::plane_halfspace_distance(a, tf1, b, tf2),
        (S::Halfspace(a), S::Plane(b)) => halfspace_plane::halfspace_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Plane(b)) => plane_plane::plane_plane_distance(a, tf1, b, tf2),
        (S::Halfspace(a), S::Halfspace(b)) => {
            halfspace_halfspace::halfspace_halfspace_distance(a, tf1, b, tf2)
        }
        _ => return None,
    })
}

/// Distance between `s1` at `tf1` and `s2` at `tf2`, with witness points and the normal
/// from `s1` to `s2` in the world frame.
///
/// Pairs with a closed form use it; the others run [`GjkSolver::shape_distance`], which
/// computes the penetration only if `compute_signed_distance`.
///
/// # Errors
/// The errors of [`GjkSolver::shape_distance`].
pub fn shape_shape_distance(
    s1: AnyShapeRef<'_>,
    tf1: &Transform3s,
    s2: AnyShapeRef<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    compute_signed_distance: bool,
) -> Result<ShapeDistance, Error> {
    if let Some((distance, p1, p2, normal)) = analytic_distance(s1, tf1, s2, tf2, solver) {
        return Ok(ShapeDistance {
            distance,
            p1,
            p2,
            normal,
        });
    }
    // Every pair with a half-space or a plane has a closed form.
    let (Some(c1), Some(c2)) = (s1.as_convex(), s2.as_convex()) else {
        unreachable!("half-space and plane pairs are analytic");
    };
    solver.shape_distance(c1, tf1, c2, tf2, compute_signed_distance)
}

/// Distance query between two shapes, written into `result`; returns the distance.
///
/// For pairs with a closed form, `result` is overwritten; for the others it is updated
/// only if the new distance is smaller, and left alone if it already shows a collision.
/// Whenever `result` is written, it records both shapes.
///
/// # Errors
/// The errors of [`GjkSolver::shape_distance`].
pub fn shape_shape_distance_query(
    s1: AnyShapeRef<'_>,
    tf1: &Transform3s,
    s2: AnyShapeRef<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &DistanceRequest,
    result: &mut DistanceResult,
) -> Result<f64, Error> {
    if let Some((distance, p1, p2, normal)) = analytic_distance(s1, tf1, s2, tf2, solver) {
        result.o1 = Some(AnyGeometryRef::Shape(s1).id());
        result.o2 = Some(AnyGeometryRef::Shape(s2).id());
        result.b1 = NONE;
        result.b2 = NONE;
        result.min_distance = distance;
        result.nearest_points = [p1, p2];
        result.normal = normal;
        return Ok(distance);
    }
    if request.is_satisfied(result) {
        return Ok(result.min_distance);
    }
    let d = shape_shape_distance(s1, tf1, s2, tf2, solver, request.enable_signed_distance)?;
    if result.min_distance > d.distance {
        result.o1 = Some(AnyGeometryRef::Shape(s1).id());
        result.o2 = Some(AnyGeometryRef::Shape(s2).id());
    }
    result.update_with_points(d.distance, NONE, NONE, d.p1, d.p2, d.normal);
    Ok(d.distance)
}

/// Collision query between two shapes, adding at most one contact to `result`; returns
/// the number of contacts if the shapes collide, else 0.
///
/// The shapes collide when their distance minus the security margin is at most the
/// collision distance threshold. Penetration is computed when contacts are requested or
/// the security margin is negative.
///
/// # Errors
/// The errors of [`GjkSolver::shape_distance`].
pub fn shape_shape_collide(
    s1: AnyShapeRef<'_>,
    tf1: &Transform3s,
    s2: AnyShapeRef<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    if request.is_satisfied(result) {
        return Ok(result.num_contacts());
    }
    let compute_penetration = request.enable_contact || request.security_margin < 0.0;
    let d = shape_shape_distance(s1, tf1, s2, tf2, solver, compute_penetration)?;
    let mut num_contacts = 0;
    let dist_to_collision = d.distance - request.security_margin;
    update_distance_lower_bound_from_leaf(result, dist_to_collision, d.p1, d.p2, d.normal);
    if dist_to_collision <= request.query.collision_distance_threshold
        && result.num_contacts() < request.num_max_contacts
    {
        result.add_contact(Contact::from_points(
            NONE, NONE, d.p1, d.p2, d.normal, d.distance,
        ));
        num_contacts = result.num_contacts();
    }
    Ok(num_contacts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_pairs_skip_gjk() {
        let mut solver = GjkSolver::default();
        let s = Sphere::new(0.5);
        let h = Halfspace::new(Vec3s::z(), 0.0);
        let tf = Transform3s::from_translation(Vec3s::new(0.0, 0.0, 2.0));
        let d = shape_shape_distance(
            (&s).into(),
            &tf,
            (&h).into(),
            &Transform3s::identity(),
            &mut solver,
            true,
        )
        .unwrap();
        assert!((d.distance - 1.5).abs() < 1e-15);
        assert_eq!(
            solver.gjk.status,
            crate::narrowphase::gjk::GjkStatus::DidNotRun
        );
    }

    #[test]
    fn gjk_pairs_and_queries() {
        let mut solver = GjkSolver::default();
        let b = Box::new(1.0, 1.0, 1.0);
        let c = Cylinder::new(0.5, 1.0);
        let tf = Transform3s::from_translation(Vec3s::new(2.0, 0.0, 0.0));
        let d = shape_shape_distance(
            (&b).into(),
            &Transform3s::identity(),
            (&c).into(),
            &tf,
            &mut solver,
            true,
        )
        .unwrap();
        assert!((d.distance - 1.0).abs() < 1e-6);

        let request = CollisionRequest::default();
        let mut result = CollisionResult::default();
        let near = Transform3s::from_translation(Vec3s::new(0.9, 0.0, 0.0));
        let n = shape_shape_collide(
            (&b).into(),
            &Transform3s::identity(),
            (&c).into(),
            &near,
            &mut solver,
            &request,
            &mut result,
        )
        .unwrap();
        assert_eq!(n, 1);
        assert!(result.contacts()[0].penetration_depth < 0.0);

        let mut dres = DistanceResult::default();
        let dist = shape_shape_distance_query(
            (&b).into(),
            &Transform3s::identity(),
            (&c).into(),
            &tf,
            &mut solver,
            &DistanceRequest::default(),
            &mut dres,
        )
        .unwrap();
        assert_eq!(dist, dres.min_distance);
    }
}
