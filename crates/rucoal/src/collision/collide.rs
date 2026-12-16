//! Collision query between two geometries, dispatched on their types.
//!
//! Every pair of shapes collides; a mesh collides with any shape but a triangle and with a
//! mesh of the same volume type; a height field collides with any shape but a triangle. A
//! shape and a mesh or height field are queried mesh or height field first and the result
//! turned back to the caller's order.

use std::time::Instant;

use super::collision_data::{CollisionRequest, CollisionResult, CpuTimes};
use super::collision_object::{
    AnyGeometryRef, CollisionGeometryRef, CollisionObject, NodeType, ObjectType,
};
use crate::Error;
use crate::bvh::BvhModel;
use crate::hfield::{HeightField, HeightFieldBv};
use crate::math::{Transform3s, Vec3s};
use crate::narrowphase::gjk_solver::GjkSolver;
use crate::shape::geometric_shapes_utility::ComputeBv;
use crate::shape::{Box, Capsule, Cone, ConvexBase, Cylinder, Ellipsoid, Halfspace, Plane, Sphere};
use crate::traversal::shape_shape_func::shape_shape_collide;
use crate::traversal::traversal_node_hfield_shape::height_field_shape_collide;
use crate::traversal::{AnyShapeRef, MeshQueries};

/// Whether a shape `o1` meets a mesh or height field `o2`, so the query runs with the
/// operands swapped.
pub(crate) fn swaps(o1: AnyGeometryRef<'_>, o2: AnyGeometryRef<'_>) -> bool {
    o1.object_type() == ObjectType::Geom
        && matches!(o2.object_type(), ObjectType::Bvh | ObjectType::HField)
}

pub(crate) const fn is_bv(n: NodeType) -> bool {
    matches!(
        n,
        NodeType::BvAabb
            | NodeType::BvObb
            | NodeType::BvRss
            | NodeType::BvKios
            | NodeType::BvObbrss
            | NodeType::BvKdop16
            | NodeType::BvKdop18
            | NodeType::BvKdop24
    )
}

pub(crate) const fn is_shape(n: NodeType) -> bool {
    matches!(
        n,
        NodeType::GeomBox
            | NodeType::GeomSphere
            | NodeType::GeomCapsule
            | NodeType::GeomCone
            | NodeType::GeomCylinder
            | NodeType::GeomConvex
            | NodeType::GeomPlane
            | NodeType::GeomHalfspace
            | NodeType::GeomTriangle
            | NodeType::GeomEllipsoid
    )
}

pub(crate) const fn is_hfield(n: NodeType) -> bool {
    matches!(n, NodeType::HfAabb | NodeType::HfObbrss)
}

/// Whether a collision query exists from node type `n1` to `n2`, in that order.
pub(crate) fn collision_supported(n1: NodeType, n2: NodeType) -> bool {
    (is_shape(n1) && is_shape(n2))
        || ((is_bv(n1) || is_hfield(n1)) && is_shape(n2) && !matches!(n2, NodeType::GeomTriangle))
        || (is_bv(n1) && n1 == n2)
}

/// Whether the pair needs swapping, or the error if no query exists for it.
pub(crate) fn check_pair(
    query: &'static str,
    supported: fn(NodeType, NodeType) -> bool,
    o1: AnyGeometryRef<'_>,
    o2: AnyGeometryRef<'_>,
) -> Result<bool, Error> {
    let swap = swaps(o1, o2);
    let (n1, n2) = (o1.node_type(), o2.node_type());
    let ok = if swap {
        supported(n2, n1)
    } else {
        supported(n1, n2)
    };
    if ok {
        Ok(swap)
    } else {
        Err(Error::UnsupportedPair {
            query,
            node_type1: n1,
            node_type2: n2,
        })
    }
}

/// Collision of a mesh and any shape but a triangle; `None` for a triangle.
fn mesh_shape<BV: MeshQueries>(
    model: &BvhModel<BV>,
    tf1: &Transform3s,
    shape: AnyShapeRef<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Option<Result<usize, Error>>
where
    Box: ComputeBv<BV>,
    Sphere: ComputeBv<BV>,
    Ellipsoid: ComputeBv<BV>,
    Capsule: ComputeBv<BV>,
    Cone: ComputeBv<BV>,
    Cylinder: ComputeBv<BV>,
    ConvexBase: ComputeBv<BV>,
    Halfspace: ComputeBv<BV>,
    Plane: ComputeBv<BV>,
{
    macro_rules! go {
        ($s:expr) => {
            BV::mesh_shape_collide(model, tf1, $s, tf2, solver, request, result)
        };
    }
    Some(match shape {
        AnyShapeRef::Box(s) => go!(s),
        AnyShapeRef::Sphere(s) => go!(s),
        AnyShapeRef::Ellipsoid(s) => go!(s),
        AnyShapeRef::Capsule(s) => go!(s),
        AnyShapeRef::Cone(s) => go!(s),
        AnyShapeRef::Cylinder(s) => go!(s),
        AnyShapeRef::Convex(s) => go!(s),
        AnyShapeRef::Halfspace(s) => go!(s),
        AnyShapeRef::Plane(s) => go!(s),
        AnyShapeRef::Triangle(_) => return None,
    })
}

/// Collision of a height field and any shape but a triangle; `None` for a triangle.
#[expect(
    clippy::too_many_arguments,
    reason = "the collision query arguments plus the solver and the shape's box centre"
)]
fn hfield_shape<BV: HeightFieldBv>(
    model: &HeightField<BV>,
    tf1: &Transform3s,
    shape: AnyShapeRef<'_>,
    shape_aabb_center: Option<Vec3s>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Option<Result<usize, Error>>
where
    Box: ComputeBv<BV>,
    Sphere: ComputeBv<BV>,
    Ellipsoid: ComputeBv<BV>,
    Capsule: ComputeBv<BV>,
    Cone: ComputeBv<BV>,
    Cylinder: ComputeBv<BV>,
    ConvexBase: ComputeBv<BV>,
    Halfspace: ComputeBv<BV>,
    Plane: ComputeBv<BV>,
{
    macro_rules! go {
        ($s:expr) => {
            height_field_shape_collide(
                model,
                tf1,
                $s,
                shape_aabb_center,
                tf2,
                solver,
                request,
                result,
            )
        };
    }
    Some(match shape {
        AnyShapeRef::Box(s) => go!(s),
        AnyShapeRef::Sphere(s) => go!(s),
        AnyShapeRef::Ellipsoid(s) => go!(s),
        AnyShapeRef::Capsule(s) => go!(s),
        AnyShapeRef::Cone(s) => go!(s),
        AnyShapeRef::Cylinder(s) => go!(s),
        AnyShapeRef::Convex(s) => go!(s),
        AnyShapeRef::Halfspace(s) => go!(s),
        AnyShapeRef::Plane(s) => go!(s),
        AnyShapeRef::Triangle(_) => return None,
    })
}

/// Collision of `o1` and `o2` in this order; contacts it adds record both geometries.
fn dispatch(
    o1: CollisionGeometryRef<'_>,
    tf1: &Transform3s,
    o2: CollisionGeometryRef<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    use AnyGeometryRef as G;
    let first = result.num_contacts();
    solver.aabb_local_centers = None;
    let res = match (o1.geometry, o2.geometry) {
        (G::Shape(s1), G::Shape(s2)) => {
            if let (Some(c1), Some(c2)) = (o1.computed_aabb_center(), o2.computed_aabb_center()) {
                solver.aabb_local_centers = Some([c1, c2]);
            }
            Some(shape_shape_collide(
                s1, tf1, s2, tf2, solver, request, result,
            ))
        }
        (G::Aabb(m), G::Shape(s)) => mesh_shape(m, tf1, s, tf2, solver, request, result),
        (G::Obb(m), G::Shape(s)) => mesh_shape(m, tf1, s, tf2, solver, request, result),
        (G::Rss(m), G::Shape(s)) => mesh_shape(m, tf1, s, tf2, solver, request, result),
        (G::Kios(m), G::Shape(s)) => mesh_shape(m, tf1, s, tf2, solver, request, result),
        (G::Obbrss(m), G::Shape(s)) => mesh_shape(m, tf1, s, tf2, solver, request, result),
        (G::Kdop16(m), G::Shape(s)) => mesh_shape(m, tf1, s, tf2, solver, request, result),
        (G::Kdop18(m), G::Shape(s)) => mesh_shape(m, tf1, s, tf2, solver, request, result),
        (G::Kdop24(m), G::Shape(s)) => mesh_shape(m, tf1, s, tf2, solver, request, result),
        (G::HfAabb(h), G::Shape(s)) => {
            let c = o2.computed_aabb_center();
            hfield_shape(h, tf1, s, c, tf2, solver, request, result)
        }
        (G::HfObbrss(h), G::Shape(s)) => {
            let c = o2.computed_aabb_center();
            hfield_shape(h, tf1, s, c, tf2, solver, request, result)
        }
        (G::Aabb(m1), G::Aabb(m2)) => {
            Some(MeshQueries::mesh_collide(m1, tf1, m2, tf2, request, result))
        }
        (G::Obb(m1), G::Obb(m2)) => {
            Some(MeshQueries::mesh_collide(m1, tf1, m2, tf2, request, result))
        }
        (G::Rss(m1), G::Rss(m2)) => {
            Some(MeshQueries::mesh_collide(m1, tf1, m2, tf2, request, result))
        }
        (G::Kios(m1), G::Kios(m2)) => {
            Some(MeshQueries::mesh_collide(m1, tf1, m2, tf2, request, result))
        }
        (G::Obbrss(m1), G::Obbrss(m2)) => {
            Some(MeshQueries::mesh_collide(m1, tf1, m2, tf2, request, result))
        }
        (G::Kdop16(m1), G::Kdop16(m2)) => {
            Some(MeshQueries::mesh_collide(m1, tf1, m2, tf2, request, result))
        }
        (G::Kdop18(m1), G::Kdop18(m2)) => {
            Some(MeshQueries::mesh_collide(m1, tf1, m2, tf2, request, result))
        }
        (G::Kdop24(m1), G::Kdop24(m2)) => {
            Some(MeshQueries::mesh_collide(m1, tf1, m2, tf2, request, result))
        }
        _ => None,
    };
    let res = res.ok_or(Error::UnsupportedPair {
        query: "Collision",
        node_type1: o1.geometry.node_type(),
        node_type2: o2.geometry.node_type(),
    })??;
    result.set_contact_objects(first, o1.geometry.id(), o2.geometry.id());
    Ok(res)
}

/// The query in the caller's order, then the solver's guesses cached in the result and,
/// if the request caches guesses, in the request.
#[expect(
    clippy::too_many_arguments,
    reason = "the collision query arguments plus the solver and the swap"
)]
fn run(
    o1: CollisionGeometryRef<'_>,
    tf1: &Transform3s,
    o2: CollisionGeometryRef<'_>,
    tf2: &Transform3s,
    swap: bool,
    solver: &mut GjkSolver,
    request: &mut CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    let res = if swap {
        let res = dispatch(o2, tf2, o1, tf1, solver, request, result)?;
        result.swap_objects();
        result.nearest_points.swap(0, 1);
        result.normal *= -1.0;
        res
    } else {
        dispatch(o1, tf1, o2, tf2, solver, request, result)?
    };
    result.query.cached_gjk_guess = solver.cached_guess;
    result.query.cached_support_func_guess = solver.support_func_cached_guess;
    request.query.update_guess(&result.query);
    Ok(res)
}

/// Collision of `o1` at `tf1` and `o2` at `tf2`, added to `result`; returns the number of
/// contacts, 0 if the geometries do not collide.
///
/// A security margin of minus infinity clears `result` and reports no collision. The
/// solver's guesses are cached in `result` and, if `request` caches guesses, in `request`.
///
/// # Errors
/// [`Error::InvalidArgument`] if `request.num_max_contacts` is 0;
/// [`Error::UnsupportedPair`] for a pair of types without a collision query; the errors of
/// the query.
pub fn collide<'a, 'b>(
    o1: impl Into<CollisionGeometryRef<'a>>,
    tf1: &Transform3s,
    o2: impl Into<CollisionGeometryRef<'b>>,
    tf2: &Transform3s,
    request: &mut CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    if request.security_margin == f64::NEG_INFINITY {
        result.clear();
        return Ok(0);
    }
    let mut solver = GjkSolver::from_collision_request(request);
    if request.num_max_contacts == 0 {
        return Err(Error::InvalidArgument(
            "Invalid number of max contacts (current value is 0).",
        ));
    }
    let (o1, o2) = (o1.into(), o2.into());
    let swap = check_pair("Collision", collision_supported, o1.geometry, o2.geometry)?;
    run(o1, tf1, o2, tf2, swap, &mut solver, request, result)
}

/// [`collide`] of two objects at their poses.
///
/// # Errors
/// The errors of [`collide`].
pub fn collide_objects(
    o1: &CollisionObject<'_>,
    o2: &CollisionObject<'_>,
    request: &mut CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    collide(
        o1.collision_geometry(),
        o1.transform(),
        o2.collision_geometry(),
        o2.transform(),
        request,
        result,
    )
}

/// Collision query between two fixed geometries, checked once and run at any poses.
///
/// The solver persists between calls. Unlike [`collide`], a request with no contacts
/// allowed is not rejected.
#[derive(Clone, Debug)]
pub struct ComputeCollision<'a> {
    o1: CollisionGeometryRef<'a>,
    o2: CollisionGeometryRef<'a>,
    swap_geoms: bool,
    /// Narrow phase solver, set from the request on each call.
    pub solver: GjkSolver,
}

impl<'a> ComputeCollision<'a> {
    /// Query between `o1` and `o2`.
    ///
    /// # Errors
    /// [`Error::UnsupportedPair`] for a pair of types without a collision query.
    pub fn new(
        o1: impl Into<CollisionGeometryRef<'a>>,
        o2: impl Into<CollisionGeometryRef<'a>>,
    ) -> Result<Self, Error> {
        let (o1, o2) = (o1.into(), o2.into());
        let swap_geoms = check_pair("Collision", collision_supported, o1.geometry, o2.geometry)?;
        Ok(Self {
            o1,
            o2,
            swap_geoms,
            solver: GjkSolver::default(),
        })
    }

    /// Collision of the geometries at `tf1` and `tf2`, as [`collide`]; with timings
    /// enabled, `result.query.timings.user` gets the time taken in microseconds.
    ///
    /// # Errors
    /// The errors of the query.
    pub fn call(
        &mut self,
        tf1: &Transform3s,
        tf2: &Transform3s,
        request: &mut CollisionRequest,
        result: &mut CollisionResult,
    ) -> Result<usize, Error> {
        self.solver.set_collision_request(request);
        if !request.query.enable_timings {
            return self.run(tf1, tf2, request, result);
        }
        let start = Instant::now();
        let res = self.run(tf1, tf2, request, result)?;
        result.query.timings = CpuTimes {
            user: elapsed_us(start),
            ..CpuTimes::default()
        };
        Ok(res)
    }

    fn run(
        &mut self,
        tf1: &Transform3s,
        tf2: &Transform3s,
        request: &mut CollisionRequest,
        result: &mut CollisionResult,
    ) -> Result<usize, Error> {
        if request.security_margin == f64::NEG_INFINITY {
            result.clear();
            return Ok(0);
        }
        run(
            self.o1,
            tf1,
            self.o2,
            tf2,
            self.swap_geoms,
            &mut self.solver,
            request,
            result,
        )
    }
}

/// Microseconds since `start`, from whole nanoseconds.
#[expect(
    clippy::cast_precision_loss,
    reason = "nanosecond counts stay far below 2^53"
)]
pub(crate) fn elapsed_us(start: Instant) -> f64 {
    start.elapsed().as_nanos() as f64 * 1e-3
}
