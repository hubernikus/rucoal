//! Collision query between two geometries, dispatched on their types.
//!
//! Every pair of shapes collides; a mesh collides with any shape but a triangle and with a
//! mesh of the same volume type; a height field collides with any shape but a triangle. A
//! shape and a mesh or height field are queried mesh or height field first and the result
//! turned back to the caller's order. An octree collides with any shape but a triangle,
//! with meshes, height fields and octrees, in both orders, though not with an ellipsoid
//! first; it is always the first object of the result.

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
use crate::traversal::traversal_node_octree::{
    ShapeOperand, hfield_octree_collide, octree_collide, octree_hfield_collide,
    octree_mesh_collide, octree_shape_collide,
};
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
    use NodeType as N;
    let octree_shape = |n| is_shape(n) && n != N::GeomTriangle;
    (is_shape(n1) && is_shape(n2))
        || ((is_bv(n1) || is_hfield(n1)) && is_shape(n2) && !matches!(n2, N::GeomTriangle))
        || (is_bv(n1) && n1 == n2)
        || (n1 == N::GeomOctree && (octree_shape(n2) || is_bv(n2) || is_hfield(n2)))
        || (n2 == N::GeomOctree
            && ((octree_shape(n1) && n1 != N::GeomEllipsoid) || is_bv(n1) || is_hfield(n1)))
        || (n1 == N::GeomOctree && n2 == N::GeomOctree)
}

/// The shape of `g` with its occupancy and local box centre, for an octree query.
pub(crate) fn shape_operand<'a>(
    s: AnyShapeRef<'a>,
    g: &CollisionGeometryRef<'a>,
) -> ShapeOperand<'a> {
    ShapeOperand {
        shape: s,
        uncertain: g.uncertain,
        aabb_center: g.computed_aabb_center(),
    }
}

/// Whether the pair needs swapping, or the error if no query exists for it or one of the
/// geometries lacks the data a query needs.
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
    if !ok {
        return Err(Error::UnsupportedPair {
            query,
            node_type1: n1,
            node_type2: n2,
        });
    }
    // Only these types can lack data; keeps the check off the shape-shape hot path.
    let may_lack = |n| n == NodeType::GeomConvex || is_bv(n) || is_hfield(n);
    if may_lack(n1) || may_lack(n2) {
        return missing_data(o1, o2).map_or(Ok(swap), Err);
    }
    Ok(swap)
}

#[cold]
#[inline(never)]
fn missing_data(o1: AnyGeometryRef<'_>, o2: AnyGeometryRef<'_>) -> Option<Error> {
    o1.missing_data()
        .or_else(|| o2.missing_data())
        .map(Error::InvalidArgument)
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

/// Collision of `o1` and `o2` in this order if either is an octree and the pair is
/// supported, and whether the query runs and records the octree first.
fn octree_dispatch(
    o1: CollisionGeometryRef<'_>,
    tf1: &Transform3s,
    o2: CollisionGeometryRef<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Option<(Result<usize, Error>, bool)> {
    use AnyGeometryRef as G;
    macro_rules! octree_mesh {
        ($t:expr, $tf_t:expr, $m:expr, $o:expr, $tf_m:expr) => {
            octree_mesh_collide($t, $tf_t, $m, $o.uncertain, $tf_m, solver, request, result)
        };
    }
    let res = match (o1.geometry, o2.geometry) {
        (G::Octree(t), G::Shape(s)) if !matches!(s, AnyShapeRef::Triangle(_)) => {
            let s = shape_operand(s, &o2);
            octree_shape_collide(t, tf1, s, tf2, solver, request, result)
        }
        (G::Shape(s), G::Octree(t))
            if !matches!(s, AnyShapeRef::Triangle(_) | AnyShapeRef::Ellipsoid(_)) =>
        {
            let s = shape_operand(s, &o1);
            return Some((
                octree_shape_collide(t, tf2, s, tf1, solver, request, result),
                true,
            ));
        }
        (G::Octree(t1), G::Octree(t2)) => octree_collide(t1, tf1, t2, tf2, solver, request, result),
        (G::Octree(t), G::Aabb(m)) => octree_mesh!(t, tf1, m, o2, tf2),
        (G::Octree(t), G::Obb(m)) => octree_mesh!(t, tf1, m, o2, tf2),
        (G::Octree(t), G::Rss(m)) => octree_mesh!(t, tf1, m, o2, tf2),
        (G::Octree(t), G::Kios(m)) => octree_mesh!(t, tf1, m, o2, tf2),
        (G::Octree(t), G::Obbrss(m)) => octree_mesh!(t, tf1, m, o2, tf2),
        (G::Octree(t), G::Kdop16(m)) => octree_mesh!(t, tf1, m, o2, tf2),
        (G::Octree(t), G::Kdop18(m)) => octree_mesh!(t, tf1, m, o2, tf2),
        (G::Octree(t), G::Kdop24(m)) => octree_mesh!(t, tf1, m, o2, tf2),
        (G::Octree(t), G::HfAabb(h)) => {
            octree_hfield_collide(t, tf1, h, tf2, solver, request, result)
        }
        (G::Octree(t), G::HfObbrss(h)) => {
            octree_hfield_collide(t, tf1, h, tf2, solver, request, result)
        }
        (G::HfAabb(h), G::Octree(t)) => {
            hfield_octree_collide(h, tf1, t, tf2, solver, request, result)
        }
        (G::HfObbrss(h), G::Octree(t)) => {
            hfield_octree_collide(h, tf1, t, tf2, solver, request, result)
        }
        // Queries with the octree second run octree first, and record it first.
        (G::Aabb(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, o1, tf1), true)),
        (G::Obb(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, o1, tf1), true)),
        (G::Rss(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, o1, tf1), true)),
        (G::Kios(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, o1, tf1), true)),
        (G::Obbrss(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, o1, tf1), true)),
        (G::Kdop16(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, o1, tf1), true)),
        (G::Kdop18(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, o1, tf1), true)),
        (G::Kdop24(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, o1, tf1), true)),
        _ => return None,
    };
    Some((res, false))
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
    let octree = octree_dispatch(o1, tf1, o2, tf2, solver, request, result);
    let octree_first = octree.as_ref().is_some_and(|r| r.1);
    let res = if let Some((r, _)) = octree {
        Some(r)
    } else {
        match (o1.geometry, o2.geometry) {
            (G::Shape(s1), G::Shape(s2)) => {
                if let (Some(c1), Some(c2)) = (o1.computed_aabb_center(), o2.computed_aabb_center())
                {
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
        }
    };
    let res = res.ok_or(Error::UnsupportedPair {
        query: "Collision",
        node_type1: o1.geometry.node_type(),
        node_type2: o2.geometry.node_type(),
    })??;
    let (id1, id2) = (o1.geometry.id(), o2.geometry.id());
    if octree_first {
        result.set_contact_objects(first, id2, id1);
    } else {
        result.set_contact_objects(first, id1, id2);
    }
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
/// [`Error::UnsupportedPair`] for a pair of types without a collision query;
/// [`Error::InvalidArgument`] if a geometry lacks the data a query needs, see
/// [`AnyGeometryRef::missing_data`]; the errors of the query.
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
    /// [`Error::UnsupportedPair`] for a pair of types without a collision query;
    /// [`Error::InvalidArgument`] if a geometry lacks the data a query needs, see
    /// [`AnyGeometryRef::missing_data`].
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
