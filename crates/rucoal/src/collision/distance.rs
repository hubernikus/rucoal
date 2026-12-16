//! Distance query between two geometries, dispatched on their types.
//!
//! Every pair of shapes but triangles has a distance; a mesh with oriented volumes (OBB,
//! RSS, kIOS, OBBRSS) has one to any shape but a triangle; a mesh has one to a mesh of the
//! same volume type unless its volumes are k-DOPs. A height field and a shape other than a
//! triangle pass the type check, but their distance is not implemented. A shape and a mesh
//! or height field are queried mesh or height field first and the result turned back to the
//! caller's order, primitive indices excepted. An octree has a distance to any shape but a
//! triangle, to meshes and to octrees, in both orders, though not with an ellipsoid first;
//! it is always the first object of the result. Octrees and height fields have none.

use std::time::Instant;

use super::collide::{check_pair, elapsed_us, is_bv, is_hfield, is_shape, shape_operand};
use super::collision_data::{CpuTimes, DistanceRequest, DistanceResult};
use super::collision_object::{AnyGeometryRef, CollisionGeometryRef, CollisionObject, NodeType};
use crate::Error;
use crate::bvh::BvhModel;
use crate::math::Transform3s;
use crate::narrowphase::gjk_solver::GjkSolver;
use crate::shape::geometric_shapes_utility::ComputeBv;
use crate::shape::{Box, Capsule, Cone, ConvexBase, Cylinder, Ellipsoid, Halfspace, Plane, Sphere};
use crate::traversal::shape_shape_func::shape_shape_distance_query;
use crate::traversal::traversal_node_octree::{
    octree_distance, octree_mesh_distance, octree_shape_distance,
};
use crate::traversal::{AnyShapeRef, MeshQueries};

/// Whether a distance query exists from node type `n1` to `n2`, in that order.
fn distance_supported(n1: NodeType, n2: NodeType) -> bool {
    use NodeType as N;
    let shape = |n| is_shape(n) && n != N::GeomTriangle;
    (shape(n1) && shape(n2))
        || (matches!(n1, N::BvObb | N::BvRss | N::BvKios | N::BvObbrss) && shape(n2))
        || (is_hfield(n1) && shape(n2))
        || (matches!(
            n1,
            N::BvAabb | N::BvObb | N::BvRss | N::BvKios | N::BvObbrss
        ) && n1 == n2)
        || (n1 == N::GeomOctree && (shape(n2) || is_bv(n2) || n2 == N::GeomOctree))
        || (n2 == N::GeomOctree && ((shape(n1) && n1 != N::GeomEllipsoid) || is_bv(n1)))
}

/// Distance between a mesh and any shape but a triangle; `None` for a triangle.
fn mesh_shape<BV: MeshQueries>(
    model: &BvhModel<BV>,
    tf1: &Transform3s,
    shape: AnyShapeRef<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &DistanceRequest,
    result: &mut DistanceResult,
) -> Option<Result<f64, Error>>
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
            BV::mesh_shape_distance(model, tf1, $s, tf2, solver, request, result)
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

/// Distance of `o1` and `o2` in this order if either is an octree and the pair is
/// supported, and whether the query runs and records the octree first.
fn octree_dispatch(
    o1: CollisionGeometryRef<'_>,
    tf1: &Transform3s,
    o2: CollisionGeometryRef<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &DistanceRequest,
    result: &mut DistanceResult,
) -> Option<(Result<f64, Error>, bool)> {
    use AnyGeometryRef as G;
    macro_rules! octree_mesh {
        ($t:expr, $tf_t:expr, $m:expr, $tf_m:expr) => {
            octree_mesh_distance($t, $tf_t, $m, $tf_m, solver, request, result)
        };
    }
    let res = match (o1.geometry, o2.geometry) {
        (G::Octree(t), G::Shape(s)) if !matches!(s, AnyShapeRef::Triangle(_)) => {
            let s = shape_operand(s, &o2);
            octree_shape_distance(t, tf1, s, tf2, solver, request, result)
        }
        (G::Shape(s), G::Octree(t))
            if !matches!(s, AnyShapeRef::Triangle(_) | AnyShapeRef::Ellipsoid(_)) =>
        {
            let s = shape_operand(s, &o1);
            return Some((
                octree_shape_distance(t, tf2, s, tf1, solver, request, result),
                true,
            ));
        }
        (G::Octree(t1), G::Octree(t2)) => {
            octree_distance(t1, tf1, t2, tf2, solver, request, result)
        }
        (G::Octree(t), G::Aabb(m)) => octree_mesh!(t, tf1, m, tf2),
        (G::Octree(t), G::Obb(m)) => octree_mesh!(t, tf1, m, tf2),
        (G::Octree(t), G::Rss(m)) => octree_mesh!(t, tf1, m, tf2),
        (G::Octree(t), G::Kios(m)) => octree_mesh!(t, tf1, m, tf2),
        (G::Octree(t), G::Obbrss(m)) => octree_mesh!(t, tf1, m, tf2),
        (G::Octree(t), G::Kdop16(m)) => octree_mesh!(t, tf1, m, tf2),
        (G::Octree(t), G::Kdop18(m)) => octree_mesh!(t, tf1, m, tf2),
        (G::Octree(t), G::Kdop24(m)) => octree_mesh!(t, tf1, m, tf2),
        // Queries with the octree second run octree first, and record it first.
        (G::Aabb(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, tf1), true)),
        (G::Obb(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, tf1), true)),
        (G::Rss(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, tf1), true)),
        (G::Kios(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, tf1), true)),
        (G::Obbrss(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, tf1), true)),
        (G::Kdop16(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, tf1), true)),
        (G::Kdop18(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, tf1), true)),
        (G::Kdop24(m), G::Octree(t)) => return Some((octree_mesh!(t, tf2, m, tf1), true)),
        _ => return None,
    };
    Some((res, false))
}

/// Distance of `o1` and `o2` in this order; if it writes the result, the result records
/// both geometries. Shape pairs record them themselves; a mesh query writes only through
/// updates, which lower the distance.
fn dispatch(
    o1: CollisionGeometryRef<'_>,
    tf1: &Transform3s,
    o2: CollisionGeometryRef<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &DistanceRequest,
    result: &mut DistanceResult,
) -> Result<f64, Error> {
    use AnyGeometryRef as G;
    let before = result.min_distance;
    solver.aabb_local_centers = None;
    let octree = octree_dispatch(o1, tf1, o2, tf2, solver, request, result);
    let octree_first = octree.as_ref().is_some_and(|r| r.1);
    let res = if let Some((r, _)) = octree {
        Some(r)
    } else {
        match (o1.geometry, o2.geometry) {
            (G::Shape(s1), G::Shape(s2))
                if !matches!(s1, AnyShapeRef::Triangle(_))
                    && !matches!(s2, AnyShapeRef::Triangle(_)) =>
            {
                if let (Some(c1), Some(c2)) = (o1.computed_aabb_center(), o2.computed_aabb_center())
                {
                    solver.aabb_local_centers = Some([c1, c2]);
                }
                Some(shape_shape_distance_query(
                    s1, tf1, s2, tf2, solver, request, result,
                ))
            }
            (G::Obb(m), G::Shape(s)) => mesh_shape(m, tf1, s, tf2, solver, request, result),
            (G::Rss(m), G::Shape(s)) => mesh_shape(m, tf1, s, tf2, solver, request, result),
            (G::Kios(m), G::Shape(s)) => mesh_shape(m, tf1, s, tf2, solver, request, result),
            (G::Obbrss(m), G::Shape(s)) => mesh_shape(m, tf1, s, tf2, solver, request, result),
            (G::HfAabb(_) | G::HfObbrss(_), G::Shape(s))
                if !matches!(s, AnyShapeRef::Triangle(_)) =>
            {
                Some(Err(Error::InvalidArgument(
                    "Distance between a height field and a shape is not implemented",
                )))
            }
            (G::Aabb(m1), G::Aabb(m2)) => Some(MeshQueries::mesh_distance(
                m1, tf1, m2, tf2, request, result,
            )),
            (G::Obb(m1), G::Obb(m2)) => Some(MeshQueries::mesh_distance(
                m1, tf1, m2, tf2, request, result,
            )),
            (G::Rss(m1), G::Rss(m2)) => Some(MeshQueries::mesh_distance(
                m1, tf1, m2, tf2, request, result,
            )),
            (G::Kios(m1), G::Kios(m2)) => Some(MeshQueries::mesh_distance(
                m1, tf1, m2, tf2, request, result,
            )),
            (G::Obbrss(m1), G::Obbrss(m2)) => Some(MeshQueries::mesh_distance(
                m1, tf1, m2, tf2, request, result,
            )),
            _ => None,
        }
    };
    let res = res.ok_or(Error::UnsupportedPair {
        query: "Distance",
        node_type1: o1.geometry.node_type(),
        node_type2: o2.geometry.node_type(),
    })??;
    if result.min_distance < before {
        let (id1, id2) = (o1.geometry.id(), o2.geometry.id());
        (result.o1, result.o2) = if octree_first {
            (Some(id2), Some(id1))
        } else {
            (Some(id1), Some(id2))
        };
    }
    Ok(res)
}

/// The query in the caller's order, then the solver's guesses cached in the result and,
/// if the request caches guesses, in the request.
#[expect(
    clippy::too_many_arguments,
    reason = "the distance query arguments plus the solver and the swap"
)]
fn run(
    o1: CollisionGeometryRef<'_>,
    tf1: &Transform3s,
    o2: CollisionGeometryRef<'_>,
    tf2: &Transform3s,
    swap: bool,
    solver: &mut GjkSolver,
    request: &mut DistanceRequest,
    result: &mut DistanceResult,
) -> Result<f64, Error> {
    let res = if swap {
        let res = dispatch(o2, tf2, o1, tf1, solver, request, result)?;
        std::mem::swap(&mut result.o1, &mut result.o2);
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

/// Distance between `o1` at `tf1` and `o2` at `tf2`, written into `result`; returns the
/// distance, negative when penetrating if `request` asks for signed distances.
///
/// The solver's guesses are cached in `result` and, if `request` caches guesses, in
/// `request`.
///
/// # Errors
/// [`Error::UnsupportedPair`] for a pair of types without a distance query;
/// [`Error::InvalidArgument`] if a geometry lacks the data a query needs, see
/// [`AnyGeometryRef::missing_data`]; the errors of the query.
pub fn distance<'a, 'b>(
    o1: impl Into<CollisionGeometryRef<'a>>,
    tf1: &Transform3s,
    o2: impl Into<CollisionGeometryRef<'b>>,
    tf2: &Transform3s,
    request: &mut DistanceRequest,
    result: &mut DistanceResult,
) -> Result<f64, Error> {
    let mut solver = GjkSolver::from_distance_request(request);
    let (o1, o2) = (o1.into(), o2.into());
    let swap = check_pair("Distance", distance_supported, o1.geometry, o2.geometry)?;
    run(o1, tf1, o2, tf2, swap, &mut solver, request, result)
}

/// [`distance`] between two objects at their poses.
///
/// # Errors
/// The errors of [`distance`].
pub fn distance_objects(
    o1: &CollisionObject<'_>,
    o2: &CollisionObject<'_>,
    request: &mut DistanceRequest,
    result: &mut DistanceResult,
) -> Result<f64, Error> {
    distance(
        o1.collision_geometry(),
        o1.transform(),
        o2.collision_geometry(),
        o2.transform(),
        request,
        result,
    )
}

/// Distance query between two fixed geometries, checked once and run at any poses.
///
/// The solver persists between calls.
#[derive(Clone, Debug)]
pub struct ComputeDistance<'a> {
    o1: CollisionGeometryRef<'a>,
    o2: CollisionGeometryRef<'a>,
    swap_geoms: bool,
    /// Narrow phase solver, set from the request on each call.
    pub solver: GjkSolver,
}

impl<'a> ComputeDistance<'a> {
    /// Query between `o1` and `o2`.
    ///
    /// # Errors
    /// [`Error::UnsupportedPair`] for a pair of types without a distance query;
    /// [`Error::InvalidArgument`] if a geometry lacks the data a query needs, see
    /// [`AnyGeometryRef::missing_data`].
    pub fn new(
        o1: impl Into<CollisionGeometryRef<'a>>,
        o2: impl Into<CollisionGeometryRef<'a>>,
    ) -> Result<Self, Error> {
        let (o1, o2) = (o1.into(), o2.into());
        let swap_geoms = check_pair("Distance", distance_supported, o1.geometry, o2.geometry)?;
        Ok(Self {
            o1,
            o2,
            swap_geoms,
            solver: GjkSolver::default(),
        })
    }

    /// Distance between the geometries at `tf1` and `tf2`, as [`distance`]; with
    /// timings enabled, `result.query.timings.user` gets the time taken in microseconds.
    ///
    /// # Errors
    /// The errors of the query.
    pub fn call(
        &mut self,
        tf1: &Transform3s,
        tf2: &Transform3s,
        request: &mut DistanceRequest,
        result: &mut DistanceResult,
    ) -> Result<f64, Error> {
        self.solver.set_distance_request(request);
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
        request: &mut DistanceRequest,
        result: &mut DistanceResult,
    ) -> Result<f64, Error> {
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
