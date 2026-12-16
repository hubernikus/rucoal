//! Mesh-mesh and mesh-shape queries per bounding volume type.
//!
//! Each volume type picks its traversal: axis-aligned volumes ([`Aabb`], [`Kdop`]) move
//! copies of the meshes into the world frame and rebuild their hierarchies; oriented
//! volumes test through the poses. Boxes ([`Obb`]) use the oriented traversal for
//! collision only, as their distance is a lower bound; swept rectangles ([`Rss`]) use it
//! for all but mesh-mesh collision.

use super::collision_node::{collide, distance};
use super::shape_shape_func::AsShapeRef;
use super::traversal_node_bvh_shape::{
    MeshShapeCollisionTraversalNode, MeshShapeDistanceTraversalNode,
};
use super::traversal_node_bvhs::{
    Aligned, MeshCollisionTraversalNode, MeshDistanceTraversalNode, Oriented, OrientedBv,
    OrientedDistanceBv, TraversalBv,
};
use crate::Error;
use crate::bv::aabb::Aabb;
use crate::bv::kdop::Kdop;
use crate::bv::kios::Kios;
use crate::bv::obb::Obb;
use crate::bv::obbrss::Obbrss;
use crate::bv::rss::Rss;
use crate::bvh::BvhModel;
use crate::collision::{CollisionRequest, CollisionResult, DistanceRequest, DistanceResult};
use crate::math::Transform3s;
use crate::narrowphase::gjk_solver::GjkSolver;
use crate::shape::geometric_shapes_utility::ComputeBv;

const NEGATIVE_MARGIN: Error =
    Error::InvalidArgument("Negative security margin are not handled yet for BVHModel");

/// Queries between triangle meshes, and between a triangle mesh and a shape, with the
/// traversal suited to the volume type.
///
/// Each query returns at once if `result` already satisfies `request`.
pub trait MeshQueries: TraversalBv {
    /// Collision of `model1` at `tf1` and `model2` at `tf2`; returns the number of
    /// contacts.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] unless both models are triangle meshes.
    fn mesh_collide(
        model1: &BvhModel<Self>,
        tf1: &Transform3s,
        model2: &BvhModel<Self>,
        tf2: &Transform3s,
        request: &CollisionRequest,
        result: &mut CollisionResult,
    ) -> Result<usize, Error>;

    /// Distance between `model1` at `tf1` and `model2` at `tf2`; returns the minimum
    /// distance of `result`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] unless both models are triangle meshes.
    fn mesh_distance(
        model1: &BvhModel<Self>,
        tf1: &Transform3s,
        model2: &BvhModel<Self>,
        tf2: &Transform3s,
        request: &DistanceRequest,
        result: &mut DistanceResult,
    ) -> Result<f64, Error>;

    /// Collision of `model1` at `tf1` and `shape` at `tf2`; returns the number of
    /// contacts.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] for a negative security margin or a model that is no
    /// triangle mesh; [`Error::Runtime`] for a shape whose volume cannot be computed; the
    /// narrow phase errors.
    fn mesh_shape_collide<S: AsShapeRef + ComputeBv<Self>>(
        model1: &BvhModel<Self>,
        tf1: &Transform3s,
        shape: &S,
        tf2: &Transform3s,
        solver: &mut GjkSolver,
        request: &CollisionRequest,
        result: &mut CollisionResult,
    ) -> Result<usize, Error>;

    /// Distance between `model1` at `tf1` and `shape` at `tf2`; returns the minimum
    /// distance of `result`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] for a model that is no triangle mesh; [`Error::Runtime`]
    /// for a shape whose volume cannot be computed; the narrow phase errors.
    fn mesh_shape_distance<S: AsShapeRef + ComputeBv<Self>>(
        model1: &BvhModel<Self>,
        tf1: &Transform3s,
        shape: &S,
        tf2: &Transform3s,
        solver: &mut GjkSolver,
        request: &DistanceRequest,
        result: &mut DistanceResult,
    ) -> Result<f64, Error>;
}

fn aligned_mesh_collide<BV: TraversalBv>(
    model1: &BvhModel<BV>,
    tf1: &Transform3s,
    model2: &BvhModel<BV>,
    tf2: &Transform3s,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    if request.is_satisfied(result) {
        return Ok(result.num_contacts());
    }
    let (mut m1, mut tf1) = (model1.clone(), *tf1);
    let (mut m2, mut tf2) = (model2.clone(), *tf2);
    let mut node = MeshCollisionTraversalNode::<BV, Aligned>::new(
        &mut m1, &mut tf1, &mut m2, &mut tf2, request, result, false, false,
    )?;
    collide(&mut node, None, true)?;
    Ok(result.num_contacts())
}

fn oriented_mesh_collide<BV: OrientedBv>(
    model1: &BvhModel<BV>,
    tf1: &Transform3s,
    model2: &BvhModel<BV>,
    tf2: &Transform3s,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    if request.is_satisfied(result) {
        return Ok(result.num_contacts());
    }
    let mut node =
        MeshCollisionTraversalNode::<BV, Oriented>::new(model1, tf1, model2, tf2, request, result)?;
    collide(&mut node, None, true)?;
    Ok(result.num_contacts())
}

fn aligned_mesh_distance<BV: TraversalBv>(
    model1: &BvhModel<BV>,
    tf1: &Transform3s,
    model2: &BvhModel<BV>,
    tf2: &Transform3s,
    request: &DistanceRequest,
    result: &mut DistanceResult,
) -> Result<f64, Error> {
    if request.is_satisfied(result) {
        return Ok(result.min_distance);
    }
    let (mut m1, mut tf1) = (model1.clone(), *tf1);
    let (mut m2, mut tf2) = (model2.clone(), *tf2);
    let mut node = MeshDistanceTraversalNode::<BV, Aligned>::new(
        &mut m1, &mut tf1, &mut m2, &mut tf2, request, result, false, false,
    )?;
    distance(&mut node, None, 2)?;
    Ok(result.min_distance)
}

fn oriented_mesh_distance<BV: OrientedDistanceBv>(
    model1: &BvhModel<BV>,
    tf1: &Transform3s,
    model2: &BvhModel<BV>,
    tf2: &Transform3s,
    request: &DistanceRequest,
    result: &mut DistanceResult,
) -> Result<f64, Error> {
    if request.is_satisfied(result) {
        return Ok(result.min_distance);
    }
    let mut node =
        MeshDistanceTraversalNode::<BV, Oriented>::new(model1, tf1, model2, tf2, request, result)?;
    distance(&mut node, None, 2)?;
    Ok(result.min_distance)
}

fn aligned_mesh_shape_collide<BV: TraversalBv, S: AsShapeRef + ComputeBv<BV>>(
    model1: &BvhModel<BV>,
    tf1: &Transform3s,
    shape: &S,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    if request.is_satisfied(result) {
        return Ok(result.num_contacts());
    }
    if request.security_margin < 0.0 {
        return Err(NEGATIVE_MARGIN);
    }
    let (mut m1, mut tf1) = (model1.clone(), *tf1);
    let mut node = MeshShapeCollisionTraversalNode::<BV, S, Aligned>::new(
        &mut m1, &mut tf1, shape, tf2, solver, request, result, false, false,
    )?;
    collide(&mut node, None, true)?;
    Ok(result.num_contacts())
}

fn oriented_mesh_shape_collide<BV: OrientedBv, S: AsShapeRef + ComputeBv<BV>>(
    model1: &BvhModel<BV>,
    tf1: &Transform3s,
    shape: &S,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &CollisionRequest,
    result: &mut CollisionResult,
) -> Result<usize, Error> {
    if request.is_satisfied(result) {
        return Ok(result.num_contacts());
    }
    if request.security_margin < 0.0 {
        return Err(NEGATIVE_MARGIN);
    }
    let mut node = MeshShapeCollisionTraversalNode::<BV, S, Oriented>::new(
        model1, tf1, shape, tf2, solver, request, result,
    )?;
    collide(&mut node, None, true)?;
    Ok(result.num_contacts())
}

fn aligned_mesh_shape_distance<BV: TraversalBv, S: AsShapeRef + ComputeBv<BV>>(
    model1: &BvhModel<BV>,
    tf1: &Transform3s,
    shape: &S,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &DistanceRequest,
    result: &mut DistanceResult,
) -> Result<f64, Error> {
    if request.is_satisfied(result) {
        return Ok(result.min_distance);
    }
    let (mut m1, mut tf1) = (model1.clone(), *tf1);
    let mut node = MeshShapeDistanceTraversalNode::<BV, S, Aligned>::new(
        &mut m1, &mut tf1, shape, tf2, solver, request, result, false, false,
    )?;
    distance(&mut node, None, 2)?;
    Ok(result.min_distance)
}

fn oriented_mesh_shape_distance<BV: OrientedDistanceBv, S: AsShapeRef + ComputeBv<BV>>(
    model1: &BvhModel<BV>,
    tf1: &Transform3s,
    shape: &S,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    request: &DistanceRequest,
    result: &mut DistanceResult,
) -> Result<f64, Error> {
    if request.is_satisfied(result) {
        return Ok(result.min_distance);
    }
    let mut node = MeshShapeDistanceTraversalNode::<BV, S, Oriented>::new(
        model1, tf1, shape, tf2, solver, request, result,
    )?;
    distance(&mut node, None, 2)?;
    Ok(result.min_distance)
}

/// Implements [`MeshQueries`] with the given traversal per query.
macro_rules! mesh_queries {
    ($bv:ty, $collide:ident, $distance:ident, $shape_collide:ident, $shape_distance:ident) => {
        impl MeshQueries for $bv {
            fn mesh_collide(
                model1: &BvhModel<Self>,
                tf1: &Transform3s,
                model2: &BvhModel<Self>,
                tf2: &Transform3s,
                request: &CollisionRequest,
                result: &mut CollisionResult,
            ) -> Result<usize, Error> {
                $collide(model1, tf1, model2, tf2, request, result)
            }

            fn mesh_distance(
                model1: &BvhModel<Self>,
                tf1: &Transform3s,
                model2: &BvhModel<Self>,
                tf2: &Transform3s,
                request: &DistanceRequest,
                result: &mut DistanceResult,
            ) -> Result<f64, Error> {
                $distance(model1, tf1, model2, tf2, request, result)
            }

            fn mesh_shape_collide<S: AsShapeRef + ComputeBv<Self>>(
                model1: &BvhModel<Self>,
                tf1: &Transform3s,
                shape: &S,
                tf2: &Transform3s,
                solver: &mut GjkSolver,
                request: &CollisionRequest,
                result: &mut CollisionResult,
            ) -> Result<usize, Error> {
                $shape_collide(model1, tf1, shape, tf2, solver, request, result)
            }

            fn mesh_shape_distance<S: AsShapeRef + ComputeBv<Self>>(
                model1: &BvhModel<Self>,
                tf1: &Transform3s,
                shape: &S,
                tf2: &Transform3s,
                solver: &mut GjkSolver,
                request: &DistanceRequest,
                result: &mut DistanceResult,
            ) -> Result<f64, Error> {
                $shape_distance(model1, tf1, shape, tf2, solver, request, result)
            }
        }
    };
}

macro_rules! aligned_mesh_queries {
    ($($bv:ty),*) => {$(
        mesh_queries!(
            $bv,
            aligned_mesh_collide,
            aligned_mesh_distance,
            aligned_mesh_shape_collide,
            aligned_mesh_shape_distance
        );
    )*};
}

macro_rules! oriented_mesh_queries {
    ($($bv:ty),*) => {$(
        mesh_queries!(
            $bv,
            oriented_mesh_collide,
            oriented_mesh_distance,
            oriented_mesh_shape_collide,
            oriented_mesh_shape_distance
        );
    )*};
}

aligned_mesh_queries!(Aabb, Kdop<16>, Kdop<18>, Kdop<24>);
oriented_mesh_queries!(Kios, Obbrss);
mesh_queries!(
    Rss,
    aligned_mesh_collide,
    oriented_mesh_distance,
    oriented_mesh_shape_collide,
    oriented_mesh_shape_distance
);
mesh_queries!(
    Obb,
    oriented_mesh_collide,
    aligned_mesh_distance,
    oriented_mesh_shape_collide,
    aligned_mesh_shape_distance
);
