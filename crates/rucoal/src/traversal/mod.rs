//! Traversal of BVH, height field, octree and shape pairs.
//!
//! A traversal node exposes two trees (a shape is a single leaf) and the tests between
//! their volumes and leaves; [`collision_node`] runs the recursion of
//! [`traversal_recurse`] over it. [`mesh_queries`] picks the node for each bounding volume
//! type.

pub mod bvh_front;
pub mod collision_node;
pub mod mesh_queries;
pub mod shape_shape_func;
pub mod traversal_node_base;
pub mod traversal_node_bvh_shape;
pub mod traversal_node_bvhs;
pub mod traversal_node_hfield_shape;
pub mod traversal_node_octree;
pub mod traversal_recurse;

pub use bvh_front::{BvhFrontList, BvhFrontNode};
pub use collision_node::{collide, distance};
pub use mesh_queries::MeshQueries;
pub use shape_shape_func::{AnyShapeRef, AsShapeRef};
pub use traversal_node_base::{
    CollisionTraversalNode, DistanceTraversalNode, TraversalNode, TraversalStatistics,
};
pub use traversal_node_bvh_shape::{
    MeshShapeCollisionTraversalNode, MeshShapeDistanceTraversalNode,
};
pub use traversal_node_bvhs::{
    Aligned, MeshCollisionTraversalNode, MeshDistanceTraversalNode, Oriented, OrientedBv,
    OrientedDistanceBv, RelativeTransformation, TraversalBv,
};
