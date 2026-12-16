//! Broad phase collision managers: cull object pairs whose bounding volumes are apart
//! before any narrow phase query runs.

pub mod broadphase_callbacks;
pub mod broadphase_collision_manager;
pub mod broadphase_dynamic_aabb_tree;
pub mod default_broadphase_callbacks;
pub mod detail;

pub use broadphase_callbacks::{CollisionCallBackBase, DistanceCallBackBase};
pub use broadphase_collision_manager::{BroadPhaseCollisionManager, BroadPhaseObject};
pub use broadphase_dynamic_aabb_tree::DynamicAABBTreeCollisionManager;
pub use default_broadphase_callbacks::{
    CollisionCallBackCollect, CollisionData, DistanceData, default_collision_function,
    default_distance_function,
};
pub use detail::hierarchy_tree::{BoundingVolume, HierarchyTree};
pub use detail::node_base::{NodeBase, NodeId};

#[cfg(test)]
pub(crate) mod test_support;
