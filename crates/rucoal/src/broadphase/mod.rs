//! Broad phase collision managers: cull object pairs whose bounding volumes are apart
//! before any narrow phase query runs.

pub mod detail;

pub use detail::hierarchy_tree::{BoundingVolume, HierarchyTree};
pub use detail::node_base::{NodeBase, NodeId};

#[cfg(test)]
pub(crate) mod test_support;
