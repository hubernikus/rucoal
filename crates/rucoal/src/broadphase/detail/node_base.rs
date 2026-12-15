//! Node of a bounding volume hierarchy tree.

/// Index of a node in its [`HierarchyTree`](super::hierarchy_tree::HierarchyTree).
///
/// Ids order like the nodes' slots in the tree's storage; incremental balancing uses that
/// order to decide which of a node and its parent moves up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub(crate) usize);

/// Node of a hierarchy tree: a leaf holding user data, or an internal node with two children.
#[derive(Clone, Debug)]
pub struct NodeBase<BV, T> {
    /// Bounding volume of the node.
    pub bv: BV,
    /// Parent node, `None` for the root (and for nodes not attached to a tree).
    pub parent: Option<NodeId>,
    /// Children of an internal node, `None` for a leaf.
    pub children: Option<[NodeId; 2]>,
    /// Data of a leaf, `None` for an internal node.
    pub data: Option<T>,
    /// Morton code of the bounding volume's centre, set while building a tree by Morton codes.
    pub code: u32,
}

impl<BV, T> NodeBase<BV, T> {
    /// Whether the node is a leaf.
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.children.is_none()
    }

    /// Whether the node is an internal node.
    #[must_use]
    pub fn is_internal(&self) -> bool {
        !self.is_leaf()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_and_internal() {
        let mut node = NodeBase {
            bv: (),
            parent: None,
            children: None,
            data: Some(1),
            code: 0,
        };
        assert!(node.is_leaf() && !node.is_internal());
        node.children = Some([NodeId(0), NodeId(1)]);
        assert!(node.is_internal() && !node.is_leaf());
    }
}
