//! Front list of a BVH traversal: the node pairs where it stopped, to restart from.

/// Pair of nodes, one per tree, where a traversal stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BvhFrontNode {
    /// Node in the first tree.
    pub left: usize,
    /// Node in the second tree.
    pub right: usize,
    /// False once a later traversal descended below this pair.
    pub valid: bool,
}

impl BvhFrontNode {
    /// Valid pair `(left, right)`.
    #[must_use]
    pub const fn new(left: usize, right: usize) -> Self {
        Self {
            left,
            right,
            valid: true,
        }
    }
}

/// Node pairs where a traversal stopped, in the order it reached them.
pub type BvhFrontList = Vec<BvhFrontNode>;

/// Appends `(b1, b2)` to the front list, if there is one.
pub fn update_front_list(front_list: Option<&mut BvhFrontList>, b1: usize, b2: usize) {
    if let Some(front_list) = front_list {
        front_list.push(BvhFrontNode::new(b1, b2));
    }
}
