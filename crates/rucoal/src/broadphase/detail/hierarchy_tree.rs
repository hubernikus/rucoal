//! Dynamic bounding volume hierarchy: a full binary tree whose leaves hold user data and
//! whose internal nodes hold the merged bounding volume of their children.
//!
//! Supports incremental insertion, removal and update of leaves, and rebuilding or
//! rebalancing the whole tree top-down, bottom-up, incrementally or by Morton codes.

use std::cmp::Ordering;
use std::fmt::Debug;

use super::morton::MortonFunctor;
use super::node_base::{NodeBase, NodeId};
use crate::math::Vec3s;

/// Axis-aligned box operations the hierarchy tree needs from its bounding volume.
///
/// Only the corners and the merge are required; the provided methods compute the same
/// formulas as the axis-aligned bounding box, so an implementation may keep them.
pub trait BoundingVolume: Clone + Debug + Default + PartialEq {
    /// Lower corner.
    fn min(&self) -> &Vec3s;

    /// Upper corner.
    fn max(&self) -> &Vec3s;

    /// Smallest volume enclosing `self` and `other`.
    #[must_use]
    fn merge(&self, other: &Self) -> Self;

    /// Whether `other` lies inside `self` (boundaries included).
    fn contain(&self, other: &Self) -> bool {
        let (a, b) = ((self.min(), self.max()), (other.min(), other.max()));
        (b.0[0] >= a.0[0])
            && (b.1[0] <= a.1[0])
            && (b.0[1] >= a.0[1])
            && (b.1[1] <= a.1[1])
            && (b.0[2] >= a.0[2])
            && (b.1[2] <= a.1[2])
    }

    /// Whether the volumes overlap; touching volumes overlap.
    fn overlap(&self, other: &Self) -> bool {
        let (min, max) = (self.min(), self.max());
        !(min[0] > other.max()[0]
            || min[1] > other.max()[1]
            || min[2] > other.max()[2]
            || max[0] < other.min()[0]
            || max[1] < other.min()[1]
            || max[2] < other.min()[2])
    }

    /// Distance between the volumes in metres, 0 when they overlap.
    fn distance(&self, other: &Self) -> f64 {
        let mut result = 0.0;
        for i in 0..3 {
            let (amin, amax) = (self.min()[i], self.max()[i]);
            let (bmin, bmax) = (other.min()[i], other.max()[i]);
            if amin > bmax {
                let delta = bmax - amin;
                result += delta * delta;
            } else if bmin > amax {
                let delta = amax - bmin;
                result += delta * delta;
            }
        }
        f64::sqrt(result)
    }

    /// Squared length of the diagonal, in square metres.
    fn size(&self) -> f64 {
        (self.max() - self.min()).norm_squared()
    }

    /// Centre.
    fn center(&self) -> Vec3s {
        (self.min() + self.max()) * 0.5
    }

    /// Extent along x in metres.
    fn width(&self) -> f64 {
        self.max()[0] - self.min()[0]
    }

    /// Extent along y in metres.
    fn height(&self) -> f64 {
        self.max()[1] - self.min()[1]
    }

    /// Extent along z in metres.
    fn depth(&self) -> f64 {
        self.max()[2] - self.min()[2]
    }

    /// Volume in cubic metres.
    fn volume(&self) -> f64 {
        self.width() * self.height() * self.depth()
    }
}

/// Which of `bv1` (0) and `bv2` (1) is closer to `query`, by the L1 distance of the centres.
pub(crate) fn select<BV: BoundingVolume>(query: &BV, bv1: &BV, bv2: &BV) -> usize {
    let v = query.min() + query.max();
    let v1 = v - (bv1.min() + bv1.max());
    let v2 = v - (bv2.min() + bv2.max());
    let d1 = v1[0].abs() + v1[1].abs() + v1[2].abs();
    let d2 = v2[0].abs() + v2[1].abs() + v2[2].abs();
    // NaN distances pick the second, as a failed `d1 < d2` does.
    usize::from(d1.partial_cmp(&d2) != Some(Ordering::Less))
}

/// Whether `n` leaves exceed `threshold`; a negative threshold is exceeded by any count.
fn exceeds(n: usize, threshold: i32) -> bool {
    usize::try_from(threshold).map_or(true, |t| n > t)
}

/// Dynamic bounding volume hierarchy over leaves of type `T`.
///
/// Nodes live in the tree's storage and are addressed by [`NodeId`]; freed slots are reused.
#[derive(Clone, Debug)]
pub struct HierarchyTree<BV, T> {
    nodes: Vec<NodeBase<BV, T>>,
    free_nodes: Vec<NodeId>,
    root_node: Option<NodeId>,
    n_leaves: usize,
    opath: u32,
    max_lookahead_level: i32,
    /// Top-down construction method: 0 splits at the median along the longest axis,
    /// 1 at the mean centre along the axis that splits most evenly.
    pub topdown_level: i32,
    /// Number of leaves at or below which a subtree is built bottom-up.
    pub bu_threshold: i32,
}

impl<BV: BoundingVolume, T> Default for HierarchyTree<BV, T> {
    fn default() -> Self {
        Self::new(16, 0)
    }
}

impl<BV: BoundingVolume, T> HierarchyTree<BV, T> {
    /// Empty tree that builds subtrees of up to `bu_threshold` leaves bottom-up and larger
    /// ones top-down with method `topdown_level`.
    #[must_use]
    pub fn new(bu_threshold: i32, topdown_level: i32) -> Self {
        Self {
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            root_node: None,
            n_leaves: 0,
            opath: 0,
            max_lookahead_level: -1,
            topdown_level,
            bu_threshold,
        }
    }

    /// Replaces the tree by one built from `leaves` and returns their ids in input order.
    ///
    /// `level` picks the method: 0 top-down; 1 Morton codes, then top-down below the
    /// code resolution; 2 Morton codes, then halving below it; 3 halving the Morton-sorted
    /// leaves. Other levels build top-down.
    pub fn init(&mut self, leaves: Vec<(BV, T)>, level: i32) -> Vec<NodeId> {
        self.clear();
        let ids: Vec<NodeId> = leaves
            .into_iter()
            .map(|(bv, data)| self.create_node(None, bv, Some(data), None))
            .collect();
        let mut work = ids.clone();
        if !work.is_empty() {
            match level {
                1 => self.init_morton(&mut work, Self::morton_recurse_0),
                2 => self.init_morton(&mut work, Self::morton_recurse_1),
                3 => self.init_morton(&mut work, |tree, l, _, _| tree.morton_recurse_2(l)),
                _ => self.root_node = Some(self.topdown(&mut work)),
            }
        }
        self.n_leaves = ids.len();
        self.max_lookahead_level = -1;
        self.opath = 0;
        ids
    }

    /// Inserts a leaf and returns its id.
    pub fn insert(&mut self, bv: BV, data: T) -> NodeId {
        let leaf = self.create_node(None, bv, Some(data), None);
        self.insert_leaf(self.root_node, leaf);
        self.n_leaves += 1;
        leaf
    }

    /// Removes a leaf and returns its data.
    ///
    /// # Panics
    /// If `leaf` is not a leaf of the tree, e.g. already removed.
    pub fn remove(&mut self, leaf: NodeId) -> Option<T> {
        self.assert_leaf(leaf);
        self.remove_leaf(leaf);
        let data = self.nodes[leaf.0].data.take();
        self.delete_node(leaf);
        self.n_leaves -= 1;
        data
    }

    /// Removes every node.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.free_nodes.clear();
        self.root_node = None;
        self.n_leaves = 0;
        self.max_lookahead_level = -1;
        self.opath = 0;
    }

    /// Whether the tree has no leaves.
    #[must_use]
    pub fn empty(&self) -> bool {
        self.root_node.is_none()
    }

    /// Removes `leaf` and inserts it again, below the ancestor `lookahead_level` levels above
    /// the nodes the removal changed, or below the root for a negative level.
    ///
    /// The tree may change even when the leaf's volume did not: it is reinserted as a
    /// right child.
    ///
    /// # Panics
    /// If `leaf` is not a leaf of the tree.
    pub fn update(&mut self, leaf: NodeId, lookahead_level: i32) {
        self.assert_leaf(leaf);
        let mut sub_root = self.remove_leaf(leaf);
        if let Some(mut node) = sub_root {
            if lookahead_level > 0 {
                for _ in 0..lookahead_level {
                    match self.nodes[node.0].parent {
                        Some(parent) => node = parent,
                        None => break,
                    }
                }
                sub_root = Some(node);
            } else {
                sub_root = self.root_node;
            }
        }
        self.insert_leaf(sub_root, leaf);
    }

    /// Sets the volume of `leaf` to `bv` and reinserts it, unless the leaf's volume
    /// already contains `bv`. Returns whether the tree changed.
    ///
    /// # Panics
    /// If `leaf` is not a leaf of the tree.
    pub fn update_bv(&mut self, leaf: NodeId, bv: BV) -> bool {
        self.assert_leaf(leaf);
        if self.nodes[leaf.0].bv.contain(&bv) {
            return false;
        }
        self.update_impl(leaf, bv);
        true
    }

    /// Height of the tree: edges from the root to the deepest leaf, 0 when empty.
    #[must_use]
    pub fn get_max_height(&self) -> usize {
        self.root_node.map_or(0, |root| self.max_height(root))
    }

    /// Depth of the deepest leaf, 0 when empty.
    #[must_use]
    pub fn get_max_depth(&self) -> usize {
        let mut max_depth = 0;
        if let Some(root) = self.root_node {
            self.max_depth(root, 0, &mut max_depth);
        }
        max_depth
    }

    /// Rebuilds the tree bottom-up, merging the pair with the smallest merged volume first.
    pub fn balance_bottomup(&mut self) {
        if let Some(root) = self.root_node {
            let mut leaves = Vec::with_capacity(self.n_leaves);
            self.fetch_leaves(root, &mut leaves, -1);
            self.bottomup(&mut leaves);
            self.root_node = Some(leaves[0]);
        }
    }

    /// Rebuilds the tree top-down.
    pub fn balance_topdown(&mut self) {
        if let Some(root) = self.root_node {
            let mut leaves = Vec::with_capacity(self.n_leaves);
            self.fetch_leaves(root, &mut leaves, -1);
            self.root_node = Some(self.topdown(&mut leaves));
        }
    }

    /// Reinserts `iterations` leaves (all leaves for a negative count), walking down a
    /// different path each time.
    pub fn balance_incremental(&mut self, iterations: i32) {
        let iterations = usize::try_from(iterations).unwrap_or(self.n_leaves);
        let Some(mut node) = self.root_node else {
            return;
        };
        for _ in 0..iterations {
            if let Some(root) = self.root_node {
                node = root;
            }
            let mut bit = 0;
            while self.nodes[node.0].is_internal() {
                let sorted = self.sort(node);
                if let Some(children) = self.nodes[sorted.0].children {
                    node = children[((self.opath >> bit) & 1) as usize];
                }
                bit = (bit + 1) & (u32::BITS - 1);
            }
            self.update(node, -1);
            self.opath = self.opath.wrapping_add(1);
        }
    }

    /// Recomputes every internal volume from its children, bottom-up.
    pub fn refit(&mut self) {
        self.refit_height();
    }

    /// [`refit`](Self::refit) that also returns [`get_max_height`](Self::get_max_height),
    /// found in the same pass.
    pub(crate) fn refit_height(&mut self) -> usize {
        self.root_node.map_or(0, |root| self.recurse_refit(root))
    }

    /// Data and volume of every leaf, in storage order.
    pub(crate) fn leaves_mut(&mut self) -> impl Iterator<Item = (&T, &mut BV)> {
        self.nodes
            .iter_mut()
            .filter_map(|n| n.data.as_ref().map(|data| (data, &mut n.bv)))
    }

    /// Leaves of the subtree rooted at `root`, left to right.
    #[must_use]
    pub fn extract_leaves(&self, root: NodeId) -> Vec<NodeId> {
        let mut leaves = Vec::new();
        self.extract_leaves_into(root, &mut leaves);
        leaves
    }

    fn extract_leaves_into(&self, root: NodeId, leaves: &mut Vec<NodeId>) {
        match self.nodes[root.0].children {
            Some([c0, c1]) => {
                self.extract_leaves_into(c0, leaves);
                self.extract_leaves_into(c1, leaves);
            }
            None => leaves.push(root),
        }
    }

    /// Number of leaves.
    #[must_use]
    pub fn size(&self) -> usize {
        self.n_leaves
    }

    /// Root node, `None` when empty.
    #[must_use]
    pub fn get_root(&self) -> Option<NodeId> {
        self.root_node
    }

    /// Node `id`.
    #[must_use]
    pub fn node(&self, id: NodeId) -> &NodeBase<BV, T> {
        &self.nodes[id.0]
    }

    /// Mutable node `id`; changing a leaf's volume needs a [`refit`](Self::refit) after.
    pub fn node_mut(&mut self, id: NodeId) -> &mut NodeBase<BV, T> {
        &mut self.nodes[id.0]
    }

    /// Builds a subtree from `l` by repeatedly merging the pair with the smallest merged
    /// volume; the subtree root ends up in `l[0]`.
    fn bottomup(&mut self, l: &mut [NodeId]) {
        let mut cur_end = l.len();
        while cur_end > 1 {
            let (mut min1, mut min2) = (0, 1);
            let mut min_size = f64::MAX;
            for i in 0..cur_end {
                for j in i + 1..cur_end {
                    let cur_size = self.nodes[l[i].0].bv.merge(&self.nodes[l[j].0].bv).size();
                    if cur_size < min_size {
                        min_size = cur_size;
                        min1 = i;
                        min2 = j;
                    }
                }
            }
            let n = [l[min1], l[min2]];
            let bv = self.nodes[n[0].0].bv.merge(&self.nodes[n[1].0].bv);
            l[min1] = self.create_node(None, bv, None, Some(n));
            cur_end -= 1;
            l.swap(min2, cur_end);
        }
    }

    /// Builds a subtree from the non-empty `l` top-down and returns its root.
    fn topdown(&mut self, l: &mut [NodeId]) -> NodeId {
        match self.topdown_level {
            1 => self.topdown_1(l),
            _ => self.topdown_0(l),
        }
    }

    fn max_height(&self, node: NodeId) -> usize {
        match self.nodes[node.0].children {
            Some([c0, c1]) => self.max_height(c0).max(self.max_height(c1)) + 1,
            None => 0,
        }
    }

    fn max_depth(&self, node: NodeId, depth: usize, max_depth: &mut usize) {
        match self.nodes[node.0].children {
            Some([c0, c1]) => {
                self.max_depth(c0, depth + 1, max_depth);
                self.max_depth(c1, depth + 1, max_depth);
            }
            None => *max_depth = (*max_depth).max(depth),
        }
    }

    fn merged_bv(&self, l: &[NodeId]) -> BV {
        let mut vol = self.nodes[l[0].0].bv.clone();
        for id in &l[1..] {
            vol = vol.merge(&self.nodes[id.0].bv);
        }
        vol
    }

    /// Splits at the median centre along the longest axis of the merged volume.
    fn topdown_0(&mut self, l: &mut [NodeId]) -> NodeId {
        let num_leaves = l.len();
        if num_leaves > 1 {
            if exceeds(num_leaves, self.bu_threshold) {
                let vol = self.merged_bv(l);
                let extent = [vol.width(), vol.height(), vol.depth()];
                let mut best_axis = 0;
                if extent[1] > extent[0] {
                    best_axis = 1;
                }
                if extent[2] > extent[best_axis] {
                    best_axis = 2;
                }

                let center = num_leaves / 2;
                let nodes = &self.nodes;
                l.select_nth_unstable_by(center, |a, b| {
                    nodes[a.0].bv.center()[best_axis].total_cmp(&nodes[b.0].bv.center()[best_axis])
                });

                let (left, right) = l.split_at_mut(center);
                let children = [self.topdown_0(left), self.topdown_0(right)];
                return self.create_node(None, vol, None, Some(children));
            }
            self.bottomup(l);
        }
        l[0]
    }

    /// Splits at the mean centre along the axis whose split is the most even.
    fn topdown_1(&mut self, l: &mut [NodeId]) -> NodeId {
        let num_leaves = l.len();
        if num_leaves > 1 {
            if exceeds(num_leaves, self.bu_threshold) {
                let mut split_p = self.nodes[l[0].0].bv.center();
                let mut vol = self.nodes[l[0].0].bv.clone();
                for id in &l[1..] {
                    split_p += self.nodes[id.0].bv.center();
                    vol = vol.merge(&self.nodes[id.0].bv);
                }
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "leaf counts stay far below 2^52"
                )]
                let num_leaves_f = num_leaves as f64;
                split_p /= num_leaves_f;

                let mut best_axis = None;
                let mut bestmidp = num_leaves;
                let mut splitcount = [[0_usize; 2]; 3];
                for id in l.iter() {
                    let x = self.nodes[id.0].bv.center() - split_p;
                    for (j, count) in splitcount.iter_mut().enumerate() {
                        count[usize::from(x[j] > 0.0)] += 1;
                    }
                }
                for (i, count) in splitcount.iter().enumerate() {
                    if count[0] > 0 && count[1] > 0 {
                        let midp = count[0].abs_diff(count[1]);
                        if midp < bestmidp {
                            best_axis = Some(i);
                            bestmidp = midp;
                        }
                    }
                }
                let best_axis = best_axis.unwrap_or(0);

                let split_value = split_p[best_axis];
                let mut lcenter = 0;
                for it in 0..num_leaves {
                    if self.nodes[l[it].0].bv.center()[best_axis] < split_value {
                        l.swap(it, lcenter);
                        lcenter += 1;
                    }
                }

                let (left, right) = l.split_at_mut(lcenter);
                let children = [self.topdown_1(left), self.topdown_1(right)];
                return self.create_node(None, vol, None, Some(children));
            }
            self.bottomup(l);
        }
        l[0]
    }

    /// Sorts the non-empty `l` by the Morton codes of the centres, builds with `recurse`
    /// and refits.
    fn init_morton(&mut self, l: &mut [NodeId], recurse: MortonRecurse<BV, T>) {
        let bound_bv = self.merged_bv(l);
        let coder = MortonFunctor::new(bound_bv.min(), bound_bv.max());
        for id in l.iter() {
            let node = &mut self.nodes[id.0];
            node.code = coder.code(&node.bv.center());
        }
        l.sort_by_key(|id| self.nodes[id.0].code);
        let bits = MortonFunctor::BITS - 1;
        self.root_node = Some(recurse(self, l, 1 << bits, bits));
        self.refit();
    }

    /// First index of the Morton-sorted `l` whose code is at least `split`.
    fn lower_bound(&self, l: &[NodeId], split: u32) -> usize {
        l.partition_point(|id| self.nodes[id.0].code < split)
    }

    /// Splits by Morton code bits, then top-down once the bits run out.
    fn morton_recurse_0(&mut self, l: &mut [NodeId], split: u32, bits: i32) -> NodeId {
        self.morton_recurse(l, split, bits, Self::morton_recurse_0, |tree, l, _| {
            tree.topdown(l)
        })
    }

    /// Splits by Morton code bits, then in halves once the bits run out.
    fn morton_recurse_1(&mut self, l: &mut [NodeId], split: u32, bits: i32) -> NodeId {
        self.morton_recurse(l, split, bits, Self::morton_recurse_1, |tree, l, bits| {
            let half = l.len() / 2;
            let (left, right) = l.split_at_mut(half);
            let children = [
                tree.morton_recurse_1(left, 0, bits - 1),
                tree.morton_recurse_1(right, 0, bits - 1),
            ];
            tree.create_node(None, BV::default(), None, Some(children))
        })
    }

    fn morton_recurse(
        &mut self,
        l: &mut [NodeId],
        split: u32,
        bits: i32,
        recurse: MortonRecurse<BV, T>,
        no_bits: impl FnOnce(&mut Self, &mut [NodeId], i32) -> NodeId,
    ) -> NodeId {
        let num_leaves = l.len();
        if num_leaves <= 1 {
            return l[0];
        }
        if bits <= 0 {
            return no_bits(self, l, bits);
        }
        let lcenter = self.lower_bound(l, split);
        let split1 = (split & !(1 << bits)) | (1 << (bits - 1));
        let split2 = split | (1 << (bits - 1));
        if lcenter == 0 {
            return recurse(self, l, split2, bits - 1);
        }
        if lcenter == num_leaves {
            return recurse(self, l, split1, bits - 1);
        }
        let (left, right) = l.split_at_mut(lcenter);
        let children = [
            recurse(self, left, split1, bits - 1),
            recurse(self, right, split2, bits - 1),
        ];
        self.create_node(None, BV::default(), None, Some(children))
    }

    /// Splits the Morton-sorted `l` in halves.
    fn morton_recurse_2(&mut self, l: &mut [NodeId]) -> NodeId {
        if l.len() <= 1 {
            return l[0];
        }
        let half = l.len() / 2;
        let (left, right) = l.split_at_mut(half);
        let children = [self.morton_recurse_2(left), self.morton_recurse_2(right)];
        self.create_node(None, BV::default(), None, Some(children))
    }

    fn update_impl(&mut self, leaf: NodeId, bv: BV) {
        let mut root = self.remove_leaf(leaf);
        if let Some(mut node) = root {
            if self.max_lookahead_level >= 0 {
                for _ in 0..self.max_lookahead_level {
                    match self.nodes[node.0].parent {
                        Some(parent) => node = parent,
                        None => break,
                    }
                }
                root = Some(node);
            } else {
                root = self.root_node;
            }
        }
        self.nodes[leaf.0].bv = bv;
        self.insert_leaf(root, leaf);
    }

    /// Swaps the internal node `n` with its parent when the parent's id is larger, so that
    /// repeated passes move nodes with smaller ids up. Returns the node now at `n`'s old place.
    fn sort(&mut self, node: NodeId) -> NodeId {
        let Some(parent) = self.nodes[node.0].parent else {
            return node;
        };
        if parent <= node {
            return node;
        }
        let (Some(node_children), Some(parent_children)) =
            (self.nodes[node.0].children, self.nodes[parent.0].children)
        else {
            return node;
        };
        let slot = self.index_of(node);
        let other = 1 - slot;
        let sibling = parent_children[other];
        let grandparent = self.nodes[parent.0].parent;
        match grandparent {
            Some(grandparent) => {
                let parent_slot = self.index_of(parent);
                if let Some(children) = &mut self.nodes[grandparent.0].children {
                    children[parent_slot] = node;
                }
            }
            None => self.root_node = Some(node),
        }
        self.nodes[sibling.0].parent = Some(node);
        self.nodes[parent.0].parent = Some(node);
        self.nodes[node.0].parent = grandparent;
        self.nodes[parent.0].children = Some(node_children);
        self.nodes[node_children[0].0].parent = Some(parent);
        self.nodes[node_children[1].0].parent = Some(parent);
        let mut children = [node; 2];
        children[slot] = parent;
        children[other] = sibling;
        self.nodes[node.0].children = Some(children);
        let bv = std::mem::take(&mut self.nodes[parent.0].bv);
        self.nodes[parent.0].bv = std::mem::replace(&mut self.nodes[node.0].bv, bv);
        parent
    }

    /// Inserts `leaf` into the subtree at `sub_root`: walks down to the closest leaf and
    /// replaces it by an internal node with that leaf and `leaf` as children, then grows
    /// the ancestors' volumes until one already contains its child.
    fn insert_leaf(&mut self, sub_root: Option<NodeId>, leaf: NodeId) {
        let Some(root) = self.root_node else {
            self.root_node = Some(leaf);
            self.nodes[leaf.0].parent = None;
            return;
        };
        let mut sibling = sub_root.unwrap_or(root);
        while let Some(children) = self.nodes[sibling.0].children {
            let leaf_bv = &self.nodes[leaf.0].bv;
            let k = select(
                leaf_bv,
                &self.nodes[children[0].0].bv,
                &self.nodes[children[1].0].bv,
            );
            sibling = children[k];
        }
        let prev = self.nodes[sibling.0].parent;
        let sibling_slot = self.index_of(sibling);
        let bv = self.nodes[leaf.0].bv.merge(&self.nodes[sibling.0].bv);
        // Makes `node` the parent of `sibling` and `leaf`, with `leaf` the right child.
        let mut node = self.create_node(prev, bv, None, Some([sibling, leaf]));
        if let Some(mut prev) = prev {
            if let Some(children) = &mut self.nodes[prev.0].children {
                children[sibling_slot] = node;
            }
            loop {
                if self.nodes[prev.0].bv.contain(&self.nodes[node.0].bv) {
                    break;
                }
                if let Some([c0, c1]) = self.nodes[prev.0].children {
                    self.nodes[prev.0].bv = self.nodes[c0.0].bv.merge(&self.nodes[c1.0].bv);
                }
                node = prev;
                match self.nodes[node.0].parent {
                    Some(parent) => prev = parent,
                    None => break,
                }
            }
        } else {
            self.root_node = Some(node);
        }
    }

    /// Detaches `leaf`, replacing its parent by its sibling, and shrinks the ancestors'
    /// volumes until one does not change. The leaf itself stays allocated.
    ///
    /// Returns the lowest ancestor whose volume did not change (the root if all did), or
    /// `None` when the tree became empty.
    fn remove_leaf(&mut self, leaf: NodeId) -> Option<NodeId> {
        if self.root_node == Some(leaf) {
            self.root_node = None;
            return None;
        }
        let parent = self.nodes[leaf.0].parent?;
        let prev = self.nodes[parent.0].parent;
        let sibling = self.nodes[parent.0].children?[1 - self.index_of(leaf)];
        if let Some(prev) = prev {
            let k = self.index_of(parent);
            if let Some(children) = &mut self.nodes[prev.0].children {
                children[k] = sibling;
            }
            self.nodes[sibling.0].parent = Some(prev);
            self.delete_node(parent);
            let mut cur = Some(prev);
            while let Some(p) = cur {
                let Some([c0, c1]) = self.nodes[p.0].children else {
                    break;
                };
                let new_bv = self.nodes[c0.0].bv.merge(&self.nodes[c1.0].bv);
                if new_bv == self.nodes[p.0].bv {
                    break;
                }
                self.nodes[p.0].bv = new_bv;
                cur = self.nodes[p.0].parent;
            }
            cur.or(self.root_node)
        } else {
            self.root_node = Some(sibling);
            self.nodes[sibling.0].parent = None;
            self.delete_node(parent);
            self.root_node
        }
    }

    /// Frees the internal nodes of the subtree at `root` down to `depth` levels (all levels
    /// for a negative depth) and collects the nodes below them.
    fn fetch_leaves(&mut self, root: NodeId, leaves: &mut Vec<NodeId>, depth: i32) {
        match self.nodes[root.0].children {
            Some([c0, c1]) if depth != 0 => {
                self.fetch_leaves(c0, leaves, depth - 1);
                self.fetch_leaves(c1, leaves, depth - 1);
                self.delete_node(root);
            }
            _ => leaves.push(root),
        }
    }

    /// A stale id would otherwise relink a freed slot and corrupt the free list.
    fn assert_leaf(&self, id: NodeId) {
        assert!(
            self.nodes.get(id.0).is_some_and(|n| n.data.is_some()),
            "{id:?} is not a leaf of this tree"
        );
    }

    /// Child slot of `node` in its parent; `node` must have a parent.
    fn index_of(&self, node: NodeId) -> usize {
        let parent = self.nodes[node.0].parent;
        usize::from(
            parent
                .and_then(|p| self.nodes[p.0].children)
                .is_some_and(|c| c[1] == node),
        )
    }

    fn create_node(
        &mut self,
        parent: Option<NodeId>,
        bv: BV,
        data: Option<T>,
        children: Option<[NodeId; 2]>,
    ) -> NodeId {
        let node = NodeBase {
            bv,
            parent,
            children,
            data,
            code: 0,
        };
        let id = if let Some(id) = self.free_nodes.pop() {
            self.nodes[id.0] = node;
            id
        } else {
            self.nodes.push(node);
            NodeId(self.nodes.len() - 1)
        };
        if let Some(children) = children {
            for child in children {
                self.nodes[child.0].parent = Some(id);
            }
        }
        id
    }

    fn delete_node(&mut self, node: NodeId) {
        let n = &mut self.nodes[node.0];
        n.children = None;
        n.data = None;
        n.parent = None;
        self.free_nodes.push(node);
    }

    /// Refits the subtree at `node` and returns its height; recurses into internal
    /// children only, so leaves cost no call.
    fn recurse_refit(&mut self, node: NodeId) -> usize {
        let Some([c0, c1]) = self.nodes[node.0].children else {
            return 0;
        };
        let mut height = 0;
        for c in [c0, c1] {
            if self.nodes[c.0].children.is_some() {
                height = height.max(self.recurse_refit(c));
            }
        }
        self.nodes[node.0].bv = self.nodes[c0.0].bv.merge(&self.nodes[c1.0].bv);
        height + 1
    }
}

/// Builder of a subtree from Morton-sorted leaves, a split code and the bit to split at.
type MortonRecurse<BV, T> = fn(&mut HierarchyTree<BV, T>, &mut [NodeId], u32, i32) -> NodeId;

#[cfg(test)]
mod tests;
