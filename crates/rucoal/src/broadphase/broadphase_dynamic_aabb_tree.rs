//! Broad phase manager keeping the objects' axis-aligned boxes in a dynamic hierarchy tree.
//!
//! Queries descend the tree and skip subtrees whose boxes do not overlap (collision) or are
//! farther than the smallest distance so far (distance). Half-spaces and planes, whose
//! boxes are infinite, are tested with their exact overlap instead of their boxes.

use std::collections::HashMap;

use super::broadphase_callbacks::{CollisionCallBackBase, DistanceCallBackBase};
use super::broadphase_collision_manager::{BroadPhaseCollisionManager, BroadPhaseObject};
use super::detail::hierarchy_tree::{BoundingVolume, HierarchyTree, select};
use super::detail::node_base::NodeId;
use crate::Error;

type Tree<O> = HierarchyTree<<O as BroadPhaseObject>::BV, O>;

/// Broad phase manager over a dynamic tree of axis-aligned boxes.
#[derive(Clone, Debug)]
pub struct DynamicAABBTreeCollisionManager<O: BroadPhaseObject> {
    /// Tree height above the balanced height (log2 of the object count) from which
    /// [`setup`](BroadPhaseCollisionManager::setup) rebuilds the tree top-down instead of
    /// reinserting a few leaves.
    pub max_tree_nonbalanced_level: i32,
    /// Number of leaves reinserted by an incremental balance.
    pub tree_incremental_balance_pass: i32,
    /// Construction method when registering objects into an empty manager, see
    /// [`HierarchyTree::init`].
    pub tree_init_level: i32,
    dtree: Tree<O>,
    table: HashMap<O, NodeId>,
    setup_: bool,
}

impl<O: BroadPhaseObject> Default for DynamicAABBTreeCollisionManager<O> {
    fn default() -> Self {
        Self::new()
    }
}

impl<O: BroadPhaseObject> DynamicAABBTreeCollisionManager<O> {
    /// Empty manager; subtrees of up to 2 leaves are built bottom-up, larger ones by
    /// median split.
    #[must_use]
    pub fn new() -> Self {
        Self {
            max_tree_nonbalanced_level: 10,
            tree_incremental_balance_pass: 10,
            tree_init_level: 0,
            dtree: HierarchyTree::new(2, 0),
            table: HashMap::new(),
            setup_: false,
        }
    }

    /// The tree; its `bu_threshold` and `topdown_level` set how it is rebuilt.
    #[must_use]
    pub fn get_tree(&self) -> &Tree<O> {
        &self.dtree
    }

    /// The tree, mutable.
    pub fn get_tree_mut(&mut self) -> &mut Tree<O> {
        &mut self.dtree
    }

    /// Balances the tree of height `height`: reinserts a few leaves when it is close to
    /// balanced, rebuilds it top-down otherwise.
    fn balance(&mut self, height: usize) {
        let num = self.dtree.size();
        if num == 0 {
            self.setup_ = true;
            return;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "object counts stay far below 2^52"
        )]
        let unbalance = height as f64 - (num as f64).ln() / 2.0_f64.ln();
        if unbalance < f64::from(self.max_tree_nonbalanced_level) {
            self.dtree
                .balance_incremental(self.tree_incremental_balance_pass);
        } else {
            self.dtree.balance_topdown();
        }
        self.setup_ = true;
    }

    fn update_impl(&mut self, updated_obj: &O) {
        if let Some(&node) = self.table.get(updated_obj) {
            let aabb = updated_obj.aabb();
            if self.dtree.node(node).bv != aabb {
                self.dtree.update_bv(node, aabb);
            }
        }
        self.setup_ = false;
    }
}

impl<O: BroadPhaseObject> BroadPhaseCollisionManager<O> for DynamicAABBTreeCollisionManager<O> {
    /// Adds objects; into an empty manager, builds the tree at once with
    /// [`tree_init_level`](Self::tree_init_level).
    fn register_objects(&mut self, other_objs: &[O]) {
        if other_objs.is_empty() {
            return;
        }
        if self.size() > 0 {
            for obj in other_objs {
                self.register_object(obj.clone());
            }
        } else {
            let leaves = other_objs
                .iter()
                .map(|obj| (obj.aabb(), obj.clone()))
                .collect();
            let ids = self.dtree.init(leaves, self.tree_init_level);
            self.table.reserve(other_objs.len());
            for (obj, id) in other_objs.iter().zip(ids) {
                self.table.insert(obj.clone(), id);
            }
            self.setup_ = true;
        }
    }

    fn register_object(&mut self, obj: O) {
        let node = self.dtree.insert(obj.aabb(), obj.clone());
        self.table.insert(obj, node);
    }

    fn unregister_object(&mut self, obj: &O) {
        if let Some(node) = self.table.remove(obj) {
            self.dtree.remove(node);
        }
    }

    /// Balances the tree: reinserts a few leaves when it is close to balanced, rebuilds it
    /// top-down otherwise.
    fn setup(&mut self) {
        if !self.setup_ {
            self.balance(self.dtree.get_max_height());
        }
    }

    fn update(&mut self) -> Result<(), Error> {
        // Table entries are distinct live leaves, so equal counts mean the table holds every
        // leaf and storage order, read sequentially, refreshes the same boxes. An object
        // registered twice leaves an extra leaf that keeps its box.
        if self.table.len() == self.dtree.size() {
            for (obj, bv) in self.dtree.leaves_mut() {
                store_box(bv, obj.aabb())?;
            }
        } else {
            for (obj, &node) in &self.table {
                store_box(&mut self.dtree.node_mut(node).bv, obj.aabb())?;
            }
        }
        let height = self.dtree.refit_height();
        self.balance(height);
        Ok(())
    }

    fn update_object(&mut self, updated_obj: &O) -> Result<(), Error> {
        self.update_impl(updated_obj);
        self.setup();
        Ok(())
    }

    fn update_objects(&mut self, updated_objs: &[O]) -> Result<(), Error> {
        for obj in updated_objs {
            self.update_impl(obj);
        }
        self.setup();
        Ok(())
    }

    fn clear(&mut self) {
        self.dtree.clear();
        self.table.clear();
    }

    fn get_objects(&self) -> Vec<O> {
        self.table.keys().cloned().collect()
    }

    fn collide_object(&self, obj: &O, callback: &mut dyn CollisionCallBackBase<O>) {
        callback.init();
        if let Some(root) = self.dtree.get_root() {
            collision_recurse_query(&self.dtree, root, &Query::new(obj), callback);
        }
    }

    fn distance_object(&self, obj: &O, callback: &mut dyn DistanceCallBackBase<O>) {
        callback.init();
        if let Some(root) = self.dtree.get_root() {
            let mut min_dist = f64::MAX;
            distance_recurse_query(&self.dtree, root, &Query::new(obj), callback, &mut min_dist);
        }
    }

    fn collide(&self, callback: &mut dyn CollisionCallBackBase<O>) {
        callback.init();
        if let Some(root) = self.dtree.get_root() {
            self_collision_recurse(&self.dtree, root, callback);
        }
    }

    fn distance(&self, callback: &mut dyn DistanceCallBackBase<O>) {
        callback.init();
        if let Some(root) = self.dtree.get_root() {
            let mut min_dist = f64::MAX;
            self_distance_recurse(&self.dtree, root, callback, &mut min_dist);
        }
    }

    fn collide_manager(&self, other_manager: &Self, callback: &mut dyn CollisionCallBackBase<O>) {
        callback.init();
        if let (Some(r1), Some(r2)) = (self.dtree.get_root(), other_manager.dtree.get_root()) {
            let trees = (&self.dtree, &other_manager.dtree);
            collision_recurse(trees, r1, r2, callback);
        }
    }

    fn distance_manager(&self, other_manager: &Self, callback: &mut dyn DistanceCallBackBase<O>) {
        callback.init();
        if let (Some(r1), Some(r2)) = (self.dtree.get_root(), other_manager.dtree.get_root()) {
            let mut min_dist = f64::MAX;
            let trees = (&self.dtree, &other_manager.dtree);
            distance_recurse(trees, r1, r2, callback, &mut min_dist);
        }
    }

    fn empty(&self) -> bool {
        self.dtree.empty()
    }

    fn size(&self) -> usize {
        self.dtree.size()
    }
}

/// Stores `aabb` in `bv`; fails if it has no volume.
fn store_box<BV: BoundingVolume>(bv: &mut BV, aabb: BV) -> Result<(), Error> {
    // From the local copy: reading the volume back from the node stalls on the store.
    let volume = aabb.volume();
    *bv = aabb;
    if volume <= 0.0 {
        return Err(Error::InvalidArgument(
            "The bounding volume has a negative volume.",
        ));
    }
    Ok(())
}

/// An object with its box and unboundedness, read once for all the tests of a query.
struct Query<'a, O: BroadPhaseObject> {
    obj: &'a O,
    bv: O::BV,
    unbounded: bool,
}

impl<'a, O: BroadPhaseObject> Query<'a, O> {
    fn new(obj: &'a O) -> Self {
        Self {
            obj,
            bv: obj.aabb(),
            unbounded: obj.is_unbounded(),
        }
    }
}

/// Calls `callback` on two objects whose boxes overlap; a half-space or plane is tested
/// exactly against the other's box, and two of them are always passed on.
fn leaf_collide<O: BroadPhaseObject>(
    o1: &O,
    o2: &Query<'_, O>,
    callback: &mut dyn CollisionCallBackBase<O>,
) -> bool {
    let overlap = match (o1.is_unbounded(), o2.unbounded) {
        (true, true) => true,
        (true, false) => o1.overlap_unbounded(&o2.bv),
        (false, true) => o2.obj.overlap_unbounded(&o1.aabb()),
        (false, false) => o1.aabb().overlap(&o2.bv),
    };
    overlap && callback.collide(o1, o2.obj)
}

/// Whether two nodes, at most one of them a leaf (`leaf1`/`leaf2` its object), overlap.
fn node_collide<O: BroadPhaseObject>(
    bv1: &O::BV,
    leaf1: Option<&O>,
    bv2: &O::BV,
    leaf2: Option<&O>,
) -> bool {
    if let Some(o1) = leaf1.filter(|o| o.is_unbounded()) {
        return o1.overlap_unbounded(bv2);
    }
    if let Some(o2) = leaf2.filter(|o| o.is_unbounded()) {
        return o2.overlap_unbounded(bv1);
    }
    bv1.overlap(bv2)
}

/// Collision of the subtrees `root1` of `trees.0` and `root2` of `trees.1`; descends into
/// the larger box first.
fn collision_recurse<O: BroadPhaseObject>(
    trees: (&Tree<O>, &Tree<O>),
    root1: NodeId,
    root2: NodeId,
    callback: &mut dyn CollisionCallBackBase<O>,
) -> bool {
    let (n1, n2) = (trees.0.node(root1), trees.1.node(root2));
    match (n1.children, n2.children) {
        (None, None) => match (&n1.data, &n2.data) {
            (Some(o1), Some(o2)) => leaf_collide(o1, &Query::new(o2), callback),
            _ => false,
        },
        _ if !node_collide(&n1.bv, n1.data.as_ref(), &n2.bv, n2.data.as_ref()) => false,
        (Some([c0, c1]), children2) if children2.is_none() || n1.bv.size() > n2.bv.size() => {
            collision_recurse(trees, c0, root2, callback)
                || collision_recurse(trees, c1, root2, callback)
        }
        (_, Some([c0, c1])) => {
            collision_recurse(trees, root1, c0, callback)
                || collision_recurse(trees, root1, c1, callback)
        }
        (Some(_), None) => false,
    }
}

/// Collision of `query` against the subtree `root`; descends first into the child whose
/// centre is closer to the query's.
fn collision_recurse_query<O: BroadPhaseObject>(
    tree: &Tree<O>,
    root: NodeId,
    query: &Query<'_, O>,
    callback: &mut dyn CollisionCallBackBase<O>,
) -> bool {
    let node = tree.node(root);
    let Some(children) = node.children else {
        return node
            .data
            .as_ref()
            .is_some_and(|leaf| leaf_collide(leaf, query, callback));
    };
    let overlap = if query.unbounded {
        query.obj.overlap_unbounded(&node.bv)
    } else {
        node.bv.overlap(&query.bv)
    };
    if !overlap {
        return false;
    }
    let select_res = select(
        &query.bv,
        &tree.node(children[0]).bv,
        &tree.node(children[1]).bv,
    );
    collision_recurse_query(tree, children[select_res], query, callback)
        || collision_recurse_query(tree, children[1 - select_res], query, callback)
}

/// Collision among the objects of the subtree `root`: within each child, then between them.
fn self_collision_recurse<O: BroadPhaseObject>(
    tree: &Tree<O>,
    root: NodeId,
    callback: &mut dyn CollisionCallBackBase<O>,
) -> bool {
    let Some([c0, c1]) = tree.node(root).children else {
        return false;
    };
    self_collision_recurse(tree, c0, callback)
        || self_collision_recurse(tree, c1, callback)
        || collision_recurse((tree, tree), c0, c1, callback)
}

/// Visits the children `(d1, c1)` and `(d2, c2)` closer first, skipping those not closer
/// than `min_dist`, which `visit` may lower.
fn visit_closer_first(
    (d1, c1): (f64, NodeId),
    (d2, c2): (f64, NodeId),
    min_dist: &mut f64,
    mut visit: impl FnMut(NodeId, &mut f64) -> bool,
) -> bool {
    let (first, second) = if d2 < d1 {
        ((d2, c2), (d1, c1))
    } else {
        ((d1, c1), (d2, c2))
    };
    (first.0 < *min_dist && visit(first.1, min_dist))
        || (second.0 < *min_dist && visit(second.1, min_dist))
}

/// Distance between the subtrees `root1` of `trees.0` and `root2` of `trees.1`.
fn distance_recurse<O: BroadPhaseObject>(
    trees: (&Tree<O>, &Tree<O>),
    root1: NodeId,
    root2: NodeId,
    callback: &mut dyn DistanceCallBackBase<O>,
    min_dist: &mut f64,
) -> bool {
    let (n1, n2) = (trees.0.node(root1), trees.1.node(root2));
    match (n1.children, n2.children) {
        (None, None) => match (&n1.data, &n2.data) {
            (Some(o1), Some(o2)) => callback.distance(o1, o2, min_dist),
            _ => false,
        },
        (Some([c0, c1]), children2) if children2.is_none() || n1.bv.size() > n2.bv.size() => {
            let d1 = n2.bv.distance(&trees.0.node(c0).bv);
            let d2 = n2.bv.distance(&trees.0.node(c1).bv);
            visit_closer_first((d1, c0), (d2, c1), min_dist, |c, min_dist| {
                distance_recurse(trees, c, root2, callback, min_dist)
            })
        }
        (_, Some([c0, c1])) => {
            let d1 = n1.bv.distance(&trees.1.node(c0).bv);
            let d2 = n1.bv.distance(&trees.1.node(c1).bv);
            visit_closer_first((d1, c0), (d2, c1), min_dist, |c, min_dist| {
                distance_recurse(trees, root1, c, callback, min_dist)
            })
        }
        (Some(_), None) => false,
    }
}

/// Distance of `query` to the subtree `root`.
fn distance_recurse_query<O: BroadPhaseObject>(
    tree: &Tree<O>,
    root: NodeId,
    query: &Query<'_, O>,
    callback: &mut dyn DistanceCallBackBase<O>,
    min_dist: &mut f64,
) -> bool {
    let node = tree.node(root);
    let Some([c0, c1]) = node.children else {
        return node
            .data
            .as_ref()
            .is_some_and(|leaf| callback.distance(leaf, query.obj, min_dist));
    };
    let d1 = query.bv.distance(&tree.node(c0).bv);
    let d2 = query.bv.distance(&tree.node(c1).bv);
    visit_closer_first((d1, c0), (d2, c1), min_dist, |c, min_dist| {
        distance_recurse_query(tree, c, query, callback, min_dist)
    })
}

/// Distance among the objects of the subtree `root`: within each child, then between them.
fn self_distance_recurse<O: BroadPhaseObject>(
    tree: &Tree<O>,
    root: NodeId,
    callback: &mut dyn DistanceCallBackBase<O>,
    min_dist: &mut f64,
) -> bool {
    let Some([c0, c1]) = tree.node(root).children else {
        return false;
    };
    self_distance_recurse(tree, c0, callback, min_dist)
        || self_distance_recurse(tree, c1, callback, min_dist)
        || distance_recurse((tree, tree), c0, c1, callback, min_dist)
}

#[cfg(test)]
mod tests;
