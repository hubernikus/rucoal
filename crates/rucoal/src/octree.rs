//! Occupancy octrees as collision geometries: each occupied leaf is a box.

use std::sync::Arc;

use crate::bv::aabb::Aabb;
use crate::collision::{CollisionGeometry, NodeType, ObjectType};
use crate::math::{Transform3s, Vec3s};
use crate::octomap::{self, NodeId, TREE_DEPTH};
use crate::shape::Box;

/// Box of an octree node: centre `x, y, z`, edge length, occupancy probability and the
/// occupancy threshold of the tree.
pub type OctreeBox = [f64; 6];

/// Collision geometry over a shared occupancy tree, with its own occupancy thresholds.
#[derive(Clone, Debug)]
pub struct OcTree {
    /// Local bounding box and occupancy of the geometry as a whole.
    pub base: CollisionGeometry,
    tree: Arc<octomap::OcTree>,
    default_occupancy: f64,
    occupancy_threshold: f64,
    free_threshold: f64,
}

impl OcTree {
    /// Empty octree with leaf size `resolution`.
    #[must_use]
    pub fn new(resolution: f64) -> Self {
        Self::from_tree(Arc::new(octomap::OcTree::new(resolution)))
    }

    /// Geometry over `tree`; occupied from the tree's occupancy threshold, free up to 0.
    #[must_use]
    pub fn from_tree(tree: Arc<octomap::OcTree>) -> Self {
        let thres = tree.occupancy_thres();
        Self {
            base: CollisionGeometry::default(),
            tree,
            default_occupancy: thres,
            occupancy_threshold: thres,
            free_threshold: 0.0,
        }
    }

    /// The occupancy tree.
    #[must_use]
    pub const fn tree(&self) -> &Arc<octomap::OcTree> {
        &self.tree
    }

    /// Leaves of the tree in depth-first order.
    fn leaves(&self) -> Vec<octomap::NodeRef> {
        let mut nodes = self.tree.nodes(TREE_DEPTH);
        nodes.retain(|n| !self.tree.has_children(n.id));
        nodes
    }

    /// Sets the local box from the leaf centres grown by half a leaf; leaves an empty tree
    /// unchanged.
    pub fn compute_local_aabb(&mut self) {
        let nodes = self.leaves();
        let Some(first) = nodes.first() else {
            return;
        };
        let first = self.tree.coordinate(first.key, first.depth);
        let (mut min, mut max) = (first, first);
        for n in &nodes[1..] {
            let c = self.tree.coordinate(n.key, n.depth);
            for i in 0..3 {
                min[i] = min[i].min(c[i]);
                max[i] = max[i].max(c[i]);
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the extent is grown in single precision"
        )]
        let half = (self.tree.resolution() / 2.0) as f32;
        let corner = |p: [f32; 3], d: f32| Vec3s::from(p.map(|v| f64::from(v + d)));
        let aabb = Aabb::from_points(&corner(min, -half), &corner(max, half));
        self.base.aabb_local = aabb;
        self.base.aabb_center = aabb.center();
        self.base.aabb_radius = (aabb.min - self.base.aabb_center).norm();
    }

    /// Box of the root node, centred on the origin.
    #[must_use]
    pub fn root_bv(&self) -> Aabb {
        let delta = f64::from(1_u32 << TREE_DEPTH) * self.tree.resolution() / 2.0;
        Aabb::from_points(&Vec3s::repeat(-delta), &Vec3s::repeat(delta))
    }

    /// Depth of the tree.
    #[must_use]
    pub const fn tree_depth(&self) -> u32 {
        TREE_DEPTH as u32
    }

    /// Number of nodes.
    #[must_use]
    pub fn size(&self) -> usize {
        self.tree.size()
    }

    /// Leaf size.
    #[must_use]
    pub fn resolution(&self) -> f64 {
        self.tree.resolution()
    }

    /// Whether `node` is occupied: its occupancy reaches the occupancy threshold.
    #[must_use]
    pub fn is_node_occupied(&self, node: NodeId) -> bool {
        self.tree.occupancy(node) >= self.occupancy_threshold
    }

    /// Whether `node` is free: its occupancy is at most the free threshold.
    #[must_use]
    pub fn is_node_free(&self, node: NodeId) -> bool {
        self.tree.occupancy(node) <= self.free_threshold
    }

    /// Whether `node` is neither occupied nor free.
    #[must_use]
    pub fn is_node_uncertain(&self, node: NodeId) -> bool {
        !self.is_node_occupied(node) && !self.is_node_free(node)
    }

    /// Boxes of the occupied leaves in depth-first order.
    #[must_use]
    pub fn to_boxes(&self) -> Vec<OctreeBox> {
        let t = &self.tree;
        let thres = t.occupancy_thres();
        self.leaves()
            .into_iter()
            .filter(|n| self.is_node_occupied(n.id))
            .map(|n| {
                let [x, y, z] = n.key.map(|k| t.key_to_coord(k, n.depth));
                [x, y, z, t.node_size(n.depth), t.occupancy(n.id), thres]
            })
            .collect()
    }

    /// Centres of the occupied leaves as single precision points widened to `f64`, as
    /// native-endian bytes, 24 per leaf.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.leaves()
            .into_iter()
            .filter(|n| self.is_node_occupied(n.id))
            .flat_map(|n| self.tree.coordinate(n.key, n.depth))
            .flat_map(|v| f64::from(v).to_ne_bytes())
            .collect()
    }

    /// Occupancy from which a node counts as occupied.
    #[must_use]
    pub const fn occupancy_thres(&self) -> f64 {
        self.occupancy_threshold
    }

    /// Occupancy up to which a node counts as free.
    #[must_use]
    pub const fn free_thres(&self) -> f64 {
        self.free_threshold
    }

    /// Occupancy assumed for unknown cells.
    #[must_use]
    pub const fn default_occupancy(&self) -> f64 {
        self.default_occupancy
    }

    /// Sets the occupancy assumed for unknown cells.
    pub const fn set_cell_default_occupancy(&mut self, d: f64) {
        self.default_occupancy = d;
    }

    /// Sets the occupancy from which a node counts as occupied.
    pub const fn set_occupancy_thres(&mut self, d: f64) {
        self.occupancy_threshold = d;
    }

    /// Sets the occupancy up to which a node counts as free.
    pub const fn set_free_thres(&mut self, d: f64) {
        self.free_threshold = d;
    }

    /// Object type tag.
    #[must_use]
    pub const fn object_type(&self) -> ObjectType {
        ObjectType::Octree
    }

    /// Node type tag.
    #[must_use]
    pub const fn node_type(&self) -> NodeType {
        NodeType::GeomOctree
    }
}

/// Equal when sharing the tree or having equal occupied boxes, with equal thresholds.
impl PartialEq for OcTree {
    fn eq(&self, other: &Self) -> bool {
        (Arc::ptr_eq(&self.tree, &other.tree) || self.to_boxes() == other.to_boxes())
            && self.default_occupancy == other.default_occupancy
            && self.occupancy_threshold == other.occupancy_threshold
            && self.free_threshold == other.free_threshold
    }
}

/// Octree with leaf size `resolution` whose leaves holding a point are occupied.
#[must_use]
pub fn make_octree(points: &[Vec3s], resolution: f64) -> OcTree {
    let mut tree = octomap::OcTree::new(resolution);
    for p in points {
        tree.update_node(p.x, p.y, p.z, true, true);
    }
    tree.update_inner_occupancy();
    OcTree::from_tree(Arc::new(tree))
}

/// Box of child `i` of a node with box `root_bv`: bits 1, 2 and 4 of `i` pick the upper
/// half along x, y and z.
#[must_use]
pub fn compute_child_bv(root_bv: &Aabb, i: usize) -> Aabb {
    let mut child = *root_bv;
    for axis in 0..3 {
        let mid = f64::midpoint(root_bv.min[axis], root_bv.max[axis]);
        if i & (1 << axis) == 0 {
            child.max[axis] = mid;
        } else {
            child.min[axis] = mid;
        }
    }
    child
}

/// Box filling `bv` placed by `tf_bv`, and its pose.
#[must_use]
pub fn construct_box(bv: &Aabb, tf_bv: &Transform3s) -> (Box, Transform3s) {
    (
        Box::from_side(&(bv.max - bv.min)),
        *tf_bv * Transform3s::from_translation(bv.center()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points() -> Vec<Vec3s> {
        (0..40_i32)
            .map(|i| {
                let t = f64::from(i);
                Vec3s::new((t * 0.37).sin(), (t * 0.61).cos(), (t * 0.13).sin() * 0.5)
            })
            .collect()
    }

    #[test]
    fn make_octree_boxes_and_local_aabb() {
        let mut t = make_octree(&points(), 0.1);
        assert_eq!(t.tree_depth(), 16);
        assert!(t.size() > 40);
        assert_eq!(t.occupancy_thres(), 0.5);
        assert_eq!(t.free_thres(), 0.0);
        let boxes = t.to_boxes();
        assert!(boxes.iter().all(|b| (b[3] - 0.1).abs() < 1e-12));
        assert!(
            boxes
                .iter()
                .all(|b| b[4] >= 0.5 && (b[5] - 0.5).abs() < 1e-12)
        );
        assert_eq!(t.to_bytes().len(), boxes.len() * 24);
        t.compute_local_aabb();
        let aabb = t.base.aabb_local;
        for p in points() {
            assert!(aabb.contain(&p));
        }
        assert!(aabb.contain(&Vec3s::zeros()));
        assert!((t.root_bv().max.x - 3276.8).abs() < 1e-9);
    }

    #[test]
    fn empty_octree_keeps_its_local_box() {
        let mut t = OcTree::new(0.1);
        t.compute_local_aabb();
        assert_eq!(t.base.aabb_radius, -1.0);
        assert_eq!(t.to_boxes(), Vec::<OctreeBox>::new());
    }

    #[test]
    fn equality_and_thresholds() {
        let a = make_octree(&points(), 0.1);
        let mut b = make_octree(&points(), 0.1);
        assert_eq!(a, b);
        assert_eq!(a, a.clone());
        b.set_occupancy_thres(0.9);
        assert_ne!(a, b);
        assert!(b.to_boxes().len() < a.to_boxes().len());
        b.set_free_thres(0.95);
        b.set_cell_default_occupancy(0.2);
        let root = b.tree().root().unwrap();
        assert!(b.is_node_free(root) && !b.is_node_uncertain(root));
        assert_eq!(b.default_occupancy(), 0.2);
        assert_eq!(b.object_type(), ObjectType::Octree);
        assert_eq!(b.node_type(), NodeType::GeomOctree);
    }

    #[test]
    fn child_boxes_split_the_parent() {
        let root = Aabb::from_points(&Vec3s::repeat(-1.0), &Vec3s::repeat(1.0));
        let c = compute_child_bv(&root, 5);
        assert_eq!(c.min, Vec3s::new(0.0, -1.0, 0.0));
        assert_eq!(c.max, Vec3s::new(1.0, 0.0, 1.0));
        let tf = Transform3s::from_translation(Vec3s::new(1.0, 2.0, 3.0));
        let (b, btf) = construct_box(&c, &tf);
        assert_eq!(b.half_side, Vec3s::repeat(0.5));
        assert_eq!(*btf.translation(), Vec3s::new(1.5, 1.5, 3.5));
    }
}
