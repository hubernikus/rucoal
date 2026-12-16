use std::collections::BTreeSet;

use super::*;
use crate::broadphase::test_support::Rng;
use crate::bv::aabb::Aabb;

type Tree = HierarchyTree<Aabb, usize>;

fn around(center: Vec3s, radius: f64) -> Aabb {
    Aabb::from_core(&Aabb::from_point(center), &Vec3s::repeat(radius))
}

/// Checks the structure and returns the data of all leaves.
fn check(tree: &Tree, tight: bool) -> BTreeSet<usize> {
    let mut data = BTreeSet::new();
    if let Some(root) = tree.get_root() {
        assert_eq!(tree.node(root).parent, None);
        check_node(tree, root, tight, &mut data);
    }
    assert_eq!(data.len(), tree.size());
    assert_eq!(tree.empty(), tree.size() == 0);
    data
}

fn check_node(tree: &Tree, id: NodeId, tight: bool, data: &mut BTreeSet<usize>) {
    let node = tree.node(id);
    match node.children {
        Some([c0, c1]) => {
            assert!(node.data.is_none());
            for c in [c0, c1] {
                assert_eq!(tree.node(c).parent, Some(id));
                assert!(node.bv.contain_aabb(&tree.node(c).bv));
                check_node(tree, c, tight, data);
            }
            if tight {
                assert_eq!(node.bv, tree.node(c0).bv.merge(&tree.node(c1).bv));
            }
        }
        None => assert!(data.insert(node.data.expect("leaf has data"))),
    }
}

/// Leaves overlapping `query`, found by descending only into overlapping nodes.
fn query(tree: &Tree, query: &Aabb) -> BTreeSet<usize> {
    let mut found = BTreeSet::new();
    let mut stack: Vec<NodeId> = tree.get_root().into_iter().collect();
    while let Some(id) = stack.pop() {
        let node = tree.node(id);
        if !node.bv.overlap(query) {
            continue;
        }
        match node.children {
            Some(children) => stack.extend(children),
            None => {
                found.insert(node.data.expect("leaf has data"));
            }
        }
    }
    found
}

fn brute_force(boxes: &[Option<Aabb>], query: &Aabb) -> BTreeSet<usize> {
    boxes
        .iter()
        .enumerate()
        .filter(|(_, b)| b.as_ref().is_some_and(|b| b.overlap(query)))
        .map(|(i, _)| i)
        .collect()
}

fn check_queries(tree: &Tree, boxes: &[Option<Aabb>], rng: &mut Rng) {
    for _ in 0..50 {
        let q = rng.aabb(1.0, 0.4);
        assert_eq!(query(tree, &q), brute_force(boxes, &q));
    }
}

fn random_boxes(rng: &mut Rng, n: usize) -> Vec<Aabb> {
    (0..n).map(|_| rng.aabb(1.0, 0.1)).collect()
}

#[test]
fn insert_remove_update_match_brute_force() {
    let mut rng = Rng::new(1);
    let mut tree = Tree::default();
    let mut boxes: Vec<Option<Aabb>> = random_boxes(&mut rng, 200).into_iter().map(Some).collect();
    let mut ids = Vec::new();
    for (i, b) in boxes.iter().enumerate() {
        ids.push(tree.insert(b.expect("box"), i));
    }
    assert_eq!(check(&tree, false).len(), 200);
    check_queries(&tree, &boxes, &mut rng);

    for i in (0..200).step_by(3) {
        assert_eq!(tree.remove(ids[i]), Some(i));
        boxes[i] = None;
    }
    check(&tree, false);
    check_queries(&tree, &boxes, &mut rng);

    for i in (1..200).step_by(3) {
        let moved = rng.aabb(1.0, 0.1);
        tree.update_bv(ids[i], moved);
        assert_eq!(tree.node(ids[i]).bv, moved);
        boxes[i] = Some(moved);
    }
    check(&tree, false);
    check_queries(&tree, &boxes, &mut rng);

    // A volume inside the leaf's volume keeps the tree.
    let id = ids[2];
    let inner = around(tree.node(id).bv.center(), 1e-3);
    assert!(!tree.update_bv(id, inner));
    tree.update(id, -1);
    tree.update(ids[5], 2);
    check(&tree, false);
    check_queries(&tree, &boxes, &mut rng);

    // Removing everything empties the tree; freed nodes are reused.
    for (i, b) in boxes.iter().enumerate() {
        if b.is_some() {
            tree.remove(ids[i]);
        }
    }
    assert!(tree.empty());
    assert_eq!(tree.get_max_height(), 0);
    tree.insert(around(Vec3s::zeros(), 1.0), 7);
    assert_eq!(check(&tree, true), BTreeSet::from([7]));
}

#[test]
fn balancing_keeps_leaves_and_tightens() {
    for topdown_level in [0, 1] {
        let mut rng = Rng::new(2);
        let boxes = random_boxes(&mut rng, 120);
        let wrapped: Vec<Option<Aabb>> = boxes.iter().copied().map(Some).collect();
        let mut tree = Tree::new(2, topdown_level);
        for (i, b) in boxes.iter().enumerate() {
            tree.insert(*b, i);
        }
        let inserted_height = tree.get_max_height();

        tree.balance_topdown();
        check(&tree, false);
        check_queries(&tree, &wrapped, &mut rng);
        // Top-down splits halve or split by the mean; either way far below a list.
        assert!(
            tree.get_max_height() < 40,
            "height {}",
            tree.get_max_height()
        );
        assert_eq!(tree.get_max_height(), tree.get_max_depth());

        tree.balance_bottomup();
        check(&tree, true);
        check_queries(&tree, &wrapped, &mut rng);

        tree.balance_incremental(50);
        tree.balance_incremental(-1);
        check(&tree, false);
        check_queries(&tree, &wrapped, &mut rng);
        assert!(inserted_height > 0);
    }
}

#[test]
fn median_split_is_balanced() {
    let mut rng = Rng::new(5);
    let mut tree = Tree::new(2, 0);
    for (i, b) in random_boxes(&mut rng, 256).into_iter().enumerate() {
        tree.insert(b, i);
    }
    tree.balance_topdown();
    // 256 leaves split at the median down to pairs: a perfect tree of height 8.
    assert_eq!(tree.get_max_height(), 8);
}

#[test]
fn init_levels_build_valid_trees() {
    for level in 0..5 {
        for topdown_level in [0, 1] {
            let mut rng = Rng::new(3);
            let boxes = random_boxes(&mut rng, 150);
            let wrapped: Vec<Option<Aabb>> = boxes.iter().copied().map(Some).collect();
            let mut tree = Tree::new(2, topdown_level);
            let ids = tree.init(boxes.iter().copied().zip(0..).collect(), level);
            assert_eq!(ids.len(), 150);
            for (i, id) in ids.iter().enumerate() {
                assert_eq!(tree.node(*id).data, Some(i));
            }
            check(&tree, true);
            check_queries(&tree, &wrapped, &mut rng);

            assert_eq!(tree.init(Vec::new(), level).len(), 0);
            assert!(tree.empty());
        }
    }
}

#[test]
fn morton_init_handles_identical_centres() {
    let boxes = vec![around(Vec3s::new(0.5, 0.5, 0.5), 0.1); 20];
    let wrapped: Vec<Option<Aabb>> = boxes.iter().copied().map(Some).collect();
    for level in 1..4 {
        let mut tree = Tree::default();
        tree.init(boxes.iter().copied().zip(0..).collect(), level);
        assert_eq!(check(&tree, true).len(), 20);
        assert_eq!(query(&tree, &boxes[0]), brute_force(&wrapped, &boxes[0]));
    }
}

#[test]
fn refit_tightens_after_leaf_change() {
    let mut rng = Rng::new(4);
    let mut tree = Tree::default();
    let ids: Vec<NodeId> = random_boxes(&mut rng, 40)
        .into_iter()
        .zip(0..)
        .map(|(b, i)| tree.insert(b, i))
        .collect();
    for id in &ids {
        tree.node_mut(*id).bv = rng.aabb(1.0, 0.1);
    }
    tree.refit();
    check(&tree, true);
    let leaves = tree.extract_leaves(tree.get_root().expect("root"));
    assert_eq!(
        leaves.iter().copied().collect::<BTreeSet<_>>(),
        ids.into_iter().collect()
    );
}

#[test]
fn leaves_mut_and_refit_height() {
    let mut rng = Rng::new(5);
    let mut tree = Tree::default();
    assert_eq!(tree.leaves_mut().count(), 0);
    assert_eq!(tree.refit_height(), 0);
    let ids: Vec<NodeId> = random_boxes(&mut rng, 40)
        .into_iter()
        .zip(0..)
        .map(|(b, i)| tree.insert(b, i))
        .collect();
    tree.remove(ids[7]);
    let mut moved = BTreeSet::new();
    for (&data, bv) in tree.leaves_mut() {
        *bv = rng.aabb(1.0, 0.1);
        assert!(moved.insert(data));
    }
    assert_eq!(moved, (0..40).filter(|&i| i != 7).collect());
    let height = tree.refit_height();
    check(&tree, true);
    assert_eq!(height, tree.get_max_height());
    let mut single = Tree::default();
    single.insert(around(Vec3s::zeros(), 1.0), 0);
    assert_eq!(single.refit_height(), 0);
}

#[test]
fn select_and_bounding_volume_formulas() {
    let a = Aabb::from_points(&Vec3s::new(0.0, 0.0, 0.0), &Vec3s::new(1.0, 2.0, 3.0));
    let b = Aabb::from_points(&Vec3s::new(2.0, 0.0, 0.0), &Vec3s::new(3.0, 1.0, 1.0));
    // The trait's provided formulas, not the inherent box methods.
    assert!((BoundingVolume::volume(&a) - 6.0).abs() < 1e-15);
    assert!((BoundingVolume::size(&a) - 14.0).abs() < 1e-15);
    assert!((BoundingVolume::distance(&a, &b) - 1.0).abs() < 1e-15);
    assert!(BoundingVolume::distance(&a, &a).abs() < 1e-15);
    assert!(!BoundingVolume::overlap(&a, &b));
    let touching = Aabb::from_points(&Vec3s::new(1.0, 0.0, 0.0), &Vec3s::new(2.0, 1.0, 1.0));
    assert!(BoundingVolume::overlap(&a, &touching));
    assert!(BoundingVolume::contain(&a.merge(&b), &a) && !BoundingVolume::contain(&a, &b));
    assert_eq!(select(&b, &a, &touching), 1);
    assert_eq!(select(&a, &a, &touching), 0);
    // Equal distances pick the second.
    assert_eq!(select(&a, &b, &b), 1);
}

#[test]
#[should_panic(expected = "is not a leaf of this tree")]
fn removing_a_leaf_twice_panics() {
    let mut tree = Tree::default();
    let a = tree.insert(around(Vec3s::zeros(), 1.0), 0);
    tree.insert(around(Vec3s::repeat(3.0), 1.0), 1);
    assert_eq!(tree.remove(a), Some(0));
    tree.remove(a);
}

#[test]
#[should_panic(expected = "is not a leaf of this tree")]
fn updating_an_internal_node_panics() {
    let mut tree = Tree::default();
    tree.insert(around(Vec3s::zeros(), 1.0), 0);
    tree.insert(around(Vec3s::repeat(3.0), 1.0), 1);
    let root = tree.get_root().expect("root");
    tree.update(root, -1);
}
