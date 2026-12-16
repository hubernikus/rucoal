//! Simultaneous descent of two trees for collision and distance queries.

use super::bvh_front::{BvhFrontList, update_front_list};
use super::traversal_node_base::{CollisionTraversalNode, DistanceTraversalNode};
use crate::Error;

/// Collision traversal of the subtrees `b1` and `b2`, depth first.
///
/// Writes the smaller of the children's squared distance lower bounds into
/// `sqr_dist_lower_bound`. Stops early once the request is satisfied, unless a front list
/// is kept.
///
/// # Errors
/// The errors of the leaf tests.
pub fn collision_recurse<N: CollisionTraversalNode + ?Sized>(
    node: &mut N,
    b1: usize,
    b2: usize,
    mut front_list: Option<&mut BvhFrontList>,
    sqr_dist_lower_bound: &mut f64,
) -> Result<(), Error> {
    let mut sqr_dist_lower_bound1 = 0.0;
    let mut sqr_dist_lower_bound2 = 0.0;
    let l1 = node.is_first_node_leaf(b1);
    let l2 = node.is_second_node_leaf(b2);
    if l1 && l2 {
        update_front_list(front_list, b1, b2);
        return node.leaf_collides(b1, b2, sqr_dist_lower_bound);
    }
    if node.bv_disjoints(b1, b2, sqr_dist_lower_bound) {
        update_front_list(front_list, b1, b2);
        return Ok(());
    }
    let ((a1, a2), (c1, c2)) = if node.first_over_second(b1, b2) {
        (
            (node.first_left_child(b1), b2),
            (node.first_right_child(b1), b2),
        )
    } else {
        (
            (b1, node.second_left_child(b2)),
            (b1, node.second_right_child(b2)),
        )
    };
    collision_recurse(
        node,
        a1,
        a2,
        front_list.as_deref_mut(),
        &mut sqr_dist_lower_bound1,
    )?;
    if node.can_stop() && front_list.is_none() {
        return Ok(());
    }
    collision_recurse(node, c1, c2, front_list, &mut sqr_dist_lower_bound2)?;
    *sqr_dist_lower_bound = sqr_dist_lower_bound1.min(sqr_dist_lower_bound2);
    Ok(())
}

/// Collision traversal from the roots with an explicit stack instead of recursion.
///
/// Writes the smallest squared distance lower bound met into `sqr_dist_lower_bound`.
///
/// # Errors
/// The errors of the leaf tests.
pub fn collision_non_recurse<N: CollisionTraversalNode + ?Sized>(
    node: &mut N,
    mut front_list: Option<&mut BvhFrontList>,
    sqr_dist_lower_bound: &mut f64,
) -> Result<(), Error> {
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(1000);
    *sqr_dist_lower_bound = f64::INFINITY;
    let mut sdlb = f64::INFINITY;
    pairs.push((0, 0));
    while let Some((a, b)) = pairs.pop() {
        let la = node.is_first_node_leaf(a);
        let lb = node.is_second_node_leaf(b);
        if la && lb {
            update_front_list(front_list.as_deref_mut(), a, b);
            node.leaf_collides(a, b, &mut sdlb)?;
            if sdlb < *sqr_dist_lower_bound {
                *sqr_dist_lower_bound = sdlb;
            }
            if node.can_stop() && front_list.is_none() {
                return Ok(());
            }
            continue;
        }
        if node.bv_disjoints(a, b, &mut sdlb) {
            if sdlb < *sqr_dist_lower_bound {
                *sqr_dist_lower_bound = sdlb;
            }
            update_front_list(front_list.as_deref_mut(), a, b);
            continue;
        }
        if node.first_over_second(a, b) {
            let c1 = node.first_left_child(a);
            let c2 = node.first_right_child(a);
            pairs.push((c2, b));
            pairs.push((c1, b));
        } else {
            let c1 = node.second_left_child(b);
            let c2 = node.second_right_child(b);
            pairs.push((a, c2));
            pairs.push((a, c1));
        }
    }
    Ok(())
}

/// Distance traversal of the subtrees `b1` and `b2`, depth first, the child pair with the
/// smaller lower bound first; pairs that cannot improve the result are skipped.
///
/// # Errors
/// The errors of the leaf tests.
pub fn distance_recurse<N: DistanceTraversalNode + ?Sized>(
    node: &mut N,
    b1: usize,
    b2: usize,
    mut front_list: Option<&mut BvhFrontList>,
) -> Result<(), Error> {
    let l1 = node.is_first_node_leaf(b1);
    let l2 = node.is_second_node_leaf(b2);
    if l1 && l2 {
        update_front_list(front_list, b1, b2);
        return node.leaf_compute_distance(b1, b2);
    }
    let ((a1, a2), (c1, c2)) = if node.first_over_second(b1, b2) {
        (
            (node.first_left_child(b1), b2),
            (node.first_right_child(b1), b2),
        )
    } else {
        (
            (b1, node.second_left_child(b2)),
            (b1, node.second_right_child(b2)),
        )
    };
    let d1 = node.bv_distance_lower_bound(a1, a2);
    let d2 = node.bv_distance_lower_bound(c1, c2);
    let order = if d2 < d1 {
        [(c1, c2, d2), (a1, a2, d1)]
    } else {
        [(a1, a2, d1), (c1, c2, d2)]
    };
    for (x1, x2, d) in order {
        if node.can_stop(d) {
            update_front_list(front_list.as_deref_mut(), x1, x2);
        } else {
            distance_recurse(node, x1, x2, front_list.as_deref_mut())?;
        }
    }
    Ok(())
}

/// Pair of nodes with a lower bound of their distance.
#[derive(Clone, Copy, Debug)]
struct Bvt {
    d: f64,
    b1: usize,
    b2: usize,
}

/// Min-heap of pairs on `d` with the hole-based sift of the common binary heap
/// algorithms, which fixes the order in which pairs with equal bounds come out.
#[derive(Default)]
struct BvtQueue {
    heap: Vec<Bvt>,
}

impl BvtQueue {
    /// Whether `a` sinks below `b`.
    fn below(a: &Bvt, b: &Bvt) -> bool {
        a.d > b.d
    }

    fn sift_up(&mut self, mut hole: usize, top: usize, value: Bvt) {
        while hole > top {
            let parent = (hole - 1) / 2;
            if !Self::below(&self.heap[parent], &value) {
                break;
            }
            self.heap[hole] = self.heap[parent];
            hole = parent;
        }
        self.heap[hole] = value;
    }

    fn push(&mut self, x: Bvt) {
        self.heap.push(x);
        let last = self.heap.len() - 1;
        self.sift_up(last, 0, x);
    }

    fn pop(&mut self) -> Option<Bvt> {
        let top = *self.heap.first()?;
        let last = self.heap.pop()?;
        let len = self.heap.len();
        if len > 0 {
            let mut hole = 0;
            let mut child = 0;
            while child < (len - 1) / 2 {
                child = 2 * (child + 1);
                if Self::below(&self.heap[child], &self.heap[child - 1]) {
                    child -= 1;
                }
                self.heap[hole] = self.heap[child];
                hole = child;
            }
            if len.is_multiple_of(2) && child == (len - 2) / 2 {
                child = 2 * (child + 1);
                self.heap[hole] = self.heap[child - 1];
                hole = child - 1;
            }
            self.sift_up(hole, 0, last);
        }
        Some(top)
    }
}

/// Distance traversal of the subtrees `b1` and `b2` in order of increasing lower bound,
/// keeping up to `qsize - 1` pending pairs and recursing when the queue is full.
///
/// # Errors
/// The errors of the leaf tests.
pub fn distance_queue_recurse<N: DistanceTraversalNode + ?Sized>(
    node: &mut N,
    b1: usize,
    b2: usize,
    mut front_list: Option<&mut BvhFrontList>,
    qsize: usize,
) -> Result<(), Error> {
    let mut bvtq = BvtQueue::default();
    let full = |q: &BvtQueue| q.heap.len() + 1 >= qsize;
    let mut min_test = Bvt { d: 0.0, b1, b2 };
    loop {
        let l1 = node.is_first_node_leaf(min_test.b1);
        let l2 = node.is_second_node_leaf(min_test.b2);
        if l1 && l2 {
            update_front_list(front_list.as_deref_mut(), min_test.b1, min_test.b2);
            node.leaf_compute_distance(min_test.b1, min_test.b2)?;
        } else if full(&bvtq) {
            distance_queue_recurse(
                node,
                min_test.b1,
                min_test.b2,
                front_list.as_deref_mut(),
                qsize,
            )?;
        } else {
            let ((a1, a2), (c1, c2)) = if node.first_over_second(min_test.b1, min_test.b2) {
                (
                    (node.first_left_child(min_test.b1), min_test.b2),
                    (node.first_right_child(min_test.b1), min_test.b2),
                )
            } else {
                (
                    (min_test.b1, node.second_left_child(min_test.b2)),
                    (min_test.b1, node.second_right_child(min_test.b2)),
                )
            };
            let d1 = node.bv_distance_lower_bound(a1, a2);
            let d2 = node.bv_distance_lower_bound(c1, c2);
            bvtq.push(Bvt {
                d: d1,
                b1: a1,
                b2: a2,
            });
            bvtq.push(Bvt {
                d: d2,
                b1: c1,
                b2: c2,
            });
        }
        let Some(top) = bvtq.pop() else {
            break;
        };
        min_test = top;
        if node.can_stop(min_test.d) {
            update_front_list(front_list.as_deref_mut(), min_test.b1, min_test.b2);
            break;
        }
    }
    Ok(())
}

/// Collision traversal restarted from the pairs of `front_list` instead of the roots.
///
/// Pairs the traversal descends below are dropped from the list; the new stopping pairs
/// are appended, those of leaf pairs after all others.
///
/// # Errors
/// The errors of the leaf tests.
pub fn propagate_bvh_front_list_collision_recurse<N: CollisionTraversalNode + ?Sized>(
    node: &mut N,
    front_list: &mut BvhFrontList,
) -> Result<(), Error> {
    let mut sqr_dist_lower_bound = -1.0;
    let mut sqr_dist_lower_bound1 = 0.0;
    let mut sqr_dist_lower_bound2 = 0.0;
    let mut append = BvhFrontList::new();
    // Pairs appended while iterating are visited too.
    let mut i = 0;
    while i < front_list.len() {
        let b1 = front_list[i].left;
        let b2 = front_list[i].right;
        let l1 = node.is_first_node_leaf(b1);
        let l2 = node.is_second_node_leaf(b2);
        if l1 & l2 {
            front_list[i].valid = false;
            collision_recurse(node, b1, b2, Some(&mut append), &mut sqr_dist_lower_bound)?;
        } else if !node.bv_disjoints(b1, b2, &mut sqr_dist_lower_bound) {
            front_list[i].valid = false;
            let ((a1, a2), (c1, c2)) = if node.first_over_second(b1, b2) {
                (
                    (node.first_left_child(b1), b2),
                    (node.first_right_child(b1), b2),
                )
            } else {
                (
                    (b1, node.second_left_child(b2)),
                    (b1, node.second_right_child(b2)),
                )
            };
            collision_recurse(node, a1, a2, Some(front_list), &mut sqr_dist_lower_bound1)?;
            collision_recurse(node, c1, c2, Some(front_list), &mut sqr_dist_lower_bound2)?;
            sqr_dist_lower_bound = sqr_dist_lower_bound1.min(sqr_dist_lower_bound2);
        }
        node.result_mut()
            .update_distance_lower_bound(sqr_dist_lower_bound.sqrt());
        i += 1;
    }
    front_list.retain(|f| f.valid);
    front_list.extend(append);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Bvt, BvtQueue};

    #[test]
    fn queue_breaks_ties_like_a_hole_sift_binary_heap() {
        let ds = [3.0, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 1.0, 1.0, 2.0, 0.0, 3.0];
        let mut q = BvtQueue::default();
        let mut order = Vec::new();
        for (i, d) in ds.into_iter().enumerate() {
            q.push(Bvt { d, b1: i, b2: 0 });
            if i % 4 == 3 {
                order.extend(q.pop().map(|t| t.b1));
            }
        }
        while let Some(t) = q.pop() {
            order.push(t.b1);
        }
        assert_eq!(order, [1, 5, 10, 8, 7, 3, 6, 2, 9, 11, 4, 0]);
    }
}
