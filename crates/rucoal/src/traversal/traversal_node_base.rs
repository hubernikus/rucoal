//! Interface between the traversal recursion and the node pair being traversed.
//!
//! A traversal walks two trees at once; a non-BVH object is a tree of one leaf, node 0.

use crate::Error;
use crate::collision::CollisionResult;

/// Counters of a traversal, updated only while `enable_statistics` is set.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TraversalStatistics {
    /// Whether the counters are updated.
    pub enable_statistics: bool,
    /// Number of bounding volume tests.
    pub num_bv_tests: i32,
    /// Number of leaf tests.
    pub num_leaf_tests: i32,
    /// Query time in seconds; never set by the traversal itself.
    pub query_time_seconds: f64,
}

/// Tree structure seen by the traversal. The defaults describe a single leaf.
pub trait TraversalNode {
    /// Called once before the traversal.
    ///
    /// # Errors
    /// The errors of the narrow phase.
    fn preprocess(&mut self) -> Result<(), Error> {
        Ok(())
    }

    /// Called once after the traversal.
    fn postprocess(&mut self) {}

    /// Whether `b` is a leaf of the first tree.
    fn is_first_node_leaf(&self, _b: usize) -> bool {
        true
    }

    /// Whether `b` is a leaf of the second tree.
    fn is_second_node_leaf(&self, _b: usize) -> bool {
        true
    }

    /// Whether to descend into the first tree before the second.
    fn first_over_second(&self, _b1: usize, _b2: usize) -> bool {
        true
    }

    /// Left child of `b` in the first tree.
    fn first_left_child(&self, b: usize) -> usize {
        b
    }

    /// Right child of `b` in the first tree.
    fn first_right_child(&self, b: usize) -> usize {
        b
    }

    /// Left child of `b` in the second tree.
    fn second_left_child(&self, b: usize) -> usize {
        b
    }

    /// Right child of `b` in the second tree.
    fn second_right_child(&self, b: usize) -> usize {
        b
    }
}

/// Node pair of a collision traversal.
pub trait CollisionTraversalNode: TraversalNode {
    /// Whether the volumes `b1` and `b2` are disjoint; writes a lower bound of the
    /// squared distance between them into `sqr_dist_lower_bound`.
    fn bv_disjoints(&mut self, b1: usize, b2: usize, sqr_dist_lower_bound: &mut f64) -> bool;

    /// Collision test of the leaves `b1` and `b2`; writes 0 into `sqr_dist_lower_bound`
    /// on collision, else the squared distance to collision.
    ///
    /// # Errors
    /// The errors of the narrow phase.
    fn leaf_collides(
        &mut self,
        b1: usize,
        b2: usize,
        sqr_dist_lower_bound: &mut f64,
    ) -> Result<(), Error>;

    /// The result being filled.
    fn result(&self) -> &CollisionResult;

    /// The result being filled.
    fn result_mut(&mut self) -> &mut CollisionResult;

    /// Whether the request is satisfied, so the traversal can stop.
    fn can_stop(&self) -> bool;
}

/// Node pair of a distance traversal.
pub trait DistanceTraversalNode: TraversalNode {
    /// Lower bound of the distance between the volumes `b1` and `b2`.
    fn bv_distance_lower_bound(&mut self, _b1: usize, _b2: usize) -> f64 {
        f64::MAX
    }

    /// Distance between the leaves `b1` and `b2`, written into the result if smaller.
    ///
    /// # Errors
    /// The errors of the narrow phase.
    fn leaf_compute_distance(&mut self, b1: usize, b2: usize) -> Result<(), Error>;

    /// Whether a pair whose distance is at least `c` can be skipped.
    fn can_stop(&self, _c: f64) -> bool {
        false
    }
}
