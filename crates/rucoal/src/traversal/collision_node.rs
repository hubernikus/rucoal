//! Running a traversal node: collision from the roots or from a front list, distance with
//! or without a priority queue.

use super::bvh_front::BvhFrontList;
use super::traversal_node_base::{CollisionTraversalNode, DistanceTraversalNode};
use super::traversal_recurse::{
    collision_non_recurse, collision_recurse, distance_queue_recurse, distance_recurse,
    propagate_bvh_front_list_collision_recurse,
};
use crate::Error;

/// Collision traversal of `node`: restarted from `front_list` if it holds pairs, else from
/// the roots, recursively or with an explicit stack.
///
/// # Errors
/// The errors of the leaf tests.
pub fn collide<N: CollisionTraversalNode + ?Sized>(
    node: &mut N,
    front_list: Option<&mut BvhFrontList>,
    recursive: bool,
) -> Result<(), Error> {
    match front_list {
        Some(front_list) if !front_list.is_empty() => {
            propagate_bvh_front_list_collision_recurse(node, front_list)
        }
        front_list => {
            // The polytope overlap test leaves a signed gap in the bound, so the result's
            // lower bound is not checked against it.
            let mut sqr_dist_lower_bound = 0.0;
            if recursive {
                collision_recurse(node, 0, 0, front_list, &mut sqr_dist_lower_bound)
            } else {
                collision_non_recurse(node, front_list, &mut sqr_dist_lower_bound)
            }
        }
    }
}

/// Distance traversal of `node` between its pre- and post-processing; with a priority
/// queue of `qsize` pairs if `qsize > 2`.
///
/// # Errors
/// The errors of the leaf tests and the pre-processing.
pub fn distance<N: DistanceTraversalNode + ?Sized>(
    node: &mut N,
    front_list: Option<&mut BvhFrontList>,
    qsize: usize,
) -> Result<(), Error> {
    node.preprocess()?;
    if qsize <= 2 {
        distance_recurse(node, 0, 0, front_list)?;
    } else {
        distance_queue_recurse(node, 0, 0, front_list, qsize)?;
    }
    node.postprocess();
    Ok(())
}
