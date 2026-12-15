//! Collision and distance queries: requests, results and dispatch.
//!
//! Dispatch comes in later milestones.

pub mod collision_data;
pub mod collision_object;

pub use collision_data::*;
pub use collision_object::{NodeType, ObjectType};
