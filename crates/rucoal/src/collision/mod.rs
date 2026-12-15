//! Collision and distance queries: requests, results and dispatch.
//!
//! Port of coal `include/coal/collision_data.h`, `include/coal/collision_object.h`
//! and, in later milestones, `collision.h` and `distance.h`.

pub mod collision_data;
pub mod collision_object;

pub use collision_data::*;
pub use collision_object::{NodeType, ObjectType};
