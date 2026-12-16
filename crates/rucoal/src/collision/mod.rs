//! Collision and distance queries: requests, results, geometries, objects and the
//! queries dispatched on the geometry types.

pub mod collide;
pub mod collision_data;
pub mod collision_object;
pub mod distance;

pub use collide::{ComputeCollision, collide, collide_objects};
pub use collision_data::*;
pub use collision_object::{
    AnyGeometryRef, CollisionGeometry, CollisionGeometryRef, CollisionObject, GeometryId, NodeType,
    ObjectType, compute_world_aabb,
};
pub use distance::{ComputeDistance, distance, distance_objects};
