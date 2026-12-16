//! Collision and distance queries: requests, results, geometries, objects and the
//! queries dispatched on the geometry types.

pub mod collide;
pub mod collision_data;
pub mod collision_object;
pub mod contact_patch;
pub mod contact_patch_solver;
pub mod distance;

pub use collide::{ComputeCollision, collide, collide_objects};
pub use collision_data::*;
pub use collision_object::{
    AnyGeometryRef, CollisionGeometry, CollisionGeometryRef, CollisionObject, GeometryId, NodeType,
    ObjectType, compute_world_aabb,
};
pub use contact_patch::{
    ComputeContactPatch, ContactPatch, ContactPatchRequest, ContactPatchResult, PatchDirection,
    SupportSet, compute_contact_patch, compute_contact_patch_objects,
};
pub use contact_patch_solver::ContactPatchSolver;
pub use distance::{ComputeDistance, distance, distance_objects};
