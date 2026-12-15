//! Interface of broad phase managers and of the objects they manage.

use std::hash::Hash;

use super::broadphase_callbacks::{CollisionCallBackBase, DistanceCallBackBase};
use super::detail::hierarchy_tree::BoundingVolume;
use crate::Error;

/// Handle of an object a broad phase manager tracks.
///
/// The manager stores clones of the handle and compares them to find an object again, so a
/// handle should share its object (an `Rc` or index) and compare by identity. The object's
/// bounding box may change between queries; the manager reads it again on update.
pub trait BroadPhaseObject: Clone + Eq + Hash {
    /// Axis-aligned bounding box type.
    type BV: BoundingVolume;

    /// World-frame axis-aligned bounding box of the object.
    fn aabb(&self) -> Self::BV;

    /// Whether the object is a half-space or a plane: its box is infinite, so overlap
    /// tests use [`overlap_unbounded`](Self::overlap_unbounded) instead.
    fn is_unbounded(&self) -> bool {
        false
    }

    /// Whether the transformed half-space or plane overlaps `bv`.
    /// Called only when [`is_unbounded`](Self::is_unbounded) is true.
    fn overlap_unbounded(&self, bv: &Self::BV) -> bool {
        let _ = bv;
        true
    }
}

/// Broad phase manager: accelerates collision and distance queries among N objects, of
/// one object against them, and against the objects of another manager.
pub trait BroadPhaseCollisionManager<O: BroadPhaseObject> {
    /// Adds objects.
    fn register_objects(&mut self, other_objs: &[O]) {
        for obj in other_objs {
            self.register_object(obj.clone());
        }
    }

    /// Adds one object.
    fn register_object(&mut self, obj: O);

    /// Removes one object; unknown objects are ignored.
    fn unregister_object(&mut self, obj: &O);

    /// Prepares the manager for queries.
    fn setup(&mut self);

    /// Reads every object's bounding box again.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] if a bounding box has no positive volume.
    fn update(&mut self) -> Result<(), Error>;

    /// Reads the bounding box of `updated_obj` again.
    ///
    /// # Errors
    /// As [`update`](Self::update).
    fn update_object(&mut self, updated_obj: &O) -> Result<(), Error> {
        let _ = updated_obj;
        self.update()
    }

    /// Reads the bounding boxes of `updated_objs` again.
    ///
    /// # Errors
    /// As [`update`](Self::update).
    fn update_objects(&mut self, updated_objs: &[O]) -> Result<(), Error> {
        let _ = updated_objs;
        self.update()
    }

    /// Removes all objects.
    fn clear(&mut self);

    /// Objects of the manager.
    fn get_objects(&self) -> Vec<O>;

    /// Collision of `obj` against every object of the manager.
    fn collide_object(&self, obj: &O, callback: &mut dyn CollisionCallBackBase<O>);

    /// Distance of `obj` to every object of the manager.
    fn distance_object(&self, obj: &O, callback: &mut dyn DistanceCallBackBase<O>);

    /// Collision among the objects of the manager.
    fn collide(&self, callback: &mut dyn CollisionCallBackBase<O>);

    /// Distance among the objects of the manager.
    fn distance(&self, callback: &mut dyn DistanceCallBackBase<O>);

    /// Collision of the objects of the manager against those of `other_manager`.
    fn collide_manager(&self, other_manager: &Self, callback: &mut dyn CollisionCallBackBase<O>);

    /// Distance of the objects of the manager to those of `other_manager`.
    fn distance_manager(&self, other_manager: &Self, callback: &mut dyn DistanceCallBackBase<O>);

    /// Whether the manager has no objects.
    fn empty(&self) -> bool;

    /// Number of objects.
    fn size(&self) -> usize;
}
