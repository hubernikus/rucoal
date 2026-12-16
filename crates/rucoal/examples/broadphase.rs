//! Broad phase over moving spheres: a dynamic AABB tree reports the pairs whose boxes
//! overlap, and the narrow phase checks only those.
#![expect(clippy::print_stdout, reason = "an example prints its results")]

use std::cell::Cell;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use rucoal::Error;
use rucoal::broadphase::{
    BroadPhaseCollisionManager, BroadPhaseObject, CollisionCallBackCollect,
    DynamicAABBTreeCollisionManager,
};
use rucoal::bv::aabb::Aabb;
use rucoal::collision::{CollisionRequest, CollisionResult, collide};
use rucoal::math::{Transform3s, Vec3s};
use rucoal::shape::Sphere;

/// A sphere moving along a straight line.
struct Body {
    shape: Sphere,
    position: Cell<Vec3s>,
    velocity: Vec3s,
}

/// Handle the manager stores; compares by identity.
#[derive(Clone)]
struct Handle(Rc<Body>);

impl PartialEq for Handle {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Handle {}

impl Hash for Handle {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Rc::as_ptr(&self.0).hash(state);
    }
}

impl BroadPhaseObject for Handle {
    type BV = Aabb;

    fn aabb(&self) -> Aabb {
        let c = self.0.position.get();
        let r = self.0.shape.radius;
        Aabb::from_points(&c.add_scalar(-r), &c.add_scalar(r))
    }
}

fn main() -> Result<(), Error> {
    // Six spheres on a circle, all heading for the centre.
    let bodies: Vec<Handle> = (0..6)
        .map(|i| {
            let angle = f64::from(i) * std::f64::consts::TAU / 6.0;
            let start = Vec3s::new(angle.cos(), angle.sin(), 0.0) * 2.0;
            Handle(Rc::new(Body {
                shape: Sphere::new(0.25),
                position: Cell::new(start),
                velocity: -start * 0.2,
            }))
        })
        .collect();

    let mut manager = DynamicAABBTreeCollisionManager::new();
    manager.register_objects(&bodies);
    manager.setup();

    for step in 0..5 {
        for b in &bodies {
            b.0.position.set(b.0.position.get() + b.0.velocity);
        }
        manager.update()?;

        let mut candidates = CollisionCallBackCollect::new(bodies.len() * bodies.len());
        manager.collide(&mut candidates);

        let mut colliding = 0;
        for (a, b) in candidates.get_collision_pairs() {
            let (tf_a, tf_b) = (
                Transform3s::from_translation(a.0.position.get()),
                Transform3s::from_translation(b.0.position.get()),
            );
            let mut request = CollisionRequest::default();
            let mut result = CollisionResult::default();
            colliding += collide(
                &a.0.shape,
                &tf_a,
                &b.0.shape,
                &tf_b,
                &mut request,
                &mut result,
            )?
            .min(1);
        }
        println!(
            "step {step}: {} candidate pairs, {colliding} colliding",
            candidates.num_collision_pairs()
        );
    }
    Ok(())
}
