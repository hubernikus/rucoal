//! Distance, nearest points and collision between primitive shapes.
#![expect(clippy::print_stdout, reason = "an example prints its results")]

use nalgebra::Rotation3;
use rucoal::Error;
use rucoal::collision::{
    CollisionRequest, CollisionRequestFlag, CollisionResult, DistanceRequest, DistanceResult,
    collide, distance,
};
use rucoal::math::{Transform3s, Vec3s};
use rucoal::shape::{Box, Capsule, Ellipsoid};

fn main() -> Result<(), Error> {
    let cube = Box::new(1.0, 1.0, 1.0);
    let capsule = Capsule::new(0.2, 0.8);
    let ellipsoid = Ellipsoid::new(0.3, 0.2, 0.4);
    let at_origin = Transform3s::identity();
    let tilted = Transform3s::new(
        *Rotation3::from_euler_angles(0.4, 0.0, 0.3).matrix(),
        Vec3s::new(1.2, 0.3, 0.0),
    );

    // Separated: distance, nearest points and the normal from the first to the second.
    let mut request = DistanceRequest::default();
    let mut result = DistanceResult::default();
    let d = distance(
        &cube,
        &at_origin,
        &capsule,
        &tilted,
        &mut request,
        &mut result,
    )?;
    let [p1, p2] = result.nearest_points;
    println!("box-capsule distance {d:.4} m");
    println!("  nearest points {p1:.3?} {p2:.3?}");

    // Penetrating: with signed distance enabled, the distance is minus the depth.
    // A result keeps the smallest distance it has seen, so each query gets a fresh one.
    let overlapping = Transform3s::from_translation(Vec3s::new(0.6, 0.0, 0.0));
    request.enable_signed_distance = true;
    result = DistanceResult::default();
    let d = distance(
        &cube,
        &at_origin,
        &ellipsoid,
        &overlapping,
        &mut request,
        &mut result,
    )?;
    println!(
        "box-ellipsoid signed distance {d:.4} m, normal {:.3?}",
        result.normal
    );

    // Collision with contacts: point, normal and penetration depth.
    let mut request = CollisionRequest::with_flag(CollisionRequestFlag::CONTACT, 1);
    let mut result = CollisionResult::default();
    collide(
        &cube,
        &at_origin,
        &ellipsoid,
        &overlapping,
        &mut request,
        &mut result,
    )?;
    for c in result.contacts() {
        println!(
            "contact at {:.3?}, depth {:.4} m",
            c.pos, c.penetration_depth
        );
    }
    Ok(())
}
