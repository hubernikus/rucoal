//! Round trips of the serde-enabled types through a binary format.
#![cfg(feature = "serde")]

use std::error::Error;
use std::fmt::Debug;

use nalgebra::{Rotation3, Vector3};
use rucoal::collision::{
    CollisionRequest, CollisionRequestFlag, CollisionResult, Contact, CpuTimes, DistanceRequest,
    DistanceResult, NodeType, ObjectType, QueryRequest, QueryResult,
};
use rucoal::math::{
    GjkConvergenceCriterion, GjkConvergenceCriterionType, GjkInitialGuess, GjkVariant,
    Quadrilateral, Transform3s, Triangle, Vec3s,
};
use rucoal::shape::{
    Box, Capsule, Cone, Cylinder, Ellipsoid, Halfspace, Plane, ShapeBase, Sphere, TriangleP,
};
use serde::Serialize;
use serde::de::DeserializeOwned;

type TestResult<T = ()> = Result<T, std::boxed::Box<dyn Error>>;

/// Serializes and deserializes `v`; every field must survive bit for bit, NaN included.
fn round_trip<T: Serialize + DeserializeOwned + Debug>(v: &T) -> TestResult<T> {
    let back: T = rmp_serde::from_slice(&rmp_serde::to_vec(v)?)?;
    assert_eq!(format!("{back:?}"), format!("{v:?}"));
    Ok(back)
}

/// Round trip that must also compare equal.
fn same<T: Serialize + DeserializeOwned + Debug + PartialEq>(v: &T) -> TestResult {
    assert_eq!(&round_trip(v)?, v);
    Ok(())
}

#[test]
fn math_types() -> TestResult {
    let r = *Rotation3::from_euler_angles(0.1, -0.7, 2.3).matrix();
    same(&Transform3s::new(r, Vec3s::new(0.5, -1.25, 3.0)))?;
    same(&Transform3s::identity())?;
    same(&Triangle::new(3, 1, 4))?;
    same(&Triangle::default())?;
    same(&Quadrilateral::new(2, 7, 1, 8))?;
    same(&GjkInitialGuess::BoundingVolumeGuess)?;
    same(&GjkVariant::NesterovAcceleration)?;
    same(&GjkConvergenceCriterion::Hybrid)?;
    same(&GjkConvergenceCriterionType::Absolute)?;
    Ok(())
}

#[test]
fn shapes() -> TestResult {
    let mut sphere = Sphere::new(0.4);
    sphere
        .base
        .set_swept_sphere_radius(0.05)
        .expect("valid radius");
    same(&sphere)?;
    same(&ShapeBase::default())?;
    same(&Box::new(0.6, 0.4, 0.8))?;
    same(&Ellipsoid::new(0.3, 0.45, 0.2))?;
    same(&Capsule::new(0.25, 0.7))?;
    same(&Cone::new(0.35, 0.7))?;
    same(&Cylinder::new(0.3, 0.6))?;
    same(&TriangleP::new(
        Vec3s::new(-0.3, -0.2, 0.0),
        Vec3s::new(0.4, -0.1, 0.05),
        Vec3s::new(0.0, 0.35, -0.05),
    ))?;
    same(&Halfspace::new(Vector3::new(0.0, 0.6, 0.8), -0.1))?;
    same(&Plane::new(Vector3::new(0.0, 0.0, 1.0), f64::INFINITY))?;
    same(&ObjectType::Geom)?;
    same(&NodeType::GeomEllipsoid)?;
    Ok(())
}

#[test]
fn negative_swept_sphere_radius_rejected() -> TestResult {
    let state = rmp_serde::to_vec(&(-0.1_f64,))?;
    assert!(rmp_serde::from_slice::<ShapeBase>(&state).is_err());
    let state = rmp_serde::to_vec(&((-0.1_f64,), 0.4_f64))?;
    assert!(rmp_serde::from_slice::<Sphere>(&state).is_err());
    Ok(())
}

#[test]
fn query_types() -> TestResult {
    let mut query = QueryRequest {
        gjk_variant: GjkVariant::PolyakAcceleration,
        gjk_tolerance: 1e-8,
        ..QueryRequest::default()
    };
    query.cached_gjk_guess = Vec3s::new(1.0, 2.0, 3.0);
    same(&query)?;
    same(&QueryResult::default())?;
    same(&CpuTimes {
        wall: 1.5,
        user: 0.5,
        system: 0.25,
    })?;
    same(&(CollisionRequestFlag::CONTACT | CollisionRequestFlag::DISTANCE_LOWER_BOUND))?;
    let request = CollisionRequest {
        query,
        security_margin: 0.01,
        ..CollisionRequest::default()
    };
    same(&request)?;
    same(&DistanceRequest::new(true, false, 0.1, 0.2))?;

    let contact = Contact::new(1, 2, Vec3s::new(0.1, 0.2, 0.3), Vec3s::z(), 0.05);
    same(&contact)?;
    let mut collision = CollisionResult::default();
    collision.add_contact(contact);
    collision.distance_lower_bound = -0.05;
    collision.normal = Vec3s::z();
    collision.nearest_points = [Vec3s::x(), Vec3s::y()];
    same(&collision)?;
    // Defaults hold NaN, which never compares equal, so only the fields are checked.
    round_trip(&CollisionResult::default())?;

    let mut distance = DistanceResult::new(0.3);
    distance.normal = Vec3s::x();
    distance.nearest_points = [Vec3s::zeros(), Vec3s::new(0.3, 0.0, 0.0)];
    distance.update(0.2, 4, 5);
    same(&distance)?;
    round_trip(&DistanceResult::default())?;
    Ok(())
}
