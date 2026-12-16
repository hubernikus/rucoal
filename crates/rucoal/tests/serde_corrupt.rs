//! Truncated and bit-flipped states fail to deserialize or load a consistent value,
//! never panic or allocate what a corrupt length claims.
#![cfg(feature = "serde")]

use std::sync::Arc;

use rucoal::bv::aabb::Aabb;
use rucoal::bv::obb::Obb;
use rucoal::bv::obbrss::Obbrss;
use rucoal::bvh::bvh_model::BvhModel;
use rucoal::hfield::HeightField;
use rucoal::math::{MatrixXs, Transform3s, Triangle, Vec3s};
use rucoal::shape::convex::Convex;
use rucoal::shape::{Box, Ellipsoid, Sphere};
use serde::Serialize;
use serde::de::DeserializeOwned;

/// Every truncation of `state`, and `state` with each byte's bits flipped one at a time
/// and the byte zeroed and saturated.
fn mutations(state: &[u8]) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = (0..state.len()).map(|n| state[..n].to_vec()).collect();
    for i in 0..state.len() {
        let values = (0..8).map(|b| state[i] ^ (1 << b)).chain([0x00, 0xff]);
        for v in values {
            let mut s = state.to_vec();
            s[i] = v;
            out.push(s);
        }
    }
    out
}

type TestResult = Result<(), std::boxed::Box<dyn std::error::Error>>;

/// Deserializes every mutation of `v`'s state; a loaded value must serialize again.
fn fuzz<T: Serialize + DeserializeOwned>(v: &T) -> TestResult {
    let state = rmp_serde::to_vec(v)?;
    rmp_serde::from_slice::<T>(&state)?;
    for bad in mutations(&state) {
        if let Ok(back) = rmp_serde::from_slice::<T>(&bad) {
            rmp_serde::to_vec(&back)?;
        }
    }
    Ok(())
}

fn tetra() -> (Vec<Vec3s>, Vec<Triangle>) {
    (
        vec![Vec3s::zeros(), Vec3s::x(), Vec3s::y(), Vec3s::z()],
        vec![
            Triangle::new(0, 2, 1),
            Triangle::new(0, 1, 3),
            Triangle::new(0, 3, 2),
            Triangle::new(1, 2, 3),
        ],
    )
}

fn bvh<BV: rucoal::bvh::Bv>() -> Result<BvhModel<BV>, rucoal::bvh::BvhError> {
    let (ps, ts) = tetra();
    let mut m = BvhModel::new();
    m.begin_model(0, 0)?;
    m.base.add_sub_model(&ps, &ts)?;
    m.end_model()?;
    Ok(m)
}

#[test]
fn shapes() -> TestResult {
    fuzz(&Sphere::new(0.4))?;
    fuzz(&Box::new(0.6, 0.4, 0.8))?;
    fuzz(&Ellipsoid::new(0.3, 0.45, 0.2))?;
    fuzz(&Aabb {
        min: Vec3s::zeros(),
        max: Vec3s::new(1.0, 2.0, 3.0),
    })?;
    fuzz(&Transform3s::identity())?;
    let (ps, ts) = tetra();
    fuzz(&Convex::new(Arc::new(ps), Arc::new(ts))?)
}

#[test]
fn hierarchies() -> TestResult {
    fuzz(&bvh::<Obb>()?)?;
    fuzz(&bvh::<Obbrss>()?)?;
    let heights = MatrixXs::from_row_slice(2, 3, &[0.1, 0.2, 0.0, 0.3, -0.2, 0.1]);
    fuzz(&HeightField::<Aabb>::new(2.0, 1.0, &heights, 0.0)?)?;
    fuzz(&HeightField::<Obbrss>::new(2.0, 1.0, &heights, 0.0)?)
}

#[test]
fn huge_lengths_rejected() -> TestResult {
    let state = rmp_serde::to_vec(&bvh::<Obbrss>()?)?;
    // Array, bin and str headers claiming 2^32 - 1 elements, with nothing after them.
    for header in [
        [0xdd_u8, 0xff, 0xff, 0xff, 0xff],
        [0xc6, 0xff, 0xff, 0xff, 0xff],
        [0xdb, 0xff, 0xff, 0xff, 0xff],
    ] {
        for cut in 1..state.len() {
            let bad = [&state[..cut], &header[..]].concat();
            assert!(rmp_serde::from_slice::<BvhModel<Obbrss>>(&bad).is_err());
        }
    }
    Ok(())
}
