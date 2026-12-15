//! Integration tests of the public distance API.

use nalgebra::Isometry3;
use rucoal::{Sphere, sphere_sphere_distance};

#[test]
fn overlapping_spheres_have_negative_distance() {
    let s = Sphere { radius: 1.0 };
    let d = sphere_sphere_distance(
        &s,
        &Isometry3::identity(),
        &s,
        &Isometry3::translation(0.0, 0.0, 1.5),
    );
    assert!((d + 0.5).abs() < 1e-12);
}

#[test]
fn distance_is_symmetric() {
    let a = Sphere { radius: 0.1 };
    let b = Sphere { radius: 0.3 };
    let ta = Isometry3::translation(1.0, -2.0, 0.5);
    let tb = Isometry3::translation(-0.5, 0.0, 2.0);
    let ab = sphere_sphere_distance(&a, &ta, &b, &tb);
    let ba = sphere_sphere_distance(&b, &tb, &a, &ta);
    assert!((ab - ba).abs() < 1e-12);
}
