//! Volume, centre of mass and inertia of shapes against the reference values that
//! `data/gen_shape_utils.py` generates.

use rucoal::shape::geometric_shapes_utility::MassProperties;
use rucoal::shape::{Box, Capsule, Cone, Cylinder, Ellipsoid, Halfspace, Plane, Sphere, TriangleP};

include!("data/shape_utils_ref.rs");

const TOL: f64 = 1e-15;

fn assert_close(got: &[f64], want: &[f64], what: &str) {
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= TOL, "{what}: got {got:?}, want {want:?}");
    }
}

#[test]
fn mass_properties_match_reference() {
    for (name, shape, volume, com, inertia, inertia_com) in mass_properties_ref() {
        assert_close(&[shape.compute_volume()], &[volume], name);
        assert_close(shape.compute_com().as_slice(), &com, name);
        // The reference is row-major, nalgebra stores column-major.
        let rows = |m: rucoal::math::Matrix3s| m.transpose().as_slice().to_vec();
        assert_close(&rows(shape.compute_moment_of_inertia()), &inertia, name);
        assert_close(
            &rows(shape.compute_moment_of_inertia_related_to_com()),
            &inertia_com,
            name,
        );
    }
}

#[test]
fn shapes_without_volume_keep_defaults() {
    let shapes: [&dyn MassProperties; 3] = [
        &TriangleP::default(),
        &Halfspace::default(),
        &Plane::default(),
    ];
    for s in shapes {
        assert!(s.compute_volume().abs() <= 0.0);
        assert!(s.compute_com().norm() <= 0.0);
        assert!(s.compute_moment_of_inertia().iter().all(|x| x.is_nan()));
        assert!(
            s.compute_moment_of_inertia_related_to_com()
                .iter()
                .all(|x| x.is_nan())
        );
    }
}
