//! Rust port of [coal](https://github.com/coal-library/coal), a collision detection
//! and distance computation library.
//!
//! All lengths are in metres.

use nalgebra::Isometry3;

/// A sphere centred at its local origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sphere {
    /// Radius in metres.
    pub radius: f64,
}

/// Signed distance between two spheres placed by `tf1` and `tf2`.
///
/// Negative values are the penetration depth.
/// Port of coal `ShapeShapeDistance<Sphere, Sphere>`.
///
/// ```
/// use nalgebra::Isometry3;
/// use rucoal::{Sphere, sphere_sphere_distance};
///
/// let s = Sphere { radius: 0.5 };
/// let d = sphere_sphere_distance(
///     &s,
///     &Isometry3::identity(),
///     &s,
///     &Isometry3::translation(2.0, 0.0, 0.0),
/// );
/// assert!((d - 1.0).abs() < 1e-12);
/// ```
#[must_use]
pub fn sphere_sphere_distance(
    s1: &Sphere,
    tf1: &Isometry3<f64>,
    s2: &Sphere,
    tf2: &Isometry3<f64>,
) -> f64 {
    (tf2.translation.vector - tf1.translation.vector).norm() - s1.radius - s2.radius
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_does_not_change_distance() {
        let s = Sphere { radius: 0.25 };
        let rotated = Isometry3::new(
            nalgebra::Vector3::zeros(),
            nalgebra::Vector3::new(0.3, 1.0, -2.0),
        );
        let d = sphere_sphere_distance(&s, &rotated, &s, &Isometry3::translation(0.0, 1.0, 0.0));
        assert!((d - 0.5).abs() < 1e-12);
    }
}
