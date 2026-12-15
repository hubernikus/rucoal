//! Distance between two spheres.

use crate::math::{Transform3s, Vec3s};
use crate::shape::Sphere;

/// Signed distance between two spheres, with witness points `p1` on `s1` and `p2` on `s2`
/// and the unit normal from `s1` to `s2`, returned as `(distance, p1, p2, normal)`.
///
/// The distance is negative when the spheres overlap.
/// Concentric spheres get the normal `x`.
#[must_use]
pub fn sphere_sphere_distance(
    s1: &Sphere,
    tf1: &Transform3s,
    s2: &Sphere,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let center1 = tf1.translation();
    let center2 = tf2.translation();
    let r1 = s1.radius + s1.base.swept_sphere_radius();
    let r2 = s2.radius + s2.base.swept_sphere_radius();

    let c1c2 = center2 - center1;
    let cdist = c1c2.norm();
    let mut unit = Vec3s::x();
    if cdist > f64::EPSILON {
        unit = c1c2 / cdist;
    }
    let dist = cdist - r1 - r2;
    (dist, center1 + r1 * unit, center2 - r2 * unit, unit)
}
