//! Distance between a half-space and a plane.

use super::halfspace_halfspace::transform_halfspace;
use super::plane_plane::transform_plane;
use crate::math::{Transform3s, Vec3s};
use crate::shape::{Halfspace, Plane};

/// Signed distance between a half-space and a plane, returned as `(distance, p1, p2, normal)`
/// with `p1` on the half-space, `p2` on the plane and the normal from half-space to plane.
///
/// A plane not parallel to the half-space cannot be separated from it by a translation:
/// the distance is `-f64::MAX`, `p1 = p2` is a point of the intersection line and the
/// normal its (unnormalised) direction.
#[must_use]
pub fn halfspace_plane_distance(
    s1: &Halfspace,
    tf1: &Transform3s,
    s2: &Plane,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let new_s1 = transform_halfspace(s1, tf1);
    let new_s2 = transform_plane(s2, tf2);

    let mut distance;
    let mut p1;
    let mut p2;
    let normal;
    let dir = new_s1.n.cross(&new_s2.n);
    let dir_sq_norm = dir.norm_squared();

    if dir_sq_norm < f64::EPSILON {
        normal = new_s1.n;
        distance = if new_s1.n.dot(&new_s2.n) > 0.0 {
            new_s2.d - new_s1.d
        } else {
            -(new_s1.d + new_s2.d)
        };
        p1 = new_s1.n * new_s1.d;
        p2 = new_s2.n * new_s2.d;
    } else {
        distance = -f64::MAX;
        normal = dir;
        p1 = (new_s2.n * new_s1.d - new_s1.n * new_s2.d).cross(&dir) / dir_sq_norm;
        p2 = p1;
    }

    let ssr1 = s1.base.swept_sphere_radius();
    let ssr2 = s2.base.swept_sphere_radius();
    if ssr1 > 0.0 || ssr2 > 0.0 {
        p1 += ssr1 * normal;
        p2 -= ssr2 * normal;
        distance -= ssr1 + ssr2;
    }

    (distance, p1, p2, normal)
}

/// [`halfspace_plane_distance`] with the shapes swapped: `p1` on the plane, `p2` on the
/// half-space, normal from plane to half-space.
#[must_use]
pub fn plane_halfspace_distance(
    s1: &Plane,
    tf1: &Transform3s,
    s2: &Halfspace,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let (dist, p2, p1, normal) = halfspace_plane_distance(s2, tf2, s1, tf1);
    (dist, p1, p2, -normal)
}
