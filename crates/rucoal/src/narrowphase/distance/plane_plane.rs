//! Distance between two planes.

use crate::math::{DUMMY_PRECISION, Transform3s, Vec3s};
use crate::shape::Plane;

/// Plane `a` moved by `tf`: `n' = R n`, `d' = d + n' . T`, renormalised.
pub(crate) fn transform_plane(a: &Plane, tf: &Transform3s) -> Plane {
    let n = tf.rotation() * a.n;
    let d = a.d + n.dot(tf.translation());
    Plane {
        base: a.base,
        ..Plane::new(n, d)
    }
}

/// Signed distance between two planes, returned as `(distance, p1, p2, normal)` with
/// `p1` on `s1`, `p2` on `s2` and the normal from `s1` to `s2`.
///
/// Planes that are not parallel cannot be separated by a translation: their distance is
/// `-f64::MAX`, `p1 = p2` is a point of the intersection line and the normal its
/// (unnormalised) direction.
#[must_use]
pub fn plane_plane_distance(
    s1: &Plane,
    tf1: &Transform3s,
    s2: &Plane,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let new_s1 = transform_plane(s1, tf1);
    let new_s2 = transform_plane(s2, tf2);

    let mut distance;
    let mut p1;
    let mut p2;
    let normal;
    let dir = new_s1.n.cross(&new_s2.n);
    let dir_sq_norm = dir.norm_squared();

    if dir_sq_norm < f64::EPSILON {
        p1 = new_s1.n * new_s1.d;
        p2 = new_s2.n * new_s2.d;
        distance = (p1 - p2).norm();

        normal = if distance > DUMMY_PRECISION {
            (p2 - p1).try_normalize(0.0).unwrap_or(p2 - p1)
        } else {
            new_s1.n
        };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_moves_offset_and_keeps_swept_sphere() {
        let mut p = Plane::new(Vec3s::z(), 1.0);
        p.base.set_swept_sphere_radius(0.1).unwrap();
        let tf = Transform3s::from_translation(Vec3s::new(0.0, 0.0, -2.0));
        let moved = transform_plane(&p, &tf);
        assert_eq!((moved.n, moved.d), (Vec3s::z(), -1.0));
        assert_eq!(moved.base.swept_sphere_radius(), 0.1);
    }
}
