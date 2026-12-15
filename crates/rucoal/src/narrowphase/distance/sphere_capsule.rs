//! Distance between a sphere and a capsule.

use crate::math::{Transform3s, Vec3s};
use crate::shape::{Capsule, Sphere};

/// Point of the segment `[s1, s2]` closest to `p`.
fn line_segment_point_closest_to_point(p: &Vec3s, s1: &Vec3s, s2: &Vec3s) -> Vec3s {
    let v = s2 - s1;
    let w = p - s1;

    let c1 = w.dot(&v);
    let c2 = v.dot(&v);

    if c1 <= 0.0 {
        *s1
    } else if c2 <= c1 {
        *s2
    } else {
        let b = c1 / c2;
        s1 + v * b
    }
}

/// Signed distance between a sphere and a capsule, returned as `(distance, p1, p2, normal)`
/// with `p1` on the sphere, `p2` on the capsule and the unit normal from sphere to capsule.
///
/// A sphere centre on the capsule axis gets the normal `x`.
#[must_use]
pub fn sphere_capsule_distance(
    s1: &Sphere,
    tf1: &Transform3s,
    s2: &Capsule,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let pos1 = tf2.transform(&Vec3s::new(0.0, 0.0, s2.half_length));
    let pos2 = tf2.transform(&Vec3s::new(0.0, 0.0, -s2.half_length));
    let s_c = tf1.translation();

    let segment_point = line_segment_point_closest_to_point(s_c, &pos1, &pos2);
    let mut normal = segment_point - s_c;
    let norm = normal.norm();
    let r1 = s1.radius + s1.base.swept_sphere_radius();
    let r2 = s2.radius + s2.base.swept_sphere_radius();
    let dist = norm - r1 - r2;

    if norm > f64::EPSILON {
        normal = normal.try_normalize(0.0).unwrap_or(normal);
    } else {
        normal = Vec3s::x();
    }
    let p1 = s_c + normal * r1;
    let p2 = segment_point - normal * r2;
    (dist, p1, p2, normal)
}

/// [`sphere_capsule_distance`] with the shapes swapped: `p1` on the capsule, `p2` on the
/// sphere, normal from capsule to sphere.
#[must_use]
pub fn capsule_sphere_distance(
    s1: &Capsule,
    tf1: &Transform3s,
    s2: &Sphere,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let (dist, p2, p1, normal) = sphere_capsule_distance(s2, tf2, s1, tf1);
    (dist, p1, p2, -normal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closest_point_clamps_to_segment() {
        let a = Vec3s::zeros();
        let b = Vec3s::new(2.0, 0.0, 0.0);
        let f = |x: f64| line_segment_point_closest_to_point(&Vec3s::new(x, 1.0, 0.0), &a, &b);
        assert_eq!(f(-1.0), a);
        assert_eq!(f(3.0), b);
        assert_eq!(f(0.5), Vec3s::new(0.5, 0.0, 0.0));
    }
}
