//! Distance between two capsules.

use crate::math::{Transform3s, Vec3s};
use crate::shape::Capsule;

/// `num / denom` clamped to `[0, 1]`, for `denom >= 0`.
fn clamp(num: f64, denom: f64) -> f64 {
    debug_assert!(denom >= 0.0);
    if num <= 0.0 {
        0.0
    } else if num >= denom {
        1.0
    } else {
        num / denom
    }
}

/// `a + s d` with `s = s_n / s_d` clamped to `[0, 1]`, for `s_d >= 0`.
fn clamped_linear(a: &Vec3s, s_n: f64, s_d: f64, d: &Vec3s) -> Vec3s {
    debug_assert!(s_d >= 0.0);
    if s_n <= 0.0 {
        *a
    } else if s_n >= s_d {
        a + d
    } else {
        a + s_n / s_d * d
    }
}

/// Signed distance between two capsules, returned as `(distance, p1, p2, normal)` with
/// `p1` on `capsule1`, `p2` on `capsule2` and the unit normal from `capsule1` to `capsule2`.
///
/// The closest points of the two axis segments follow "Real-Time Collision Detection"
/// (Ericson), closest point of two line segments; the radii are then subtracted.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "names of the segment-segment derivation"
)]
pub fn capsule_capsule_distance(
    capsule1: &Capsule,
    tf1: &Transform3s,
    capsule2: &Capsule,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let epsilon = f64::EPSILON * 100.0;

    let c1 = tf1.translation();
    let c2 = tf2.translation();
    let half_length1 = capsule1.half_length;
    let half_length2 = capsule2.half_length;
    let radius1 = capsule1.radius + capsule1.base.swept_sphere_radius();
    let radius2 = capsule2.radius + capsule2.base.swept_sphere_radius();
    // Segment directions, of length 2 * half length.
    let d1 = 2.0 * half_length1 * tf1.rotation().column(2);
    let d2 = 2.0 * half_length2 * tf2.rotation().column(2);

    // Segment i runs from pi to pi + di.
    let p1 = c1 - d1 / 2.0;
    let p2 = c2 - d2 / 2.0;
    let r = p1 - p2;
    let a = d1.dot(&d1);
    let b = d1.dot(&d2);
    let c = d1.dot(&r);
    let e = d2.dot(&d2);
    let f = d2.dot(&r);

    let w1;
    let w2;
    if a <= epsilon {
        w1 = p1;
        if e <= epsilon {
            // Both segments are points.
            w2 = p2;
        } else {
            w2 = clamped_linear(&p2, f, e, &d2);
        }
    } else if e <= epsilon {
        w1 = clamped_linear(&p1, -c, a, &d1);
        w2 = p2;
    } else {
        // Zero when the segments are parallel.
        let denom = (a * e - b * b).max(0.0);

        let s;
        let t;
        if denom > epsilon {
            s = clamp(b * f - c * e, denom);
            t = b * s + f;
        } else {
            s = 0.0;
            t = f;
        }

        if t <= 0.0 {
            w2 = p2;
            w1 = clamped_linear(&p1, -c, a, &d1);
        } else if t >= e {
            w1 = clamped_linear(&p1, b - c, a, &d1);
            w2 = p2 + d2;
        } else {
            w1 = p1 + s * d1;
            w2 = p2 + t / e * d2;
        }
    }

    let mut distance = (w1 - w2).norm();
    distance -= radius1 + radius2;
    let normal = (w2 - w1).try_normalize(0.0).unwrap_or(w2 - w1);
    (
        distance,
        w1 + radius1 * normal,
        w2 - radius2 * normal,
        normal,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_to_unit_interval() {
        assert_eq!(clamp(-1.0, 2.0), 0.0);
        assert_eq!(clamp(3.0, 2.0), 1.0);
        assert_eq!(clamp(1.0, 4.0), 0.25);
    }

    #[test]
    fn clamped_linear_stays_on_segment() {
        let a = Vec3s::x();
        let d = Vec3s::new(0.0, 2.0, 0.0);
        assert_eq!(clamped_linear(&a, -1.0, 2.0, &d), a);
        assert_eq!(clamped_linear(&a, 5.0, 2.0, &d), a + d);
        assert_eq!(clamped_linear(&a, 1.0, 2.0, &d), Vec3s::new(1.0, 1.0, 0.0));
    }
}
