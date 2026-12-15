//! Distance between two triangles.
//!
//! The pair distance itself runs GJK and arrives with it; this file holds the penetration
//! estimate it uses once GJK reports a collision.

use crate::math::Vec3s;

/// Upper bound of the penetration depth of triangle `(q1, q2, q3)` into triangle
/// `(p1, p2, p3)`, both in the world frame, returned as `(depth, normal)`.
///
/// The normal is the unit normal of the first triangle; the depth is how far the second
/// triangle must move along it to be collision free.
#[must_use]
pub fn compute_penetration(
    p1: &Vec3s,
    p2: &Vec3s,
    p3: &Vec3s,
    q1: &Vec3s,
    q2: &Vec3s,
    q3: &Vec3s,
) -> (f64, Vec3s) {
    let u = (p2 - p1).cross(&(p3 - p1));
    let normal = u.try_normalize(0.0).unwrap_or(u);
    let depth1 = (p1 - q1).dot(&normal);
    let depth2 = (p1 - q2).dot(&normal);
    let depth3 = (p1 - q3).dot(&normal);
    (depth1.max(depth2.max(depth3)), normal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penetration_is_deepest_vertex_along_first_normal() {
        let (p1, p2, p3) = (Vec3s::zeros(), Vec3s::x(), Vec3s::y());
        let q1 = Vec3s::new(0.2, 0.2, -0.3);
        let q2 = Vec3s::new(0.2, 0.2, 0.5);
        let q3 = Vec3s::new(0.1, 0.3, -0.1);
        let (depth, normal) = compute_penetration(&p1, &p2, &p3, &q1, &q2, &q3);
        assert_eq!(normal, Vec3s::z());
        assert!((depth - 0.3).abs() < 1e-15);
    }
}
