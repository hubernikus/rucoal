//! Distance between a sphere and a cylinder.

use crate::math::{Transform3s, Vec3s};
use crate::shape::{Cylinder, Sphere};

/// Signed distance between a sphere and a cylinder, returned as `(distance, p1, p2, normal)`
/// with `p1` on the sphere, `p2` on the cylinder and the unit normal from sphere to cylinder.
///
/// The closest cylinder feature is the side, a disc or a rim circle, chosen from the
/// abscissa of the sphere centre on the cylinder axis and its distance to the axis.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "names of the points in the geometric derivation"
)]
pub fn sphere_cylinder_distance(
    s1: &Sphere,
    tf1: &Transform3s,
    s2: &Cylinder,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let eps = f64::EPSILON.sqrt();
    let r1 = s1.radius;
    let r2 = s2.radius;
    let lz2 = s2.half_length;
    // Ends of the cylinder axis.
    let a = tf2.transform(&Vec3s::new(0.0, 0.0, -lz2));
    let b = tf2.transform(&Vec3s::new(0.0, 0.0, lz2));
    let s_c = tf1.translation();
    let u = tf2.rotation().column(2).into_owned();
    let a_s = s_c - a;
    // Abscissa of the sphere centre on the axis, from a.
    let s = u.dot(&a_s);
    let p = a + s * u;
    let ps = s_c - p;
    let d_ps = ps.norm();
    // Unit vector normal to the axis towards the sphere centre, zero on the axis.
    let mut v = Vec3s::zeros();
    if d_ps > eps {
        v = (1.0 / d_ps) * ps;
    }
    let mut dist;
    let mut p1;
    let mut p2;
    let mut normal;
    if s <= 0.0 {
        if d_ps <= r2 {
            // Closest point on the bottom disc.
            dist = -s - r1;
            p1 = s_c + r1 * u;
            p2 = a + d_ps * v;
            normal = u;
        } else {
            // Closest point on the bottom rim.
            p2 = a + r2 * v;
            let sp2 = p2 - s_c;
            let d_sp2 = sp2.norm();
            if d_sp2 > eps {
                normal = (1.0 / d_sp2) * sp2;
                p1 = s_c + r1 * normal;
                dist = d_sp2 - r1;
            } else {
                // Sphere centre on the rim.
                normal = p2 - 0.5 * (a + b);
                normal = normal.try_normalize(0.0).unwrap_or(normal);
                dist = -r1;
                p1 = s_c + r1 * normal;
            }
        }
    } else if s <= s2.half_length * 2.0 {
        normal = -v;
        dist = d_ps - r1 - r2;
        p2 = p + r2 * v;
        p1 = s_c - r1 * v;
    } else if d_ps <= r2 {
        // Closest point on the top disc.
        dist = s - s2.half_length * 2.0 - r1;
        p1 = s_c - r1 * u;
        p2 = b + d_ps * v;
        normal = -u;
    } else {
        // Closest point on the top rim.
        p2 = b + r2 * v;
        let sp2 = p2 - s_c;
        let d_sp2 = sp2.norm();
        if d_sp2 > eps {
            normal = (1.0 / d_sp2) * sp2;
            p1 = s_c + r1 * normal;
            dist = d_sp2 - r1;
        } else {
            // Sphere centre on the rim.
            normal = p2 - 0.5 * (a + b);
            normal = normal.try_normalize(0.0).unwrap_or(normal);
            p1 = s_c + r1 * normal;
            dist = -r1;
        }
    }

    let ssr1 = s1.base.swept_sphere_radius();
    let ssr2 = s2.base.swept_sphere_radius();
    if ssr1 > 0.0 || ssr2 > 0.0 {
        p1 += ssr1 * normal;
        p2 -= ssr2 * normal;
        dist -= ssr1 + ssr2;
    }

    (dist, p1, p2, normal)
}

/// [`sphere_cylinder_distance`] with the shapes swapped: `p1` on the cylinder, `p2` on the
/// sphere, normal from cylinder to sphere.
#[must_use]
pub fn cylinder_sphere_distance(
    s1: &Cylinder,
    tf1: &Transform3s,
    s2: &Sphere,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let (dist, p2, p1, normal) = sphere_cylinder_distance(s2, tf2, s1, tf1);
    (dist, p1, p2, -normal)
}
