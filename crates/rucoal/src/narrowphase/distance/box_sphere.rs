//! Distance between a box and a sphere.

use crate::math::{Transform3s, Vec3s};
use crate::shape::{Box, Sphere};

/// Signed distance between a box and a sphere, returned as `(distance, pb, ps, normal)`
/// with `pb` on the box, `ps` on the sphere and the unit normal from box to sphere.
///
/// Follows "Real-Time Collision Detection" (Ericson): clamp the sphere centre to the box;
/// a centre inside the box leaves through the nearest face.
#[must_use]
pub fn box_sphere_distance(
    b: &Box,
    tfb: &Transform3s,
    s: &Sphere,
    tfs: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let os = tfs.translation();
    let ob = tfb.translation();
    let rb = tfb.rotation();

    let mut pb = *ob;

    let mut outside = false;
    let os_in_b_frame = rb.transpose() * (os - ob);
    let mut axis = 0;
    let mut min_d = f64::MAX;
    for i in 0..3 {
        if os_in_b_frame[i] < -b.half_side[i] {
            pb -= b.half_side[i] * rb.column(i);
            outside = true;
        } else if os_in_b_frame[i] > b.half_side[i] {
            pb += b.half_side[i] * rb.column(i);
            outside = true;
        } else {
            pb += os_in_b_frame[i] * rb.column(i);
            if !outside {
                let facedist = b.half_side[i] - os_in_b_frame[i].abs();
                if facedist < min_d {
                    axis = i;
                    min_d = facedist;
                }
            }
        }
    }
    let mut normal = pb - os;
    let pdist = normal.norm();
    let mut dist;
    if outside {
        dist = pdist - s.radius;
        normal /= -pdist;
    } else {
        normal = if os_in_b_frame[axis] >= 0.0 {
            rb.column(axis).into_owned()
        } else {
            -rb.column(axis)
        };
        dist = -min_d - s.radius;
    }
    let mut ps = os - s.radius * normal;
    if !outside || dist <= 0.0 {
        // Project pb onto the box surface.
        pb = ps - dist * normal;
    }

    let ssr_box = b.base.swept_sphere_radius();
    let ssr_sphere = s.base.swept_sphere_radius();
    if ssr_box > 0.0 || ssr_sphere > 0.0 {
        pb += ssr_box * normal;
        ps -= ssr_sphere * normal;
        dist -= ssr_box + ssr_sphere;
    }

    (dist, pb, ps, normal)
}

/// [`box_sphere_distance`] with the shapes swapped: `p1` on the sphere, `p2` on the box,
/// normal from sphere to box.
#[must_use]
pub fn sphere_box_distance(
    s1: &Sphere,
    tf1: &Transform3s,
    s2: &Box,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let (dist, p2, p1, normal) = box_sphere_distance(s2, tf2, s1, tf1);
    (dist, p1, p2, -normal)
}
