//! Analytic distance between shape pairs, one file per pair.

pub mod box_halfspace;
pub mod box_plane;
pub mod box_sphere;
pub mod capsule_capsule;
pub mod capsule_halfspace;
pub mod capsule_plane;
pub mod cone_halfspace;
pub mod cone_plane;
pub mod convex_halfspace;
pub mod convex_plane;
pub mod cylinder_halfspace;
pub mod cylinder_plane;
pub mod ellipsoid_halfspace;
pub mod ellipsoid_plane;
pub mod halfspace_halfspace;
pub mod halfspace_plane;
pub mod plane_plane;
pub mod sphere_capsule;
pub mod sphere_cylinder;
pub mod sphere_halfspace;
pub mod sphere_plane;
pub mod sphere_sphere;
pub mod triangle_halfspace;
pub mod triangle_plane;
pub mod triangle_sphere;
pub mod triangle_triangle;

use crate::math::{Transform3s, Vec3s};
use crate::narrowphase::support_functions::{ShapeRef, SupportOptions, get_support};
use crate::shape::{Halfspace, Plane};

/// Signed distance between a half-space and a convex shape, returned as
/// `(distance, p1, p2, normal)` with `p1` on the half-space boundary, `p2` the deepest
/// point of the shape and the half-space normal.
///
/// When a face or edge of the shape is parallel to the boundary, `p2` is one point of it.
fn halfspace_distance(
    h: &Halfspace,
    tf1: &Transform3s,
    s: ShapeRef<'_>,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let new_h = h.transform(tf1);
    let n_2 = tf2.rotation().transpose() * new_h.n;
    let mut hint = 0;
    let p2 = tf2.transform(&get_support(
        s,
        &-n_2,
        &mut hint,
        SupportOptions::WithSweptSphere,
    ));
    let dist = new_h.signed_distance(&p2);
    let p1 = p2 - dist * new_h.n;
    (dist, p1, p2, new_h.n)
}

/// Signed distance between a plane and a convex shape, returned as
/// `(distance, p1, p2, normal)` with `p1` on the plane, `p2` on the shape and the normal
/// of the plane side the shape is on.
///
/// The plane is taken as its two half-spaces; the one with the larger distance wins.
fn plane_distance(
    plane: &Plane,
    tf1: &Transform3s,
    s: ShapeRef<'_>,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let new_h = plane.transform_to_halfspaces(tf1);
    let rt = tf2.rotation().transpose();
    let [d1, d2] = new_h.each_ref().map(|h| {
        let mut hint = 0;
        let p = tf2.transform(&get_support(
            s,
            &-(rt * h.n),
            &mut hint,
            SupportOptions::WithSweptSphere,
        ));
        (h.signed_distance(&p), p)
    });
    let (i, (dist, p2)) = if d1.0 >= d2.0 { (0, d1) } else { (1, d2) };
    let normal = new_h[i].n;
    (dist, p2 - dist * normal, p2, normal)
}

/// Both argument orders of the distance between a half-space or plane and a convex
/// shape; the reversed order swaps the witness points and negates the normal.
macro_rules! support_pair {
    ($doc:literal, $unbounded:ident, $shape:ident, $distance:ident, $fwd:ident, $rev:ident) => {
        use crate::math::{Transform3s, Vec3s};
        use crate::shape::{$shape, $unbounded};

        #[doc = concat!(
            "Signed distance between ", $doc, ", returned as `(distance, p1, p2, normal)` ",
            "with `p1` on `s1`, `p2` on `s2` and the normal from `s1` to `s2`."
        )]
        #[must_use]
        pub fn $fwd(
            s1: &$unbounded,
            tf1: &Transform3s,
            s2: &$shape,
            tf2: &Transform3s,
        ) -> (f64, Vec3s, Vec3s, Vec3s) {
            super::$distance(s1, tf1, s2.into(), tf2)
        }

        #[doc = concat!(
            "[`", stringify!($fwd), "`] with the shapes swapped: `p1` on `s1`, `p2` on `s2` ",
            "and the normal from `s1` to `s2`."
        )]
        #[must_use]
        pub fn $rev(
            s1: &$shape,
            tf1: &Transform3s,
            s2: &$unbounded,
            tf2: &Transform3s,
        ) -> (f64, Vec3s, Vec3s, Vec3s) {
            let (distance, p2, p1, normal) = super::$distance(s2, tf2, s1.into(), tf1);
            (distance, p1, p2, -normal)
        }
    };
}
pub(crate) use support_pair;
