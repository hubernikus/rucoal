//! Distance between a triangle and a sphere.

use crate::math::{Transform3s, Vec3s};
use crate::shape::{Sphere, TriangleP};

/// Squared distance from `p` to the segment `[from, to]` and the closest point of the
/// segment, returned as `(squared distance, nearest)`.
fn segment_sqr_distance(from: &Vec3s, to: &Vec3s, p: &Vec3s) -> (f64, Vec3s) {
    let mut diff = p - from;
    let v = to - from;
    let mut t = v.dot(&diff);

    if t > 0.0 {
        let dot_vv = v.norm_squared();
        if t < dot_vv {
            t /= dot_vv;
            diff -= v * t;
        } else {
            t = 1.0;
            diff -= v;
        }
    } else {
        t = 0.0;
    }

    (diff.norm_squared(), from + v * t)
}

/// Whether the projection of `p` along `normal` lies inside the triangle `(p1, p2, p3)`.
fn project_in_triangle(p1: &Vec3s, p2: &Vec3s, p3: &Vec3s, normal: &Vec3s, p: &Vec3s) -> bool {
    let edge1 = p2 - p1;
    let edge2 = p3 - p2;
    let edge3 = p1 - p3;

    let p1_to_p = p - p1;
    let p2_to_p = p - p2;
    let p3_to_p = p - p3;

    let edge1_normal = edge1.cross(normal);
    let edge2_normal = edge2.cross(normal);
    let edge3_normal = edge3.cross(normal);

    let r1 = edge1_normal.dot(&p1_to_p);
    let r2 = edge2_normal.dot(&p2_to_p);
    let r3 = edge3_normal.dot(&p3_to_p);
    (r1 > 0.0 && r2 > 0.0 && r3 > 0.0) || (r1 <= 0.0 && r2 <= 0.0 && r3 <= 0.0)
}

/// Signed distance between a sphere and a triangle, returned as `(distance, p1, p2, normal)`
/// with `p1` on the sphere, `p2` on the triangle and the unit normal from sphere to triangle.
///
/// The closest triangle point is the projection of the sphere centre if it falls inside
/// the triangle, else the closest point of the nearest edge.
#[must_use]
pub fn sphere_triangle_distance(
    s: &Sphere,
    tf1: &Transform3s,
    tri: &TriangleP,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let p1_w = tf2.transform(&tri.a);
    let p2_w = tf2.transform(&tri.b);
    let p3_w = tf2.transform(&tri.c);

    let mut tri_normal = (p2_w - p1_w).cross(&(p3_w - p1_w));
    tri_normal = tri_normal.try_normalize(0.0).unwrap_or(tri_normal);
    let center = tf1.translation();
    // Both swept-sphere radii inflate the sphere alone; the distance is the same.
    let radius = s.radius + s.base.swept_sphere_radius() + tri.base.swept_sphere_radius();
    let p1_to_center = center - p1_w;
    let mut distance_from_plane = p1_to_center.dot(&tri_normal);
    let mut closest_point;
    let mut min_distance_sqr;

    if distance_from_plane < 0.0 {
        distance_from_plane *= -1.0;
        tri_normal *= -1.0;
    }

    if project_in_triangle(&p1_w, &p2_w, &p3_w, &tri_normal, center) {
        closest_point = center - tri_normal * distance_from_plane;
        min_distance_sqr = distance_from_plane * distance_from_plane;
    } else {
        (min_distance_sqr, closest_point) = segment_sqr_distance(&p1_w, &p2_w, center);

        let (distance_sqr, nearest_on_edge) = segment_sqr_distance(&p2_w, &p3_w, center);
        if distance_sqr < min_distance_sqr {
            min_distance_sqr = distance_sqr;
            closest_point = nearest_on_edge;
        }
        let (distance_sqr, nearest_on_edge) = segment_sqr_distance(&p3_w, &p1_w, center);
        if distance_sqr < min_distance_sqr {
            min_distance_sqr = distance_sqr;
            closest_point = nearest_on_edge;
        }
    }

    let mut normal = closest_point - center;
    normal = normal.try_normalize(0.0).unwrap_or(normal);
    let p1 = center + normal * (s.radius + s.base.swept_sphere_radius());
    let p2 = closest_point - normal * tri.base.swept_sphere_radius();
    let distance = min_distance_sqr.sqrt() - radius;
    (distance, p1, p2, normal)
}

/// [`sphere_triangle_distance`] with the shapes swapped: `p1` on the triangle, `p2` on the
/// sphere, normal from triangle to sphere.
#[must_use]
pub fn triangle_sphere_distance(
    s1: &TriangleP,
    tf1: &Transform3s,
    s2: &Sphere,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let (dist, p2, p1, normal) = sphere_triangle_distance(s2, tf2, s1, tf1);
    (dist, p1, p2, -normal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_distance_clamps() {
        let a = Vec3s::zeros();
        let b = Vec3s::new(2.0, 0.0, 0.0);
        assert_eq!(
            segment_sqr_distance(&a, &b, &Vec3s::new(-1.0, 1.0, 0.0)),
            (2.0, a)
        );
        assert_eq!(
            segment_sqr_distance(&a, &b, &Vec3s::new(3.0, 0.0, 0.0)),
            (1.0, b)
        );
        let (d, n) = segment_sqr_distance(&a, &b, &Vec3s::new(1.0, 2.0, 0.0));
        assert_eq!((d, n), (4.0, Vec3s::new(1.0, 0.0, 0.0)));
    }

    #[test]
    fn projection_inside_triangle() {
        let (a, b, c) = (Vec3s::zeros(), Vec3s::x(), Vec3s::y());
        let z = Vec3s::z();
        assert!(project_in_triangle(
            &a,
            &b,
            &c,
            &z,
            &Vec3s::new(0.2, 0.2, 5.0)
        ));
        assert!(!project_in_triangle(
            &a,
            &b,
            &c,
            &z,
            &Vec3s::new(0.8, 0.8, 5.0)
        ));
    }
}
