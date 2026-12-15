//! Triangle plane, point projection onto simplices and triangle-triangle distance.

use crate::math::{Matrix3s, Transform3s, Vec3s, tools::triple};

/// Unit normal `n` and offset `t = n . v1` of the plane through `v1`, `v2`, `v3`.
///
/// `None` when the triangle has zero area.
#[must_use]
pub fn build_triangle_plane(v1: &Vec3s, v2: &Vec3s, v3: &Vec3s) -> Option<(Vec3s, f64)> {
    let n = (v2 - v1).cross(&(v3 - v1));
    let norm2 = n.norm_squared();
    if norm2 > 0.0 {
        let n = n / norm2.sqrt();
        let t = n.dot(v1);
        return Some((n, t));
    }
    None
}

/// Projection of a point onto a segment, triangle or tetrahedron.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectResult {
    /// Barycentric coordinates of the projection on the simplex vertices (first 2, 3 or 4 used).
    pub parameterization: [f64; 4],
    /// Squared distance from the point to the simplex, -1 for a degenerate simplex.
    pub sqr_distance: f64,
    /// Bit `i` set when vertex `i` has a nonzero weight in the projection.
    pub encode: u32,
}

impl Default for ProjectResult {
    fn default() -> Self {
        Self {
            parameterization: [0.0; 4],
            sqr_distance: -1.0,
            encode: 0,
        }
    }
}

const NEXTI: [usize; 3] = [1, 2, 0];

/// Projects `p` onto the segment `a`-`b`.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
pub fn project_line(a: &Vec3s, b: &Vec3s, p: &Vec3s) -> ProjectResult {
    let mut res = ProjectResult::default();

    let d = b - a;
    let l = d.norm_squared();

    if l > 0.0 {
        let t = (p - a).dot(&d);
        res.parameterization[1] = if t >= l {
            1.0
        } else if t <= 0.0 {
            0.0
        } else {
            t / l
        };
        res.parameterization[0] = 1.0 - res.parameterization[1];
        if t >= l {
            res.sqr_distance = (p - b).norm_squared();
            res.encode = 2;
        } else if t <= 0.0 {
            res.sqr_distance = (p - a).norm_squared();
            res.encode = 1;
        } else {
            res.sqr_distance = (a + d * res.parameterization[1] - p).norm_squared();
            res.encode = 3;
        }
    }

    res
}

/// Projects `p` onto the triangle `a`-`b`-`c`.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
pub fn project_triangle(a: &Vec3s, b: &Vec3s, c: &Vec3s, p: &Vec3s) -> ProjectResult {
    let mut res = ProjectResult::default();

    let vt = [a, b, c];
    let dl = [a - b, b - c, c - a];
    let n = dl[0].cross(&dl[1]);
    let l = n.norm_squared();

    if l > 0.0 {
        let mut mindist = -1.0;
        for i in 0..3 {
            // p is outside this edge, so the projection can only lie on the edge.
            if (vt[i] - p).dot(&dl[i].cross(&n)) > 0.0 {
                let j = NEXTI[i];
                let res_line = project_line(vt[i], vt[j], p);

                if mindist < 0.0 || res_line.sqr_distance < mindist {
                    mindist = res_line.sqr_distance;
                    res.encode = encode_edge(res_line.encode, i, j);
                    res.parameterization[i] = res_line.parameterization[0];
                    res.parameterization[j] = res_line.parameterization[1];
                    res.parameterization[NEXTI[j]] = 0.0;
                }
            }
        }

        if mindist < 0.0 {
            let d = (a - p).dot(&n);
            let s = l.sqrt();
            let p_to_project = n * (d / l);
            mindist = p_to_project.norm_squared();
            res.encode = 7;
            res.parameterization[0] = dl[1].cross(&(b - p - p_to_project)).norm() / s;
            res.parameterization[1] = dl[2].cross(&(c - p - p_to_project)).norm() / s;
            res.parameterization[2] = 1.0 - res.parameterization[0] - res.parameterization[1];
        }

        res.sqr_distance = mindist;
    }

    res
}

/// Projects `p` onto the tetrahedron `a`-`b`-`c`-`d`.
///
/// `d` is the vertex added last: if `p` lies beyond face `abc`, away from `d`, only that face
/// is considered. A flat tetrahedron returns the default result.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
pub fn project_tetrahedra(a: &Vec3s, b: &Vec3s, c: &Vec3s, d: &Vec3s, p: &Vec3s) -> ProjectResult {
    let mut res = ProjectResult::default();

    let vt = [a, b, c, d];
    let dl = [a - d, b - d, c - d];
    let vl = triple(&dl[0], &dl[1], &dl[2]);
    let ng = (vl * (a - p).dot(&(b - c).cross(&(a - b)))) <= 0.0;
    if ng && vl.abs() > 0.0 {
        let mut mindist = -1.0;

        for i in 0..3 {
            let j = NEXTI[i];
            let s = vl * (d - p).dot(&dl[i].cross(&dl[j]));
            // p is outside this face, so the projection can only lie on the face.
            if s > 0.0 {
                let res_triangle = project_triangle(vt[i], vt[j], d, p);
                if mindist < 0.0 || res_triangle.sqr_distance < mindist {
                    mindist = res_triangle.sqr_distance;
                    res.encode = encode_face(res_triangle.encode, i, j);
                    res.parameterization[i] = res_triangle.parameterization[0];
                    res.parameterization[j] = res_triangle.parameterization[1];
                    res.parameterization[NEXTI[j]] = 0.0;
                    res.parameterization[3] = res_triangle.parameterization[2];
                }
            }
        }

        if mindist < 0.0 {
            mindist = 0.0;
            res.encode = 15;
            res.parameterization[0] = triple(&(c - p), &(b - p), &(d - p)) / vl;
            res.parameterization[1] = triple(&(a - p), &(c - p), &(d - p)) / vl;
            res.parameterization[2] = triple(&(b - p), &(a - p), &(d - p)) / vl;
            res.parameterization[3] =
                1.0 - (res.parameterization[0] + res.parameterization[1] + res.parameterization[2]);
        }

        res.sqr_distance = mindist;
    } else if !ng {
        res = project_triangle(a, b, c, p);
        res.parameterization[3] = 0.0;
    }
    res
}

/// Projects the origin onto the segment `a`-`b`.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
pub fn project_line_origin(a: &Vec3s, b: &Vec3s) -> ProjectResult {
    let mut res = ProjectResult::default();

    let d = b - a;
    let l = d.norm_squared();

    if l > 0.0 {
        let t = -a.dot(&d);
        res.parameterization[1] = if t >= l {
            1.0
        } else if t <= 0.0 {
            0.0
        } else {
            t / l
        };
        res.parameterization[0] = 1.0 - res.parameterization[1];
        if t >= l {
            res.sqr_distance = b.norm_squared();
            res.encode = 2;
        } else if t <= 0.0 {
            res.sqr_distance = a.norm_squared();
            res.encode = 1;
        } else {
            res.sqr_distance = (a + d * res.parameterization[1]).norm_squared();
            res.encode = 3;
        }
    }

    res
}

/// Projects the origin onto the triangle `a`-`b`-`c`.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
pub fn project_triangle_origin(a: &Vec3s, b: &Vec3s, c: &Vec3s) -> ProjectResult {
    let mut res = ProjectResult::default();

    let vt = [a, b, c];
    let dl = [a - b, b - c, c - a];
    let n = dl[0].cross(&dl[1]);
    let l = n.norm_squared();

    if l > 0.0 {
        let mut mindist = -1.0;
        for i in 0..3 {
            // The origin is outside this edge, so the projection can only lie on the edge.
            if vt[i].dot(&dl[i].cross(&n)) > 0.0 {
                let j = NEXTI[i];
                let res_line = project_line_origin(vt[i], vt[j]);

                if mindist < 0.0 || res_line.sqr_distance < mindist {
                    mindist = res_line.sqr_distance;
                    res.encode = encode_edge(res_line.encode, i, j);
                    res.parameterization[i] = res_line.parameterization[0];
                    res.parameterization[j] = res_line.parameterization[1];
                    res.parameterization[NEXTI[j]] = 0.0;
                }
            }
        }

        if mindist < 0.0 {
            let d = a.dot(&n);
            let s = l.sqrt();
            let o_to_project = n * (d / l);
            mindist = o_to_project.norm_squared();
            res.encode = 7;
            res.parameterization[0] = dl[1].cross(&(b - o_to_project)).norm() / s;
            res.parameterization[1] = dl[2].cross(&(c - o_to_project)).norm() / s;
            res.parameterization[2] = 1.0 - res.parameterization[0] - res.parameterization[1];
        }

        res.sqr_distance = mindist;
    }

    res
}

/// Projects the origin onto the tetrahedron `a`-`b`-`c`-`d`, like [`project_tetrahedra`].
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
pub fn project_tetrahedra_origin(a: &Vec3s, b: &Vec3s, c: &Vec3s, d: &Vec3s) -> ProjectResult {
    let mut res = ProjectResult::default();

    let vt = [a, b, c, d];
    let dl = [a - d, b - d, c - d];
    let vl = triple(&dl[0], &dl[1], &dl[2]);
    let ng = (vl * a.dot(&(b - c).cross(&(a - b)))) <= 0.0;
    if ng && vl.abs() > 0.0 {
        let mut mindist = -1.0;

        for i in 0..3 {
            let j = NEXTI[i];
            let s = vl * d.dot(&dl[i].cross(&dl[j]));
            if s > 0.0 {
                let res_triangle = project_triangle_origin(vt[i], vt[j], d);
                if mindist < 0.0 || res_triangle.sqr_distance < mindist {
                    mindist = res_triangle.sqr_distance;
                    res.encode = encode_face(res_triangle.encode, i, j);
                    res.parameterization[i] = res_triangle.parameterization[0];
                    res.parameterization[j] = res_triangle.parameterization[1];
                    res.parameterization[NEXTI[j]] = 0.0;
                    res.parameterization[3] = res_triangle.parameterization[2];
                }
            }
        }

        if mindist < 0.0 {
            mindist = 0.0;
            res.encode = 15;
            res.parameterization[0] = triple(c, b, d) / vl;
            res.parameterization[1] = triple(a, c, d) / vl;
            res.parameterization[2] = triple(b, a, d) / vl;
            res.parameterization[3] =
                1.0 - (res.parameterization[0] + res.parameterization[1] + res.parameterization[2]);
        }

        res.sqr_distance = mindist;
    } else if !ng {
        res = project_triangle_origin(a, b, c);
        res.parameterization[3] = 0.0;
    }
    res
}

/// Maps the vertex bits of edge `(i, j)` to the bits of the triangle.
const fn encode_edge(edge: u32, i: usize, j: usize) -> u32 {
    (if edge & 1 != 0 { 1 << i } else { 0 }) + (if edge & 2 != 0 { 1 << j } else { 0 })
}

/// Maps the vertex bits of face `(i, j, d)` to the bits of the tetrahedron `(a, b, c, d)`.
const fn encode_face(face: u32, i: usize, j: usize) -> u32 {
    encode_edge(face, i, j) + (if face & 4 != 0 { 8 } else { 0 })
}

/// Closest points between the segments `p + t a` and `q + u b`, with `t, u` in `[0, 1]`.
///
/// Returns `(vec, x, y)`: `x` on the first segment, `y` on the second, and `vec` an
/// unnormalised direction from `x` towards `y`. For parallel segments and a point closest to an
/// interior point, `vec` is the component orthogonal to the segment, not `y - x`.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "the names of the standard closest-point formulation"
)]
pub fn seg_points(p: &Vec3s, a: &Vec3s, q: &Vec3s, b: &Vec3s) -> (Vec3s, Vec3s, Vec3s) {
    let mut t_vec = q - p;
    let a_dot_a = a.dot(a);
    let b_dot_b = b.dot(b);
    let a_dot_b = a.dot(b);
    let a_dot_t = a.dot(&t_vec);
    let b_dot_t = b.dot(&t_vec);

    // t: point on ray p,a closest to ray q,b, clamped to the segment.
    let denom = a_dot_a * b_dot_b - a_dot_b * a_dot_b;

    let mut t = (a_dot_t * b_dot_b - b_dot_t * a_dot_b) / denom;

    if t < 0.0 || t.is_nan() {
        t = 0.0;
    } else if t > 1.0 {
        t = 1.0;
    }

    // u: point on ray q,b closest to the point at t. Off the segment, clamp u and recompute t.
    let u = (t * a_dot_b - b_dot_t) / b_dot_b;

    let (vec, x, y);
    if u <= 0.0 || u.is_nan() {
        y = *q;

        t = a_dot_t / a_dot_a;

        if t <= 0.0 || t.is_nan() {
            x = *p;
            vec = q - p;
        } else if t >= 1.0 {
            x = p + a;
            vec = q - x;
        } else {
            x = p + a * t;
            let tmp = t_vec.cross(a);
            vec = a.cross(&tmp);
        }
    } else if u >= 1.0 {
        y = q + b;

        t = (a_dot_b + a_dot_t) / a_dot_a;

        if t <= 0.0 || t.is_nan() {
            x = *p;
            vec = y - p;
        } else if t >= 1.0 {
            x = p + a;
            vec = y - x;
        } else {
            x = p + a * t;
            t_vec = y - p;
            let tmp = t_vec.cross(a);
            vec = a.cross(&tmp);
        }
    } else {
        y = q + b * u;

        if t <= 0.0 || t.is_nan() {
            x = *p;
            let tmp = t_vec.cross(b);
            vec = b.cross(&tmp);
        } else if t >= 1.0 {
            x = p + a;
            t_vec = q - x;
            let tmp = t_vec.cross(b);
            vec = b.cross(&tmp);
        } else {
            x = p + a * t;
            let n = a.cross(b);
            vec = if n.dot(&t_vec) < 0.0 { n * -1.0 } else { n };
        }
    }
    (vec, x, y)
}

/// Squared distance between triangles `s` and `t`, with the closest points `(p, q)` on each.
///
/// Returns 0 when the triangles overlap; `p` and `q` are then some pair of points on the
/// triangles, not a point of their intersection.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
pub fn sqr_tri_distance(s: &[Vec3s; 3], t: &[Vec3s; 3]) -> (f64, Vec3s, Vec3s) {
    let sv = [s[1] - s[0], s[2] - s[1], s[0] - s[2]];
    let tv = [t[1] - t[0], t[2] - t[1], t[0] - t[2]];

    // For each edge pair, the vector between the closest points of the edges defines a slab.
    // If the off-edge vertex of each triangle is outside the slab, the closest points of the
    // edges are the closest points of the triangles.
    let mut p = Vec3s::zeros();
    let mut q = Vec3s::zeros();
    let mut min_p = Vec3s::zeros();
    let mut min_q = Vec3s::zeros();
    let mut shown_disjoint = false;

    let mut mindd = (s[0] - t[0]).norm_squared() + 1.0;

    for i in 0..3 {
        for j in 0..3 {
            let vec;
            (vec, p, q) = seg_points(&s[i], &sv[i], &t[j], &tv[j]);

            let v = q - p;
            let dd = v.dot(&v);

            if dd <= mindd {
                min_p = p;
                min_q = q;
                mindd = dd;

                let mut a = (s[(i + 2) % 3] - p).dot(&vec);
                let mut b = (t[(j + 2) % 3] - q).dot(&vec);

                if a <= 0.0 && b >= 0.0 {
                    return (dd, p, q);
                }

                let along = v.dot(&vec);

                if a < 0.0 {
                    a = 0.0;
                }
                if b > 0.0 {
                    b = 0.0;
                }
                if (along - a + b) > 0.0 {
                    shown_disjoint = true;
                }
            }
        }
    }

    // No edge pair holds the closest points: a vertex is closest to the other's face, the
    // triangles overlap, an edge is parallel to the other face, or a triangle is degenerate.
    if let Some((dd, on_s, vertex)) = vertex_face(s, &sv, t, &mut shown_disjoint) {
        return (dd, on_s, vertex);
    }
    if let Some((dd, on_t, vertex)) = vertex_face(t, &tv, s, &mut shown_disjoint) {
        return (dd, vertex, on_t);
    }

    // Shown disjoint without a vertex-face pair: an edge is parallel to a face or a triangle is
    // degenerate, so the closest edge points stand. Otherwise the triangles overlap.
    if shown_disjoint {
        (mindd, min_p, min_q)
    } else {
        (0.0, p, q)
    }
}

/// Vertex-face step of [`sqr_tri_distance`]: if the plane of `s` separates the triangles and
/// the vertex of `t` nearest to it projects into `s`, returns `(dd, point on s, vertex of t)`.
fn vertex_face(
    s: &[Vec3s; 3],
    sv: &[Vec3s; 3],
    t: &[Vec3s; 3],
    shown_disjoint: &mut bool,
) -> Option<(f64, Vec3s, Vec3s)> {
    let sn = sv[0].cross(&sv[1]);
    let snl = sn.dot(&sn);

    if snl <= 1e-15 {
        return None;
    }

    let tp = [
        (s[0] - t[0]).dot(&sn),
        (s[0] - t[1]).dot(&sn),
        (s[0] - t[2]).dot(&sn),
    ];

    let point = if tp[0] > 0.0 && tp[1] > 0.0 && tp[2] > 0.0 {
        let mut point = usize::from(tp[0] >= tp[1]);
        if tp[2] < tp[point] {
            point = 2;
        }
        point
    } else if tp[0] < 0.0 && tp[1] < 0.0 && tp[2] < 0.0 {
        let mut point = usize::from(tp[0] <= tp[1]);
        if tp[2] > tp[point] {
            point = 2;
        }
        point
    } else {
        return None;
    };

    *shown_disjoint = true;

    if (t[point] - s[0]).dot(&sn.cross(&sv[0])) > 0.0
        && (t[point] - s[1]).dot(&sn.cross(&sv[1])) > 0.0
        && (t[point] - s[2]).dot(&sn.cross(&sv[2])) > 0.0
    {
        let on_s = t[point] + sn * (tp[point] / snl);
        return Some(((on_s - t[point]).norm_squared(), on_s, t[point]));
    }
    None
}

/// [`sqr_tri_distance`] with `t` moved by rotation `r` and translation `tl`.
#[must_use]
pub fn sqr_tri_distance_rt(
    s: &[Vec3s; 3],
    t: &[Vec3s; 3],
    r: &Matrix3s,
    tl: &Vec3s,
) -> (f64, Vec3s, Vec3s) {
    let t_transformed = [r * t[0] + tl, r * t[1] + tl, r * t[2] + tl];
    sqr_tri_distance(s, &t_transformed)
}

/// [`sqr_tri_distance`] with `t` moved by `tf`.
#[must_use]
pub fn sqr_tri_distance_tf(
    s: &[Vec3s; 3],
    t: &[Vec3s; 3],
    tf: &Transform3s,
) -> (f64, Vec3s, Vec3s) {
    let t_transformed = [
        tf.transform(&t[0]),
        tf.transform(&t[1]),
        tf.transform(&t[2]),
    ];
    sqr_tri_distance(s, &t_transformed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> Vec3s {
        Vec3s::new(x, y, z)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    fn check(res: &ProjectResult, encode: u32, sqr_distance: f64, param: &[f64]) {
        assert_eq!(res.encode, encode, "{res:?}");
        assert!(close(res.sqr_distance, sqr_distance), "{res:?}");
        for (k, w) in param.iter().enumerate() {
            assert!(close(res.parameterization[k], *w), "{res:?}");
        }
    }

    #[test]
    fn triangle_plane() {
        let (n, t) =
            build_triangle_plane(&v(0.0, 0.0, 2.0), &v(1.0, 0.0, 2.0), &v(0.0, 1.0, 2.0)).unwrap();
        assert_eq!(n, v(0.0, 0.0, 1.0));
        assert!(close(t, 2.0));
        let p = v(1.0, 2.0, 3.0);
        assert!(build_triangle_plane(&p, &p, &v(2.0, 4.0, 6.0)).is_none());
    }

    // Cases and expected values from the reference library's own unit tests.
    #[test]
    fn line() {
        let (a, b) = (v(0.0, 0.0, 0.0), v(2.0, 0.0, 0.0));
        for (p, encode, d, param) in [
            (v(1.0, 0.0, 0.0), 3, 0.0, [0.5, 0.5]),
            (v(-1.0, 0.0, 0.0), 1, 1.0, [1.0, 0.0]),
            (v(3.0, 0.0, 0.0), 2, 1.0, [0.0, 1.0]),
        ] {
            check(&project_line(&a, &b, &p), encode, d, &param);
            check(&project_line_origin(&(a - p), &(b - p)), encode, d, &param);
        }
        assert_eq!(project_line(&a, &a, &b), ProjectResult::default());
        assert_eq!(project_line_origin(&b, &b), ProjectResult::default());
    }

    #[test]
    fn triangle() {
        let (a, b, c) = (v(0.0, 0.0, 1.0), v(0.0, 1.0, 0.0), v(1.0, 0.0, 0.0));
        let third = 1.0 / 3.0;
        for (p, encode, d, param) in [
            (v(1.0, 1.0, 1.0), 7, 4.0 / 3.0, [third, third, third]),
            (v(0.0, 0.0, 1.5), 1, 0.25, [1.0, 0.0, 0.0]),
            (v(1.5, 0.0, 0.0), 4, 0.25, [0.0, 0.0, 1.0]),
            (v(0.0, 1.5, 0.0), 2, 0.25, [0.0, 1.0, 0.0]),
            (v(1.0, 1.0, 0.0), 6, 0.5, [0.0, 0.5, 0.5]),
            (v(1.0, 0.0, 1.0), 5, 0.5, [0.5, 0.0, 0.5]),
            (v(0.0, 1.0, 1.0), 3, 0.5, [0.5, 0.5, 0.0]),
        ] {
            check(&project_triangle(&a, &b, &c, &p), encode, d, &param);
            check(
                &project_triangle_origin(&(a - p), &(b - p), &(c - p)),
                encode,
                d,
                &param,
            );
        }
        let collinear = b * 2.0 - a;
        assert_eq!(
            project_triangle(&a, &b, &collinear, &c),
            ProjectResult::default()
        );
        assert_eq!(
            project_triangle_origin(&a, &b, &collinear),
            ProjectResult::default()
        );
    }

    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "vertex and point names of the geometry"
    )]
    fn tetrahedron() {
        let (a, b, c, d) = (
            v(0.0, 0.0, 1.0),
            v(0.0, 1.0, 0.0),
            v(1.0, 0.0, 0.0),
            v(1.0, 1.0, 1.0),
        );
        let t = 1.0 / 3.0;
        for (p, encode, dist, param) in [
            (v(0.5, 0.5, 0.5), 15, 0.0, [0.25, 0.25, 0.25, 0.25]),
            (v(0.0, 0.0, 0.0), 7, t, [t, t, t, 0.0]),
            (v(0.0, 1.0, 1.0), 11, t, [t, t, 0.0, t]),
            (v(1.0, 1.0, 0.0), 14, t, [0.0, t, t, t]),
            (v(1.0, 0.0, 1.0), 13, t, [t, 0.0, t, t]),
            (v(1.5, 1.5, 1.5), 8, 0.75, [0.0, 0.0, 0.0, 1.0]),
            (v(1.5, -0.5, -0.5), 4, 0.75, [0.0, 0.0, 1.0, 0.0]),
            (v(-0.5, -0.5, 1.5), 1, 0.75, [1.0, 0.0, 0.0, 0.0]),
            (v(-0.5, 1.5, -0.5), 2, 0.75, [0.0, 1.0, 0.0, 0.0]),
            (v(0.5, -0.5, 0.5), 5, 0.25, [0.5, 0.0, 0.5, 0.0]),
            (v(0.5, 1.5, 0.5), 10, 0.25, [0.0, 0.5, 0.0, 0.5]),
            (v(1.5, 0.5, 0.5), 12, 0.25, [0.0, 0.0, 0.5, 0.5]),
            (v(-0.5, 0.5, 0.5), 3, 0.25, [0.5, 0.5, 0.0, 0.0]),
            (v(0.5, 0.5, 1.5), 9, 0.25, [0.5, 0.0, 0.0, 0.5]),
            (v(0.5, 0.5, -0.5), 6, 0.25, [0.0, 0.5, 0.5, 0.0]),
        ] {
            check(
                &project_tetrahedra(&a, &b, &c, &d, &p),
                encode,
                dist,
                &param,
            );
            let o = project_tetrahedra_origin(&(a - p), &(b - p), &(c - p), &(d - p));
            check(&o, encode, dist, &param);
        }
        // A flat tetrahedron projects nothing.
        let flat = a + b - c;
        let p = v(1.0, 1.0, 1.0);
        assert_eq!(
            project_tetrahedra(&a, &b, &c, &flat, &p),
            ProjectResult::default()
        );
        let o = project_tetrahedra_origin(&(a - p), &(b - p), &(c - p), &(flat - p));
        assert_eq!(o, ProjectResult::default());
        // p beyond face abc, away from d: only abc is considered.
        let p = v(0.5, 0.5, 0.5);
        let res = project_tetrahedra(&a, &b, &c, &(p * 2.0 - d), &d);
        check(&res, 7, 4.0 / 3.0, &[t, t, t, 0.0]);
    }

    #[test]
    fn segments() {
        let z = Vec3s::zeros();
        // Skew segments with interior closest points: vec along a x b.
        let (vec, x, y) = seg_points(&z, &v(2.0, 0.0, 0.0), &v(1.0, -1.0, 1.0), &v(0.0, 2.0, 0.0));
        assert_eq!((x, y), (v(1.0, 0.0, 0.0), v(1.0, 0.0, 1.0)));
        assert_eq!(vec, v(0.0, 0.0, 4.0));
        // Parallel and overlapping: denom 0 makes t NaN; q is then projected onto p,a.
        let (vec, x, y) = seg_points(&z, &v(2.0, 0.0, 0.0), &v(1.0, 1.0, 0.0), &v(2.0, 0.0, 0.0));
        assert_eq!((x, y), (v(1.0, 0.0, 0.0), v(1.0, 1.0, 0.0)));
        assert!(close(vec.normalize().dot(&v(0.0, 1.0, 0.0)), 1.0));
        // End points closest.
        let (vec, x, y) = seg_points(&z, &v(1.0, 0.0, 0.0), &v(2.0, 1.0, 0.0), &v(1.0, 1.0, 0.0));
        assert_eq!((x, y), (v(1.0, 0.0, 0.0), v(2.0, 1.0, 0.0)));
        assert_eq!(vec, y - x);
        // Both segments are points.
        let (_, x, y) = seg_points(&z, &z, &v(0.0, 3.0, 0.0), &z);
        assert_eq!((x, y), (z, v(0.0, 3.0, 0.0)));
    }

    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "vertex and point names of the geometry"
    )]
    fn triangles() {
        let s = [v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(0.0, 1.0, 0.0)];
        // Vertex above the face, then with the roles swapped.
        let t = [v(0.25, 0.25, 0.3), v(0.3, 0.2, 1.0), v(0.2, 0.3, 1.0)];
        let (d, p, q) = sqr_tri_distance(&s, &t);
        assert!(close(d, 0.09));
        assert_eq!((p, q), (v(0.25, 0.25, 0.0), t[0]));
        let (d, p, q) = sqr_tri_distance(&t, &s);
        assert!(close(d, 0.09));
        assert_eq!((p, q), (t[0], v(0.25, 0.25, 0.0)));
        // Parallel planes, overlapping in projection.
        let t = [v(0.5, 0.5, 1.0), v(1.5, 0.5, 1.0), v(0.5, 1.5, 1.0)];
        assert!(close(sqr_tri_distance(&s, &t).0, 1.0));
        // Coplanar and apart.
        let t = [v(2.0, 0.0, 0.0), v(3.0, 0.0, 0.0), v(2.0, 1.0, 0.0)];
        let (d, p, q) = sqr_tri_distance(&s, &t);
        assert!(close(d, 1.0));
        assert_eq!((p, q), (v(1.0, 0.0, 0.0), v(2.0, 0.0, 0.0)));
        // Crossing.
        let t = [v(0.2, 0.2, -1.0), v(0.2, 0.2, 1.0), v(1.0, 1.0, 0.0)];
        assert!(close(sqr_tri_distance(&s, &t).0, 0.0));
        // Touching at a vertex.
        let t = [v(0.0, 0.0, 0.0), v(-1.0, 0.0, 0.0), v(0.0, 0.0, -1.0)];
        assert!(close(sqr_tri_distance(&s, &t).0, 0.0));
        // Degenerate: a point above the face.
        let t = [v(0.3, 0.3, 2.0); 3];
        let (d, p, q) = sqr_tri_distance(&s, &t);
        assert!(close(d, 4.0));
        assert_eq!((p, q), (v(0.3, 0.3, 0.0), t[0]));
    }

    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "vertex and point names of the geometry"
    )]
    fn transformed_triangles() {
        let s = [v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(0.0, 1.0, 0.0)];
        // t rotated 90 deg about z, with its first vertex 0.5 m above s and the others higher.
        let t = [v(0.0, 0.0, 0.0), v(1.0, 0.0, 1.0), v(0.0, 1.0, 1.0)];
        let r = Matrix3s::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        let tl = v(0.2, 0.2, 0.5);
        let (d, p, q) = sqr_tri_distance_rt(&s, &t, &r, &tl);
        assert!(close(d, 0.25));
        assert_eq!((p, q), (v(0.2, 0.2, 0.0), tl));
        assert_eq!(
            sqr_tri_distance_tf(&s, &t, &Transform3s::new(r, tl)),
            (d, p, q)
        );
    }
}
