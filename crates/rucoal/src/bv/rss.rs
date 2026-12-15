//! Rectangle swept sphere: the Minkowski sum of a rectangle and a sphere.

use std::f64::consts::PI;
use std::ops::{Add, AddAssign};

use super::aabb::{Aabb, ConvertBv, enclosing_aabb};
use super::obb::{Obb, covariance, eigen_column, eigen_or_zero, max_mid};
use crate::collision::CollisionRequest;
use crate::math::{Matrix3s, Transform3s, Vec3s};

/// Rectangle `[0, length[0]] x [0, length[1]]` in the plane of the first two
/// axes, starting at `tr`, swept by a sphere of radius `radius`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Rss {
    /// Orientation; the third column is the rectangle normal.
    pub axes: Matrix3s,
    /// Origin corner of the rectangle.
    pub tr: Vec3s,
    /// Side lengths of the rectangle.
    pub length: [f64; 2],
    /// Radius of the swept sphere.
    pub radius: f64,
}

impl Default for Rss {
    /// Zero axes, origin and lengths, radius -1.
    fn default() -> Self {
        Self {
            axes: Matrix3s::zeros(),
            tr: Vec3s::zeros(),
            length: [0.0; 2],
            radius: -1.0,
        }
    }
}

/// Optional output of the nearest points.
type NearestPoints<'a> = Option<(&'a mut Vec3s, &'a mut Vec3s)>;

fn clip_to_range(val: &mut f64, a: f64, b: f64) {
    if *val < a {
        *val = a;
    } else if *val > b {
        *val = b;
    }
}

/// Parameters `(t, u)` of the closest points of segments `[0, a]` along `A` and
/// `[0, b]` along `B`.
fn seg_coords(a: f64, b: f64, a_dot_b: f64, a_dot_t: f64, b_dot_t: f64) -> (f64, f64) {
    let denom = 1.0 - a_dot_b * a_dot_b;
    let mut t;
    if denom == 0.0 {
        t = 0.0;
    } else {
        t = (a_dot_t - b_dot_t * a_dot_b) / denom;
        clip_to_range(&mut t, 0.0, a);
    }
    let mut u = t * a_dot_b - b_dot_t;
    if u < 0.0 {
        u = 0.0;
        t = a_dot_t;
        clip_to_range(&mut t, 0.0, a);
    } else if u > b {
        u = b;
        t = u * a_dot_b + a_dot_t;
        clip_to_range(&mut t, 0.0, a);
    }
    (t, u)
}

/// True if the closest point of segment `B` to the edge `A` lies in the
/// Voronoi region of the edge's face.
#[expect(
    clippy::many_single_char_names,
    reason = "keeps the reference variable names"
)]
fn in_voronoi(
    a: f64,
    b: f64,
    anorm_dot_b: f64,
    anorm_dot_t: f64,
    a_dot_b: f64,
    a_dot_t: f64,
    b_dot_t: f64,
) -> bool {
    if anorm_dot_b.abs() < 1e-7 {
        return false;
    }
    let mut u = -anorm_dot_t / anorm_dot_b;
    clip_to_range(&mut u, 0.0, b);
    let mut t = u * a_dot_b + a_dot_t;
    clip_to_range(&mut t, 0.0, a);
    let v = t * a_dot_b - b_dot_t;
    if anorm_dot_b > 0.0 {
        v > u + 1e-7
    } else {
        v < u - 1e-7
    }
}

fn write_points(pq: &mut NearestPoints<'_>, p: Vec3s, q: Vec3s) {
    if let Some((pp, qq)) = pq {
        **pp = p;
        **qq = q;
    }
}

/// Distance between rectangle `a` and rectangle `b`, the latter at rotation
/// `rab` and translation `tab` in the frame of `a`.
///
/// Tests the 16 edge pairs for a closest pair in their Voronoi regions, then
/// falls back to the separating distance along the two normals. With `pq`,
/// writes the nearest points in the frame of `a`.
#[must_use]
#[expect(clippy::too_many_lines, reason = "one case per edge pair")]
#[expect(
    clippy::many_single_char_names,
    reason = "keeps the reference variable names"
)]
#[expect(
    clippy::similar_names,
    reason = "corner and bound names differ by one letter"
)]
pub fn rect_distance(
    rab: &Matrix3s,
    tab: &Vec3s,
    a: &[f64; 2],
    b: &[f64; 2],
    mut pq: NearestPoints<'_>,
) -> f64 {
    let r = |i: usize, j: usize| rab[(i, j)];
    let a0_dot_b0 = r(0, 0);
    let a0_dot_b1 = r(0, 1);
    let a1_dot_b0 = r(1, 0);
    let a1_dot_b1 = r(1, 1);

    let aa0_dot_b0 = a[0] * a0_dot_b0;
    let aa0_dot_b1 = a[0] * a0_dot_b1;
    let aa1_dot_b0 = a[1] * a1_dot_b0;
    let aa1_dot_b1 = a[1] * a1_dot_b1;
    let ba0_dot_b0 = b[0] * a0_dot_b0;
    let ba1_dot_b0 = b[0] * a1_dot_b0;
    let ba0_dot_b1 = b[1] * a0_dot_b1;
    let ba1_dot_b1 = b[1] * a1_dot_b1;

    let tba = rab.transpose() * tab;

    // Vector between the closest points of an edge of B (offset, direction column
    // and parameter u) and of an edge of A (point `sub`).
    let s_from = |b_offset: Vec3s, u_col: usize, u: f64, sub: Vec3s| {
        Vec3s::new(
            tab[0] + b_offset[0] + r(0, u_col) * u - sub[0],
            tab[1] + b_offset[1] + r(1, u_col) * u - sub[1],
            tab[2] + b_offset[2] + r(2, u_col) * u - sub[2],
        )
    };
    let bcol = |j: usize, len: f64| Vec3s::new(r(0, j) * len, r(1, j) * len, r(2, j) * len);

    let all_x = -tba[0];
    let alu_x = all_x + aa1_dot_b0;
    let aul_x = all_x + aa0_dot_b0;
    let auu_x = alu_x + aa0_dot_b0;

    let (la1_lx, la1_ux, ua1_lx, ua1_ux) = if all_x < alu_x {
        (all_x, alu_x, aul_x, auu_x)
    } else {
        (alu_x, all_x, auu_x, aul_x)
    };

    let bll_x = tab[0];
    let blu_x = bll_x + ba0_dot_b1;
    let bul_x = bll_x + ba0_dot_b0;
    let buu_x = blu_x + ba0_dot_b0;

    let (lb1_lx, lb1_ux, ub1_lx, ub1_ux) = if bll_x < blu_x {
        (bll_x, blu_x, bul_x, buu_x)
    } else {
        (blu_x, bll_x, buu_x, bul_x)
    };

    // UA1, UB1
    if ua1_ux > b[0]
        && ub1_ux > a[0]
        && (ua1_lx > b[0]
            || in_voronoi(
                b[1],
                a[1],
                a1_dot_b0,
                aa0_dot_b0 - b[0] - tba[0],
                a1_dot_b1,
                aa0_dot_b1 - tba[1],
                -tab[1] - ba1_dot_b0,
            ))
        && (ub1_lx > a[0]
            || in_voronoi(
                a[1],
                b[1],
                a0_dot_b1,
                tab[0] + ba0_dot_b0 - a[0],
                a1_dot_b1,
                tab[1] + ba1_dot_b0,
                tba[1] - aa0_dot_b1,
            ))
    {
        let (t, u) = seg_coords(
            a[1],
            b[1],
            a1_dot_b1,
            tab[1] + ba1_dot_b0,
            tba[1] - aa0_dot_b1,
        );
        let s = s_from(bcol(0, b[0]), 1, u, Vec3s::new(a[0], t, 0.0));
        let p = Vec3s::new(a[0], t, 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // UA1, LB1
    if ua1_lx < 0.0
        && lb1_ux > a[0]
        && (ua1_ux < 0.0
            || in_voronoi(
                b[1],
                a[1],
                -a1_dot_b0,
                tba[0] - aa0_dot_b0,
                a1_dot_b1,
                aa0_dot_b1 - tba[1],
                -tab[1],
            ))
        && (lb1_lx > a[0]
            || in_voronoi(
                a[1],
                b[1],
                a0_dot_b1,
                tab[0] - a[0],
                a1_dot_b1,
                tab[1],
                tba[1] - aa0_dot_b1,
            ))
    {
        let (t, u) = seg_coords(a[1], b[1], a1_dot_b1, tab[1], tba[1] - aa0_dot_b1);
        let s = s_from(Vec3s::zeros(), 1, u, Vec3s::new(a[0], t, 0.0));
        let p = Vec3s::new(a[0], t, 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // LA1, UB1
    if la1_ux > b[0]
        && ub1_lx < 0.0
        && (la1_lx > b[0]
            || in_voronoi(
                b[1],
                a[1],
                a1_dot_b0,
                -tba[0] - b[0],
                a1_dot_b1,
                -tba[1],
                -tab[1] - ba1_dot_b0,
            ))
        && (ub1_ux < 0.0
            || in_voronoi(
                a[1],
                b[1],
                -a0_dot_b1,
                -tab[0] - ba0_dot_b0,
                a1_dot_b1,
                tab[1] + ba1_dot_b0,
                tba[1],
            ))
    {
        let (t, u) = seg_coords(a[1], b[1], a1_dot_b1, tab[1] + ba1_dot_b0, tba[1]);
        let s = s_from(bcol(0, b[0]), 1, u, Vec3s::new(0.0, t, 0.0));
        let p = Vec3s::new(0.0, t, 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // LA1, LB1
    if la1_lx < 0.0
        && lb1_lx < 0.0
        && (la1_ux < 0.0 || in_voronoi(b[1], a[1], -a1_dot_b0, tba[0], a1_dot_b1, -tba[1], -tab[1]))
        && (lb1_ux < 0.0 || in_voronoi(a[1], b[1], -a0_dot_b1, -tab[0], a1_dot_b1, tab[1], tba[1]))
    {
        let (t, u) = seg_coords(a[1], b[1], a1_dot_b1, tab[1], tba[1]);
        let s = s_from(Vec3s::zeros(), 1, u, Vec3s::new(0.0, t, 0.0));
        let p = Vec3s::new(0.0, t, 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    let all_y = -tba[1];
    let alu_y = all_y + aa1_dot_b1;
    let aul_y = all_y + aa0_dot_b1;
    let auu_y = alu_y + aa0_dot_b1;

    let (la1_ly, la1_uy, ua1_ly, ua1_uy) = if all_y < alu_y {
        (all_y, alu_y, aul_y, auu_y)
    } else {
        (alu_y, all_y, auu_y, aul_y)
    };

    let (lb0_lx, lb0_ux, ub0_lx, ub0_ux) = if bll_x < bul_x {
        (bll_x, bul_x, blu_x, buu_x)
    } else {
        (bul_x, bll_x, buu_x, blu_x)
    };

    // UA1, UB0
    if ua1_uy > b[1]
        && ub0_ux > a[0]
        && (ua1_ly > b[1]
            || in_voronoi(
                b[0],
                a[1],
                a1_dot_b1,
                aa0_dot_b1 - tba[1] - b[1],
                a1_dot_b0,
                aa0_dot_b0 - tba[0],
                -tab[1] - ba1_dot_b1,
            ))
        && (ub0_lx > a[0]
            || in_voronoi(
                a[1],
                b[0],
                a0_dot_b0,
                tab[0] - a[0] + ba0_dot_b1,
                a1_dot_b0,
                tab[1] + ba1_dot_b1,
                tba[0] - aa0_dot_b0,
            ))
    {
        let (t, u) = seg_coords(
            a[1],
            b[0],
            a1_dot_b0,
            tab[1] + ba1_dot_b1,
            tba[0] - aa0_dot_b0,
        );
        let s = s_from(bcol(1, b[1]), 0, u, Vec3s::new(a[0], t, 0.0));
        let p = Vec3s::new(a[0], t, 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // UA1, LB0
    if ua1_ly < 0.0
        && lb0_ux > a[0]
        && (ua1_uy < 0.0
            || in_voronoi(
                b[0],
                a[1],
                -a1_dot_b1,
                tba[1] - aa0_dot_b1,
                a1_dot_b0,
                aa0_dot_b0 - tba[0],
                -tab[1],
            ))
        && (lb0_lx > a[0]
            || in_voronoi(
                a[1],
                b[0],
                a0_dot_b0,
                tab[0] - a[0],
                a1_dot_b0,
                tab[1],
                tba[0] - aa0_dot_b0,
            ))
    {
        let (t, u) = seg_coords(a[1], b[0], a1_dot_b0, tab[1], tba[0] - aa0_dot_b0);
        let s = s_from(Vec3s::zeros(), 0, u, Vec3s::new(a[0], t, 0.0));
        let p = Vec3s::new(a[0], t, 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // LA1, UB0
    if la1_uy > b[1]
        && ub0_lx < 0.0
        && (la1_ly > b[1]
            || in_voronoi(
                b[0],
                a[1],
                a1_dot_b1,
                -tba[1] - b[1],
                a1_dot_b0,
                -tba[0],
                -tab[1] - ba1_dot_b1,
            ))
        && (ub0_ux < 0.0
            || in_voronoi(
                a[1],
                b[0],
                -a0_dot_b0,
                -tab[0] - ba0_dot_b1,
                a1_dot_b0,
                tab[1] + ba1_dot_b1,
                tba[0],
            ))
    {
        let (t, u) = seg_coords(a[1], b[0], a1_dot_b0, tab[1] + ba1_dot_b1, tba[0]);
        let s = s_from(bcol(1, b[1]), 0, u, Vec3s::new(0.0, t, 0.0));
        let p = Vec3s::new(0.0, t, 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // LA1, LB0
    if la1_ly < 0.0
        && lb0_lx < 0.0
        && (la1_uy < 0.0 || in_voronoi(b[0], a[1], -a1_dot_b1, tba[1], a1_dot_b0, -tba[0], -tab[1]))
        && (lb0_ux < 0.0 || in_voronoi(a[1], b[0], -a0_dot_b0, -tab[0], a1_dot_b0, tab[1], tba[0]))
    {
        let (t, u) = seg_coords(a[1], b[0], a1_dot_b0, tab[1], tba[0]);
        let s = s_from(Vec3s::zeros(), 0, u, Vec3s::new(0.0, t, 0.0));
        let p = Vec3s::new(0.0, t, 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    let bll_y = tab[1];
    let blu_y = bll_y + ba1_dot_b1;
    let bul_y = bll_y + ba1_dot_b0;
    let buu_y = blu_y + ba1_dot_b0;

    let (la0_lx, la0_ux, ua0_lx, ua0_ux) = if all_x < aul_x {
        (all_x, aul_x, alu_x, auu_x)
    } else {
        (aul_x, all_x, auu_x, alu_x)
    };

    let (lb1_ly, lb1_uy, ub1_ly, ub1_uy) = if bll_y < blu_y {
        (bll_y, blu_y, bul_y, buu_y)
    } else {
        (blu_y, bll_y, buu_y, bul_y)
    };

    // UA0, UB1
    if ua0_ux > b[0]
        && ub1_uy > a[1]
        && (ua0_lx > b[0]
            || in_voronoi(
                b[1],
                a[0],
                a0_dot_b0,
                aa1_dot_b0 - tba[0] - b[0],
                a0_dot_b1,
                aa1_dot_b1 - tba[1],
                -tab[0] - ba0_dot_b0,
            ))
        && (ub1_ly > a[1]
            || in_voronoi(
                a[0],
                b[1],
                a1_dot_b1,
                tab[1] - a[1] + ba1_dot_b0,
                a0_dot_b1,
                tab[0] + ba0_dot_b0,
                tba[1] - aa1_dot_b1,
            ))
    {
        let (t, u) = seg_coords(
            a[0],
            b[1],
            a0_dot_b1,
            tab[0] + ba0_dot_b0,
            tba[1] - aa1_dot_b1,
        );
        let s = s_from(bcol(0, b[0]), 1, u, Vec3s::new(t, a[1], 0.0));
        let p = Vec3s::new(t, a[1], 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // UA0, LB1
    if ua0_lx < 0.0
        && lb1_uy > a[1]
        && (ua0_ux < 0.0
            || in_voronoi(
                b[1],
                a[0],
                -a0_dot_b0,
                tba[0] - aa1_dot_b0,
                a0_dot_b1,
                aa1_dot_b1 - tba[1],
                -tab[0],
            ))
        && (lb1_ly > a[1]
            || in_voronoi(
                a[0],
                b[1],
                a1_dot_b1,
                tab[1] - a[1],
                a0_dot_b1,
                tab[0],
                tba[1] - aa1_dot_b1,
            ))
    {
        let (t, u) = seg_coords(a[0], b[1], a0_dot_b1, tab[0], tba[1] - aa1_dot_b1);
        let s = s_from(Vec3s::zeros(), 1, u, Vec3s::new(t, a[1], 0.0));
        let p = Vec3s::new(t, a[1], 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // LA0, UB1
    if la0_ux > b[0]
        && ub1_ly < 0.0
        && (la0_lx > b[0]
            || in_voronoi(
                b[1],
                a[0],
                a0_dot_b0,
                -b[0] - tba[0],
                a0_dot_b1,
                -tba[1],
                -ba0_dot_b0 - tab[0],
            ))
        && (ub1_uy < 0.0
            || in_voronoi(
                a[0],
                b[1],
                -a1_dot_b1,
                -tab[1] - ba1_dot_b0,
                a0_dot_b1,
                tab[0] + ba0_dot_b0,
                tba[1],
            ))
    {
        let (t, u) = seg_coords(a[0], b[1], a0_dot_b1, tab[0] + ba0_dot_b0, tba[1]);
        let s = s_from(bcol(0, b[0]), 1, u, Vec3s::new(t, 0.0, 0.0));
        let p = Vec3s::new(t, 0.0, 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // LA0, LB1
    if la0_lx < 0.0
        && lb1_ly < 0.0
        && (la0_ux < 0.0 || in_voronoi(b[1], a[0], -a0_dot_b0, tba[0], a0_dot_b1, -tba[1], -tab[0]))
        && (lb1_uy < 0.0 || in_voronoi(a[0], b[1], -a1_dot_b1, -tab[1], a0_dot_b1, tab[0], tba[1]))
    {
        let (t, u) = seg_coords(a[0], b[1], a0_dot_b1, tab[0], tba[1]);
        let s = s_from(Vec3s::zeros(), 1, u, Vec3s::new(t, 0.0, 0.0));
        let p = Vec3s::new(t, 0.0, 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    let (la0_ly, la0_uy, ua0_ly, ua0_uy) = if all_y < aul_y {
        (all_y, aul_y, alu_y, auu_y)
    } else {
        (aul_y, all_y, auu_y, alu_y)
    };

    let (lb0_ly, lb0_uy, ub0_ly, ub0_uy) = if bll_y < bul_y {
        (bll_y, bul_y, blu_y, buu_y)
    } else {
        (bul_y, bll_y, buu_y, blu_y)
    };

    // UA0, UB0
    if ua0_uy > b[1]
        && ub0_uy > a[1]
        && (ua0_ly > b[1]
            || in_voronoi(
                b[0],
                a[0],
                a0_dot_b1,
                aa1_dot_b1 - tba[1] - b[1],
                a0_dot_b0,
                aa1_dot_b0 - tba[0],
                -tab[0] - ba0_dot_b1,
            ))
        && (ub0_ly > a[1]
            || in_voronoi(
                a[0],
                b[0],
                a1_dot_b0,
                tab[1] - a[1] + ba1_dot_b1,
                a0_dot_b0,
                tab[0] + ba0_dot_b1,
                tba[0] - aa1_dot_b0,
            ))
    {
        let (t, u) = seg_coords(
            a[0],
            b[0],
            a0_dot_b0,
            tab[0] + ba0_dot_b1,
            tba[0] - aa1_dot_b0,
        );
        let s = s_from(bcol(1, b[1]), 0, u, Vec3s::new(t, a[1], 0.0));
        let p = Vec3s::new(t, a[1], 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // UA0, LB0
    if ua0_ly < 0.0
        && lb0_uy > a[1]
        && (ua0_uy < 0.0
            || in_voronoi(
                b[0],
                a[0],
                -a0_dot_b1,
                tba[1] - aa1_dot_b1,
                a0_dot_b0,
                aa1_dot_b0 - tba[0],
                -tab[0],
            ))
        && (lb0_ly > a[1]
            || in_voronoi(
                a[0],
                b[0],
                a1_dot_b0,
                tab[1] - a[1],
                a0_dot_b0,
                tab[0],
                tba[0] - aa1_dot_b0,
            ))
    {
        let (t, u) = seg_coords(a[0], b[0], a0_dot_b0, tab[0], tba[0] - aa1_dot_b0);
        let s = s_from(Vec3s::zeros(), 0, u, Vec3s::new(t, a[1], 0.0));
        let p = Vec3s::new(t, a[1], 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // LA0, UB0
    if la0_uy > b[1]
        && ub0_ly < 0.0
        && (la0_ly > b[1]
            || in_voronoi(
                b[0],
                a[0],
                a0_dot_b1,
                -tba[1] - b[1],
                a0_dot_b0,
                -tba[0],
                -tab[0] - ba0_dot_b1,
            ))
        && (ub0_uy < 0.0
            || in_voronoi(
                a[0],
                b[0],
                -a1_dot_b0,
                -tab[1] - ba1_dot_b1,
                a0_dot_b0,
                tab[0] + ba0_dot_b1,
                tba[0],
            ))
    {
        let (t, u) = seg_coords(a[0], b[0], a0_dot_b0, tab[0] + ba0_dot_b1, tba[0]);
        let s = s_from(bcol(1, b[1]), 0, u, Vec3s::new(t, 0.0, 0.0));
        let p = Vec3s::new(t, 0.0, 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // LA0, LB0
    if la0_ly < 0.0
        && lb0_ly < 0.0
        && (la0_uy < 0.0 || in_voronoi(b[0], a[0], -a0_dot_b1, tba[1], a0_dot_b0, -tba[0], -tab[0]))
        && (lb0_uy < 0.0 || in_voronoi(a[0], b[0], -a1_dot_b0, -tab[1], a0_dot_b0, tab[0], tba[0]))
    {
        let (t, u) = seg_coords(a[0], b[0], a0_dot_b0, tab[0], tba[0]);
        let s = s_from(Vec3s::zeros(), 0, u, Vec3s::new(t, 0.0, 0.0));
        let p = Vec3s::new(t, 0.0, 0.0);
        write_points(&mut pq, p, s + p);
        return s.norm();
    }

    // No edges passed: separation along the normal of A or of B.
    let mut sep1;
    if tab[2] > 0.0 {
        sep1 = tab[2];
        if r(2, 0) < 0.0 {
            sep1 += b[0] * r(2, 0);
        }
        if r(2, 1) < 0.0 {
            sep1 += b[1] * r(2, 1);
        }
    } else {
        sep1 = -tab[2];
        if r(2, 0) > 0.0 {
            sep1 -= b[0] * r(2, 0);
        }
        if r(2, 1) > 0.0 {
            sep1 -= b[1] * r(2, 1);
        }
    }

    let mut sep2;
    if tba[2] < 0.0 {
        sep2 = -tba[2];
        if r(0, 2) < 0.0 {
            sep2 += a[0] * r(0, 2);
        }
        if r(1, 2) < 0.0 {
            sep2 += a[1] * r(1, 2);
        }
    } else {
        sep2 = tba[2];
        if r(0, 2) > 0.0 {
            sep2 -= a[0] * r(0, 2);
        }
        if r(1, 2) > 0.0 {
            sep2 -= a[1] * r(1, 2);
        }
    }

    if sep1 >= sep2 && sep1 >= 0.0 {
        let s = if tab[2] > 0.0 {
            Vec3s::new(0.0, 0.0, sep1)
        } else {
            Vec3s::new(0.0, 0.0, -sep1)
        };
        write_points(&mut pq, Vec3s::zeros(), s);
    }

    if sep2 >= sep1 && sep2 >= 0.0 {
        let q = *tab;
        let sign = if tba[2] < 0.0 { 1.0 } else { -1.0 };
        let p = Vec3s::new(
            sign * r(0, 2) * sep2 + tab[0],
            sign * r(1, 2) * sep2 + tab[1],
            sign * r(2, 2) * sep2 + tab[2],
        );
        write_points(&mut pq, p, q);
    }

    let sep = if sep1 > sep2 { sep1 } else { sep2 };
    if sep > 0.0 { sep } else { 0.0 }
}

impl Rss {
    /// True if `p` lies strictly inside.
    #[must_use]
    pub fn contain(&self, p: &Vec3s) -> bool {
        let local_p = p - self.tr;
        let proj0 = local_p.dot(&self.axes.column(0));
        let proj1 = local_p.dot(&self.axes.column(1));
        let proj2 = local_p.dot(&self.axes.column(2));
        let abs_proj2 = proj2.abs();
        let proj = Vec3s::new(proj0, proj1, proj2);
        let [l0, l1] = self.length;
        let r2 = self.radius * self.radius;
        if proj0 < l0 && proj0 > 0.0 && proj1 < l1 && proj1 > 0.0 {
            abs_proj2 < self.radius
        } else if proj0 < l0 && proj0 > 0.0 && (proj1 < 0.0 || proj1 > l1) {
            let y = if proj1 > 0.0 { l1 } else { 0.0 };
            (proj - Vec3s::new(proj0, y, 0.0)).norm_squared() < r2
        } else if proj1 < l1 && proj1 > 0.0 && (proj0 < 0.0 || proj0 > l0) {
            let x = if proj0 > 0.0 { l0 } else { 0.0 };
            (proj - Vec3s::new(x, proj1, 0.0)).norm_squared() < r2
        } else {
            let x = if proj0 > 0.0 { l0 } else { 0.0 };
            let y = if proj1 > 0.0 { l1 } else { 0.0 };
            (proj - Vec3s::new(x, y, 0.0)).norm_squared() < r2
        }
    }

    /// True if the volumes overlap or touch.
    #[must_use]
    pub fn overlap(&self, other: &Self) -> bool {
        let t = self.axes.transpose() * (other.tr - self.tr);
        let r = self.axes.transpose() * other.axes;
        let dist = rect_distance(&r, &t, &self.length, &other.length, None);
        dist <= self.radius + other.radius
    }

    /// [`Rss::overlap`]; the request is ignored and `sqr_dist_lower_bound` set to NaN.
    pub fn overlap_with_request(
        &self,
        other: &Self,
        _request: &CollisionRequest,
        sqr_dist_lower_bound: &mut f64,
    ) -> bool {
        *sqr_dist_lower_bound = f64::NAN;
        self.overlap(other)
    }

    /// [`Rss::overlap`]; `overlap_part` is left unchanged.
    pub fn overlap_with_part(&self, other: &Self, _overlap_part: &mut Self) -> bool {
        self.overlap(other)
    }

    /// Distance between the volumes, 0 if they overlap.
    ///
    /// With `pq`, writes the nearest points of the rectangles in the frame of
    /// `self`, without the radii.
    #[must_use]
    pub fn distance(&self, other: &Self, pq: NearestPoints<'_>) -> f64 {
        let r = self.axes.transpose() * other.axes;
        let t = self.axes.transpose() * (other.tr - self.tr);
        let dist =
            rect_distance(&r, &t, &self.length, &other.length, pq) - (self.radius + other.radius);
        if dist < 0.0 { 0.0 } else { dist }
    }

    /// Diagonal of the rectangle plus the sphere diameter.
    #[must_use]
    pub fn size(&self) -> f64 {
        (self.length[0] * self.length[0] + self.length[1] * self.length[1]).sqrt()
            + 2.0 * self.radius
    }

    /// Origin corner of the rectangle (not its centre).
    #[must_use]
    pub const fn center(&self) -> &Vec3s {
        &self.tr
    }

    /// Extent along the first axis.
    #[must_use]
    pub fn width(&self) -> f64 {
        self.length[0] + 2.0 * self.radius
    }

    /// Extent along the second axis.
    #[must_use]
    pub fn height(&self) -> f64 {
        self.length[1] + 2.0 * self.radius
    }

    /// Extent along the rectangle normal.
    #[must_use]
    pub fn depth(&self) -> f64 {
        2.0 * self.radius
    }

    /// Volume in cubic metres, counting the sphere once in full (an over-estimate
    /// that omits the half cylinders along the edges).
    #[must_use]
    pub fn volume(&self) -> f64 {
        self.length[0] * self.length[1] * 2.0 * self.radius
            + 4.0 * PI * self.radius * self.radius * self.radius
    }
}

impl AddAssign<Vec3s> for Rss {
    /// Grows the radius or the rectangle so that it reaches `p`.
    ///
    /// Shifts along the normal and along the sides use the world coordinates of
    /// the origin, as the reference implementation does.
    #[expect(
        clippy::manual_midpoint,
        reason = "rounds and overflows like the reference"
    )]
    fn add_assign(&mut self, p: Vec3s) {
        let local_p = p - self.tr;
        let proj0 = local_p.dot(&self.axes.column(0));
        let proj1 = local_p.dot(&self.axes.column(1));
        let proj2 = local_p.dot(&self.axes.column(2));
        let abs_proj2 = proj2.abs();
        let proj = Vec3s::new(proj0, proj1, proj2);
        let shift_z = |tr: &mut Vec3s, radius: f64| {
            if proj2 > 0.0 {
                tr[2] += 0.5 * (abs_proj2 - radius);
            } else {
                tr[2] -= 0.5 * (abs_proj2 - radius);
            }
        };

        if proj0 < self.length[0] && proj0 > 0.0 && proj1 < self.length[1] && proj1 > 0.0 {
            if abs_proj2 >= self.radius {
                self.radius = 0.5 * (self.radius + abs_proj2);
                shift_z(&mut self.tr, self.radius);
            }
        } else if proj0 < self.length[0] && proj0 > 0.0 && (proj1 < 0.0 || proj1 > self.length[1]) {
            let y = if proj1 > 0.0 { self.length[1] } else { 0.0 };
            let new_r_sqr = (proj - Vec3s::new(proj0, y, 0.0)).norm_squared();
            if new_r_sqr >= self.radius * self.radius {
                if abs_proj2 < self.radius {
                    let delta_y =
                        -(self.radius * self.radius - proj2 * proj2).sqrt() + (proj1 - y).abs();
                    self.length[1] += delta_y;
                    if proj1 < 0.0 {
                        self.tr[1] -= delta_y;
                    }
                } else {
                    let delta_y = (proj1 - y).abs();
                    self.length[1] += delta_y;
                    if proj1 < 0.0 {
                        self.tr[1] -= delta_y;
                    }
                    shift_z(&mut self.tr, self.radius);
                }
            }
        } else if proj1 < self.length[1] && proj1 > 0.0 && (proj0 < 0.0 || proj0 > self.length[0]) {
            let x = if proj0 > 0.0 { self.length[0] } else { 0.0 };
            let new_r_sqr = (proj - Vec3s::new(x, proj1, 0.0)).norm_squared();
            if new_r_sqr >= self.radius * self.radius {
                if abs_proj2 < self.radius {
                    let delta_x =
                        -(self.radius * self.radius - proj2 * proj2).sqrt() + (proj0 - x).abs();
                    self.length[0] += delta_x;
                    if proj0 < 0.0 {
                        self.tr[0] -= delta_x;
                    }
                } else {
                    let delta_x = (proj0 - x).abs();
                    self.length[0] += delta_x;
                    if proj0 < 0.0 {
                        self.tr[0] -= delta_x;
                    }
                    shift_z(&mut self.tr, self.radius);
                }
            }
        } else {
            let x = if proj0 > 0.0 { self.length[0] } else { 0.0 };
            let y = if proj1 > 0.0 { self.length[1] } else { 0.0 };
            let new_r_sqr = (proj - Vec3s::new(x, y, 0.0)).norm_squared();
            if new_r_sqr >= self.radius * self.radius {
                let (delta_x, delta_y);
                if abs_proj2 < self.radius {
                    let diag = (new_r_sqr - proj2 * proj2).sqrt();
                    let delta_diag = -(self.radius * self.radius - proj2 * proj2).sqrt() + diag;
                    delta_x = delta_diag / diag * (proj0 - x).abs();
                    delta_y = delta_diag / diag * (proj1 - y).abs();
                } else {
                    delta_x = (proj0 - x).abs();
                    delta_y = (proj1 - y).abs();
                }
                self.length[0] += delta_x;
                self.length[1] += delta_y;
                if proj0 < 0.0 && proj1 < 0.0 {
                    self.tr[0] -= delta_x;
                    self.tr[1] -= delta_y;
                }
                if abs_proj2 >= self.radius {
                    shift_z(&mut self.tr, self.radius);
                }
            }
        }
    }
}

impl AddAssign for Rss {
    /// Replaces the volume by `self + other`.
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

/// The eight corners of the box `[-r, l0 + r] x [-r, l1 + r] x [-r, r]` of `b`.
fn box_corners(b: &Rss) -> [Vec3s; 8] {
    let d0_pos = b.axes.column(0) * (b.length[0] + b.radius);
    let d1_pos = b.axes.column(1) * (b.length[1] + b.radius);
    let d0_neg = b.axes.column(0) * (-b.radius);
    let d1_neg = b.axes.column(1) * (-b.radius);
    let d2_pos = b.axes.column(2) * b.radius;
    let d2_neg = b.axes.column(2) * (-b.radius);
    [
        b.tr + d0_pos + d1_pos + d2_pos,
        b.tr + d0_pos + d1_pos + d2_neg,
        b.tr + d0_pos + d1_neg + d2_pos,
        b.tr + d0_pos + d1_neg + d2_neg,
        b.tr + d0_neg + d1_pos + d2_pos,
        b.tr + d0_neg + d1_pos + d2_neg,
        b.tr + d0_neg + d1_neg + d2_pos,
        b.tr + d0_neg + d1_neg + d2_neg,
    ]
}

impl Add for Rss {
    type Output = Self;
    /// Volume enclosing both, with axes from the covariance of their box corners.
    fn add(self, other: Self) -> Self {
        let mut v = [Vec3s::zeros(); 16];
        v[..8].copy_from_slice(&box_corners(&other));
        v[8..].copy_from_slice(&box_corners(&self));
        let m = covariance(&v);
        let (s, e) = eigen_or_zero(&m);
        let (max, mid) = max_mid(&s);
        let mut bv = Self::default();
        bv.axes.set_column(0, &eigen_column(&e, max));
        bv.axes.set_column(1, &eigen_column(&e, mid));
        bv.axes.set_column(
            2,
            &Vec3s::new(
                e[1][max] * e[2][mid] - e[1][mid] * e[2][max],
                e[0][mid] * e[2][max] - e[0][max] * e[2][mid],
                e[0][max] * e[1][mid] - e[0][mid] * e[1][max],
            ),
        );
        let (tr, length, radius) = radius_origin_rectangle(&v, &bv.axes);
        bv.tr = tr;
        bv.length = length;
        bv.radius = radius;
        bv
    }
}

/// Origin, side lengths and radius of the swept rectangle with the given axes
/// around a point set.
///
/// The radius is half the spread along the third axis; the rectangle grows
/// until every point, corners included, is within the radius.
#[expect(clippy::similar_names, reason = "min/max pairs per axis")]
#[expect(
    clippy::too_many_lines,
    reason = "one pass per growth step, as the reference"
)]
pub(crate) fn radius_origin_rectangle(ps: &[Vec3s], axes: &Matrix3s) -> (Vec3s, [f64; 2], f64) {
    let pts: Vec<[f64; 3]> = ps
        .iter()
        .map(|v| {
            [
                axes.column(0).dot(v),
                axes.column(1).dot(v),
                axes.column(2).dot(v),
            ]
        })
        .collect();
    let half_chord = |radsqr: f64, dz: f64| (radsqr - dz * dz).max(0.0).sqrt();

    let mut minz = pts[0][2];
    let mut maxz = minz;
    for p in &pts[1..] {
        let z = p[2];
        if z < minz {
            minz = z;
        } else if z > maxz {
            maxz = z;
        }
    }
    let r = 0.5 * (maxz - minz);
    let radsqr = r * r;
    #[expect(
        clippy::manual_midpoint,
        reason = "rounds and overflows like the reference"
    )]
    let cz = 0.5 * (maxz + minz);

    // Initial extents along an axis from its extreme points, then grown.
    let grow_axis = |k: usize| {
        let (mut minindex, mut maxindex) = (0, 0);
        let mut mintmp = pts[0][k];
        let mut maxtmp = mintmp;
        for (i, p) in pts.iter().enumerate().skip(1) {
            if p[k] < mintmp {
                minindex = i;
                mintmp = p[k];
            } else if p[k] > maxtmp {
                maxindex = i;
                maxtmp = p[k];
            }
        }
        let mut lo = pts[minindex][k] + half_chord(radsqr, pts[minindex][2] - cz);
        let mut hi = pts[maxindex][k] - half_chord(radsqr, pts[maxindex][2] - cz);
        for p in &pts {
            if p[k] < lo {
                let x = p[k] + half_chord(radsqr, p[2] - cz);
                if x < lo {
                    lo = x;
                }
            } else if p[k] > hi {
                let x = p[k] - half_chord(radsqr, p[2] - cz);
                if x > hi {
                    hi = x;
                }
            }
        }
        (lo, hi)
    };
    let (mut minx, mut maxx) = grow_axis(0);
    let (mut miny, mut maxy) = grow_axis(1);

    // Points beyond a corner: grow both sides along the diagonal.
    let a = 0.5f64.sqrt();
    for p in &pts {
        let dzz = (cz - p[2]) * (cz - p[2]);
        if p[0] > maxx {
            if p[1] > maxy {
                let dx = p[0] - maxx;
                let dy = p[1] - maxy;
                let mut u = dx * a + dy * a;
                let t = (a * u - dx) * (a * u - dx) + (a * u - dy) * (a * u - dy) + dzz;
                u -= (radsqr - t).max(0.0).sqrt();
                if u > 0.0 {
                    maxx += u * a;
                    maxy += u * a;
                }
            } else if p[1] < miny {
                let dx = p[0] - maxx;
                let dy = p[1] - miny;
                let mut u = dx * a - dy * a;
                let t = (a * u - dx) * (a * u - dx) + (-a * u - dy) * (-a * u - dy) + dzz;
                u -= (radsqr - t).max(0.0).sqrt();
                if u > 0.0 {
                    maxx += u * a;
                    miny -= u * a;
                }
            }
        } else if p[0] < minx {
            if p[1] > maxy {
                let dx = p[0] - minx;
                let dy = p[1] - maxy;
                let mut u = dy * a - dx * a;
                let t = (-a * u - dx) * (-a * u - dx) + (a * u - dy) * (a * u - dy) + dzz;
                u -= (radsqr - t).max(0.0).sqrt();
                if u > 0.0 {
                    minx -= u * a;
                    maxy += u * a;
                }
            } else if p[1] < miny {
                let dx = p[0] - minx;
                let dy = p[1] - miny;
                let mut u = -dx * a - dy * a;
                let t = (-a * u - dx) * (-a * u - dx) + (-a * u - dy) * (-a * u - dy) + dzz;
                u -= (radsqr - t).max(0.0).sqrt();
                if u > 0.0 {
                    minx -= u * a;
                    miny -= u * a;
                }
            }
        }
    }
    let origin = axes * Vec3s::new(minx, miny, cz);
    (origin, [(maxx - minx).max(0.0), (maxy - miny).max(0.0)], r)
}

/// Rotation and translation of `b2` placed at `(r0, t0)` in the frame of `b1`
/// placed at `(r0, t0)` applied inversely.
fn relative_pose(r0: &Matrix3s, t0: &Vec3s, b1: &Rss, b2: &Rss) -> (Matrix3s, Vec3s) {
    let t_temp = r0.transpose() * (b2.tr - t0) - b1.tr;
    let t = b1.axes.transpose() * t_temp;
    let r = b1.axes.transpose() * r0.transpose() * b2.axes;
    (r, t)
}

/// True if `b1` placed at `(r0, t0)` overlaps `b2` placed at the identity.
#[must_use]
pub fn overlap(r0: &Matrix3s, t0: &Vec3s, b1: &Rss, b2: &Rss) -> bool {
    let (r, t) = relative_pose(r0, t0, b1, b2);
    let dist = rect_distance(&r, &t, &b1.length, &b2.length, None);
    dist <= b1.radius + b2.radius
}

/// Like [`overlap`] with the volumes inflated by the security margin of
/// `request`; when disjoint, writes the squared gap into `sqr_dist_lower_bound`.
pub fn overlap_with_request(
    r0: &Matrix3s,
    t0: &Vec3s,
    b1: &Rss,
    b2: &Rss,
    request: &CollisionRequest,
    sqr_dist_lower_bound: &mut f64,
) -> bool {
    let (r, t) = relative_pose(r0, t0, b1, b2);
    let dist = rect_distance(&r, &t, &b1.length, &b2.length, None)
        - b1.radius
        - b2.radius
        - request.security_margin;
    if dist <= 0.0 {
        return true;
    }
    *sqr_dist_lower_bound = dist * dist;
    false
}

/// Distance between `b2` placed at `(r0, t0)` and `b1`, 0 if they overlap.
///
/// With `pq`, writes the nearest points of the rectangles in the frame of `b1`.
#[must_use]
pub fn distance(r0: &Matrix3s, t0: &Vec3s, b1: &Rss, b2: &Rss, pq: NearestPoints<'_>) -> f64 {
    let r = b1.axes.transpose() * r0 * b2.axes;
    let t_temp = r0 * b2.tr + t0 - b1.tr;
    let t = b1.axes.transpose() * t_temp;
    let dist = rect_distance(&r, &t, &b1.length, &b2.length, pq) - (b1.radius + b2.radius);
    if dist < 0.0 { 0.0 } else { dist }
}

/// `bv` moved by `t`.
#[must_use]
pub fn translate(bv: &Rss, t: &Vec3s) -> Rss {
    let mut res = *bv;
    res.tr += t;
    res
}

impl ConvertBv<Self> for Rss {
    fn convert_bv(&self, tf: &Transform3s) -> Self {
        Self {
            tr: tf.transform(&self.tr),
            axes: tf.rotation() * self.axes,
            radius: self.radius,
            length: self.length,
        }
    }

    fn convert_bv_local(&self) -> Self {
        *self
    }
}

impl ConvertBv<Obb> for Rss {
    /// Box with the rectangle's half sides plus the radius, centred on the origin
    /// corner (as the reference does, so it may not contain the volume).
    fn convert_bv(&self, tf: &Transform3s) -> Obb {
        Obb {
            extent: self.obb_extent(),
            to: tf.transform(&self.tr),
            axes: tf.rotation() * self.axes,
        }
    }

    fn convert_bv_local(&self) -> Obb {
        Obb {
            extent: self.obb_extent(),
            to: self.tr,
            axes: self.axes,
        }
    }
}

impl Rss {
    fn obb_extent(&self) -> Vec3s {
        Vec3s::new(
            self.length[0] * 0.5 + self.radius,
            self.length[1] * 0.5 + self.radius,
            self.radius,
        )
    }

    fn extents(&self) -> Vec3s {
        Vec3s::new(self.width(), self.height(), self.depth())
    }
}

impl ConvertBv<Aabb> for Rss {
    /// Box around the sphere of diameter `|(width, height, depth)|` at the origin
    /// corner, moved by `tf`.
    fn convert_bv(&self, tf: &Transform3s) -> Aabb {
        enclosing_aabb(self.center(), &self.extents(), Some(tf))
    }

    fn convert_bv_local(&self) -> Aabb {
        enclosing_aabb(self.center(), &self.extents(), None)
    }
}

impl ConvertBv<Rss> for Obb {
    /// Rectangle of the box's first two axes, radius the third half extent.
    fn convert_bv(&self, tf: &Transform3s) -> Rss {
        let radius = self.extent[2];
        Rss {
            tr: tf.transform(&self.to),
            axes: tf.rotation() * self.axes,
            radius,
            length: [
                2.0 * (self.extent[0] - radius),
                2.0 * (self.extent[1] - radius),
            ],
        }
    }

    fn convert_bv_local(&self) -> Rss {
        let radius = self.extent[2];
        Rss {
            tr: self.to,
            axes: self.axes,
            radius,
            length: [
                2.0 * (self.extent[0] - radius),
                2.0 * (self.extent[1] - radius),
            ],
        }
    }
}

impl ConvertBv<Rss> for Aabb {
    /// Rectangle spanning the two longest sides, radius half the shortest; the
    /// first axis is flipped where needed to keep the frame right-handed.
    fn convert_bv(&self, tf: &Transform3s) -> Rss {
        let mut d = [self.width(), self.height(), self.depth()];
        let mut id = [0, 1, 2];
        // Insertion sort, largest first.
        for i in 1..3 {
            for j in (1..=i).rev() {
                if d[j] > d[j - 1] {
                    d.swap(j, j - 1);
                    id.swap(j, j - 1);
                }
            }
        }
        let extent = (self.max - self.min) * 0.5;
        let radius = extent[id[2]];
        let rot = tf.rotation();
        let left_hand = id[0] == (id[1] + 1) % 3;
        let col0 = if left_hand {
            -rot.column(id[0])
        } else {
            rot.column(id[0]).into_owned()
        };
        Rss {
            tr: tf.transform(&self.center()),
            axes: Matrix3s::from_columns(&[
                col0,
                rot.column(id[1]).into_owned(),
                rot.column(id[2]).into_owned(),
            ]),
            radius,
            length: [
                (extent[id[0]] - radius) * 2.0,
                (extent[id[1]] - radius) * 2.0,
            ],
        }
    }

    fn convert_bv_local(&self) -> Rss {
        self.convert_bv(&Transform3s::identity())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bv::obb::tests::{rot_z, v};

    fn rss(axes: Matrix3s, tr: Vec3s, length: [f64; 2], radius: f64) -> Rss {
        Rss {
            axes,
            tr,
            length,
            radius,
        }
    }

    #[test]
    fn measures() {
        let b = rss(Matrix3s::identity(), v(1.0, 2.0, 3.0), [3.0, 4.0], 0.5);
        assert_eq!(b.size(), 6.0);
        assert_eq!((b.width(), b.height(), b.depth()), (4.0, 5.0, 1.0));
        assert!((b.volume() - (12.0 + 0.5 * PI)).abs() < 1e-15);
        assert_eq!(*b.center(), v(1.0, 2.0, 3.0));
        assert_eq!(Rss::default().radius, -1.0);
    }

    #[test]
    fn contain_regions() {
        let b = rss(Matrix3s::identity(), v(0.0, 0.0, 0.0), [2.0, 1.0], 0.5);
        assert!(b.contain(&v(1.0, 0.5, 0.4)));
        assert!(!b.contain(&v(1.0, 0.5, 0.6)));
        assert!(b.contain(&v(1.0, 1.4, 0.0)));
        assert!(!b.contain(&v(1.0, -0.6, 0.0)));
        assert!(b.contain(&v(2.4, 0.5, 0.0)));
        assert!(b.contain(&v(2.3, 1.3, 0.0)));
        assert!(!b.contain(&v(2.4, 1.4, 0.0)));
    }

    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "short names for test geometry"
    )]
    fn parallel_rectangles() {
        let a = rss(Matrix3s::identity(), v(0.0, 0.0, 0.0), [2.0, 1.0], 0.1);
        // Stacked 1 m above: separation along the normal.
        let b = rss(Matrix3s::identity(), v(0.5, 0.2, 1.0), [1.0, 1.0], 0.2);
        let (mut p, mut q) = (Vec3s::zeros(), Vec3s::zeros());
        let d = a.distance(&b, Some((&mut p, &mut q)));
        assert!((d - 0.7).abs() < 1e-15);
        assert_eq!((q - p)[2], 1.0);
        assert!(!a.overlap(&b));
        // Side by side along x: closest edges.
        let c = rss(rot_z(0.3), v(3.0, 0.2, 0.0), [1.0, 1.0], 0.2);
        let d = a.distance(&c, Some((&mut p, &mut q)));
        assert!(d > 0.0 && d < 0.7);
        assert!((d - ((q - p).norm() - 0.3)).abs() < 1e-12);
        assert!((p[0] - 2.0).abs() < 1e-15);
        let e = translate(&c, &v(-0.8, 0.0, 0.0));
        assert!(a.overlap(&e));
        assert_eq!(a.distance(&e, None), 0.0);
        let mut sqr = 0.0;
        assert!(a.overlap_with_request(&e, &CollisionRequest::default(), &mut sqr));
        assert!(sqr.is_nan());
    }

    #[test]
    fn rect_distance_matches_brute_force() {
        // Sample both rectangles densely and compare with the exact distance.
        let cases = [
            (rot_z(0.7), v(1.5, 2.5, 0.3)),
            (rot_z(-2.0), v(-2.5, -0.5, -0.2)),
            (
                Matrix3s::new(1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0) * rot_z(0.4),
                v(0.4, 0.3, 1.2),
            ),
            (
                Matrix3s::new(0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0),
                v(3.0, 0.5, -0.5),
            ),
        ];
        let (la, lb) = ([2.0, 1.0], [1.5, 0.8]);
        let n = 24;
        for (r, t) in cases {
            let (mut p, mut q) = (Vec3s::zeros(), Vec3s::zeros());
            let d = rect_distance(&r, &t, &la, &lb, Some((&mut p, &mut q)));
            let mut best = f64::INFINITY;
            for i in 0..=n {
                for j in 0..=n {
                    let pa = v(
                        la[0] * f64::from(i) / f64::from(n),
                        la[1] * f64::from(j) / f64::from(n),
                        0.0,
                    );
                    for k in 0..=n {
                        for l in 0..=n {
                            let pb = r * v(
                                lb[0] * f64::from(k) / f64::from(n),
                                lb[1] * f64::from(l) / f64::from(n),
                                0.0,
                            ) + t;
                            best = best.min((pa - pb).norm());
                        }
                    }
                }
            }
            assert!(d <= best + 1e-12 && d > best - 0.05, "{d} vs {best}");
            assert!(((q - p).norm() - d).abs() < 1e-12);
        }
    }

    #[test]
    fn placed_overlap_and_distance() {
        let a = rss(Matrix3s::identity(), v(0.0, 0.0, 0.0), [1.0, 1.0], 0.1);
        let r0 = rot_z(0.5);
        let t0 = v(0.0, 0.0, 0.5);
        let d = distance(&r0, &t0, &a, &a, None);
        assert!((d - 0.3).abs() < 1e-12);
        // overlap() places b1, distance() places b2: moving b1 up separates by the same gap.
        assert!(!overlap(&r0, &t0, &a, &a));
        let mut sqr = 0.0;
        let mut request = CollisionRequest::default();
        assert!(!overlap_with_request(&r0, &t0, &a, &a, &request, &mut sqr));
        assert!((sqr - 0.09).abs() < 1e-12);
        request.security_margin = 0.31;
        assert!(overlap_with_request(&r0, &t0, &a, &a, &request, &mut sqr));
    }

    #[test]
    fn merge_contains_points() {
        let a = rss(rot_z(0.2), v(0.0, 0.0, 0.0), [1.0, 0.5], 0.1);
        let b = rss(rot_z(-0.3), v(2.0, 1.0, 0.2), [0.7, 0.4], 0.2);
        let m = a + b;
        for c in box_corners(&a).iter().chain(&box_corners(&b)) {
            let local = m.axes.transpose() * (c - m.tr);
            let dx = (local[0] - local[0].clamp(0.0, m.length[0])).abs();
            let dy = (local[1] - local[1].clamp(0.0, m.length[1])).abs();
            assert!((dx * dx + dy * dy + local[2] * local[2]).sqrt() <= m.radius + 1e-9);
        }
        let mut g = a;
        for p in [
            v(0.5, 0.2, 0.5),
            v(-1.0, 0.1, 0.0),
            v(0.3, 2.0, 0.05),
            v(-1.0, -1.0, 0.3),
        ] {
            g += p;
            assert!(g.radius >= 0.1);
        }
    }

    #[test]
    fn conversions() {
        let tf = Transform3s::new(rot_z(0.4), v(1.0, 2.0, 3.0));
        let a = Aabb::from_points(&v(0.0, 0.0, 0.0), &v(1.0, 3.0, 2.0));
        let r: Rss = a.convert_bv_local();
        // Sides y (3), z (2), x (1): already right-handed.
        assert_eq!(r.radius, 0.5);
        assert_eq!(r.length, [2.0, 1.0]);
        assert_eq!(
            r.axes,
            Matrix3s::new(0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        );
        // Sides x (3), z (2), y (1): y x z = x, so the first axis is flipped.
        let flip: Rss = Aabb::from_points(&v(0.0, 0.0, 0.0), &v(3.0, 1.0, 2.0)).convert_bv_local();
        assert_eq!(
            flip.axes,
            Matrix3s::new(-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0)
        );
        let o: Obb = r.convert_bv_local();
        assert_eq!(o.extent, v(1.5, 1.0, 0.5));
        let back: Rss = o.convert_bv(&tf);
        assert_eq!(back.length, r.length);
        assert_eq!(back.axes, rot_z(0.4) * r.axes);
        let rr: Rss = r.convert_bv(&tf);
        assert_eq!(rr, back);
        let bb: Aabb = r.convert_bv_local();
        assert!((bb.width() - 14f64.sqrt()).abs() < 1e-12);
    }
}
