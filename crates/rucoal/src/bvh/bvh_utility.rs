//! Point-set statistics for fitting bounding volumes to vertices or triangles.
//!
//! Each function takes the vertices `ps`, optionally the vertices of the previous frame
//! `ps2` (fitted too), optionally triangles `ts` indexing the vertices, and optionally the
//! indices of the primitives (triangles if `ts` is given, else vertices) to use.
//! Without indices, all triangles of `ts`, or else all vertices of `ps`, are used.
//!
//! [`bvh_extract`] cuts the part of a mesh inside a box out into a new model.

use super::bv_node::Bv;
use super::bvh_internal::BvhModelType;
use super::bvh_model::BvhModel;
use crate::bv::aabb::{self, Aabb};
use crate::math::{Matrix3s, Transform3s, Triangle, Vec3s};
use crate::narrowphase::gjk_solver::GjkSolver;
use crate::shape::{Box, TriangleP};

/// Indices of the primitives to use: `indices`, or `0..n_all`.
fn primitive_ids(indices: Option<&[usize]>, n_all: usize) -> impl Iterator<Item = usize> + '_ {
    let n = indices.map_or(n_all, <[usize]>::len);
    (0..n).map(move |i| indices.map_or(i, |ids| ids[i]))
}

/// Number of primitives in use.
fn primitive_count(ps: &[Vec3s], ts: Option<&[Triangle]>, indices: Option<&[usize]>) -> usize {
    indices.map_or_else(|| ts.map_or(ps.len(), <[Triangle]>::len), <[usize]>::len)
}

/// Calls `f` on every point in use, in order: per primitive its (up to three) current
/// vertices, then those of the previous frame.
fn for_each_point(
    ps: &[Vec3s],
    ps2: Option<&[Vec3s]>,
    ts: Option<&[Triangle]>,
    indices: Option<&[usize]>,
    mut f: impl FnMut(&Vec3s),
) {
    if let Some(ts) = ts {
        for i in primitive_ids(indices, ts.len()) {
            let t = &ts[i];
            for frame in std::iter::once(ps).chain(ps2) {
                for j in 0..3 {
                    f(&frame[t[j]]);
                }
            }
        }
    } else {
        for i in primitive_ids(indices, ps.len()) {
            for frame in std::iter::once(ps).chain(ps2) {
                f(&frame[i]);
            }
        }
    }
}

/// Unnormalised covariance matrix of the points in use.
#[must_use]
pub fn get_covariance(
    ps: &[Vec3s],
    ps2: Option<&[Vec3s]>,
    ts: Option<&[Triangle]>,
    indices: Option<&[usize]>,
) -> Matrix3s {
    let mut s1 = Vec3s::zeros();
    let mut s2 = Matrix3s::zeros();
    if let Some(ts) = ts {
        // Sums per triangle first, then over triangles.
        let mut add_triangle = |p1: &Vec3s, p2: &Vec3s, p3: &Vec3s| {
            s1[0] += p1[0] + p2[0] + p3[0];
            s1[1] += p1[1] + p2[1] + p3[1];
            s1[2] += p1[2] + p2[2] + p3[2];
            s2[(0, 0)] += p1[0] * p1[0] + p2[0] * p2[0] + p3[0] * p3[0];
            s2[(1, 1)] += p1[1] * p1[1] + p2[1] * p2[1] + p3[1] * p3[1];
            s2[(2, 2)] += p1[2] * p1[2] + p2[2] * p2[2] + p3[2] * p3[2];
            s2[(0, 1)] += p1[0] * p1[1] + p2[0] * p2[1] + p3[0] * p3[1];
            s2[(0, 2)] += p1[0] * p1[2] + p2[0] * p2[2] + p3[0] * p3[2];
            s2[(1, 2)] += p1[1] * p1[2] + p2[1] * p2[2] + p3[1] * p3[2];
        };
        for i in primitive_ids(indices, ts.len()) {
            let t = &ts[i];
            add_triangle(&ps[t[0]], &ps[t[1]], &ps[t[2]]);
            if let Some(ps2) = ps2 {
                add_triangle(&ps2[t[0]], &ps2[t[1]], &ps2[t[2]]);
            }
        }
    } else {
        let mut add_point = |p: &Vec3s| {
            s1 += p;
            s2[(0, 0)] += p[0] * p[0];
            s2[(1, 1)] += p[1] * p[1];
            s2[(2, 2)] += p[2] * p[2];
            s2[(0, 1)] += p[0] * p[1];
            s2[(0, 2)] += p[0] * p[2];
            s2[(1, 2)] += p[1] * p[2];
        };
        for i in primitive_ids(indices, ps.len()) {
            add_point(&ps[i]);
            if let Some(ps2) = ps2 {
                add_point(&ps2[i]);
            }
        }
    }
    let n = primitive_count(ps, ts, indices);
    let n_points = (if ps2.is_some() { 2 } else { 1 }) * (if ts.is_some() { 3 } else { 1 }) * n;
    #[expect(
        clippy::cast_precision_loss,
        reason = "point counts are far below 2^52"
    )]
    let n_points = n_points as f64;
    let mut m = Matrix3s::zeros();
    m[(0, 0)] = s2[(0, 0)] - s1[0] * s1[0] / n_points;
    m[(1, 1)] = s2[(1, 1)] - s1[1] * s1[1] / n_points;
    m[(2, 2)] = s2[(2, 2)] - s1[2] * s1[2] / n_points;
    m[(0, 1)] = s2[(0, 1)] - s1[0] * s1[1] / n_points;
    m[(1, 2)] = s2[(1, 2)] - s1[1] * s1[2] / n_points;
    m[(0, 2)] = s2[(0, 2)] - s1[0] * s1[2] / n_points;
    m[(1, 0)] = m[(0, 1)];
    m[(2, 0)] = m[(0, 2)];
    m[(2, 1)] = m[(1, 2)];
    m
}

/// Origin, side lengths and radius of the swept rectangle with the given axes around the
/// points in use.
///
/// The radius is half the spread along the third axis; the rectangle grows until every
/// point, corners included, is within the radius.
/// With triangles and a previous frame, the previous vertices are projected onto the first
/// axis twice and the second axis, not onto all three, as the reference does.
#[must_use]
#[expect(clippy::similar_names, reason = "min/max pairs per axis")]
#[expect(
    clippy::too_many_lines,
    reason = "the scan, growth and corner passes share the projected points"
)]
pub fn get_radius_and_origin_and_rectangle_size(
    ps: &[Vec3s],
    ps2: Option<&[Vec3s]>,
    ts: Option<&[Triangle]>,
    indices: Option<&[usize]>,
    axes: &Matrix3s,
) -> (Vec3s, [f64; 2], f64) {
    let project = |v: &Vec3s| {
        [
            axes.column(0).dot(v),
            axes.column(1).dot(v),
            axes.column(2).dot(v),
        ]
    };
    let mut pts: Vec<[f64; 3]> = Vec::with_capacity(
        (if ps2.is_some() { 2 } else { 1 })
            * (if ts.is_some() { 3 } else { 1 })
            * primitive_count(ps, ts, indices),
    );
    if let Some(ts) = ts {
        for i in primitive_ids(indices, ts.len()) {
            let t = &ts[i];
            for j in 0..3 {
                pts.push(project(&ps[t[j]]));
            }
            if let Some(ps2) = ps2 {
                for j in 0..3 {
                    let v = &ps2[t[j]];
                    pts.push([
                        axes.column(0).dot(v),
                        axes.column(0).dot(v),
                        axes.column(1).dot(v),
                    ]);
                }
            }
        }
    } else {
        for i in primitive_ids(indices, ps.len()) {
            pts.push(project(&ps[i]));
            if let Some(ps2) = ps2 {
                pts.push(project(&ps2[i]));
            }
        }
    }
    let half_chord = |radsqr: f64, dz: f64| (radsqr - dz * dz).max(0.0).sqrt();

    // The independent scans per axis share one pass over the points, as do the two growths.
    let mut minz = pts[0][2];
    let mut maxz = minz;
    let (mut minindex, mut maxindex) = ([0; 2], [0; 2]);
    let (mut mintmp, mut maxtmp) = ([pts[0][0], pts[0][1]], [pts[0][0], pts[0][1]]);
    for (i, p) in pts.iter().enumerate().skip(1) {
        let z = p[2];
        if z < minz {
            minz = z;
        } else if z > maxz {
            maxz = z;
        }
        for k in 0..2 {
            if p[k] < mintmp[k] {
                minindex[k] = i;
                mintmp[k] = p[k];
            } else if p[k] > maxtmp[k] {
                maxindex[k] = i;
                maxtmp[k] = p[k];
            }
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
    let mut lo = [0.0; 2];
    let mut hi = [0.0; 2];
    for k in 0..2 {
        let (pmin, pmax) = (&pts[minindex[k]], &pts[maxindex[k]]);
        lo[k] = pmin[k] + half_chord(radsqr, pmin[2] - cz);
        hi[k] = pmax[k] - half_chord(radsqr, pmax[2] - cz);
    }
    for p in &pts {
        for k in 0..2 {
            if p[k] < lo[k] {
                let x = p[k] + half_chord(radsqr, p[2] - cz);
                if x < lo[k] {
                    lo[k] = x;
                }
            } else if p[k] > hi[k] {
                let x = p[k] - half_chord(radsqr, p[2] - cz);
                if x > hi[k] {
                    hi[k] = x;
                }
            }
        }
    }
    let [mut minx, mut miny] = lo;
    let [mut maxx, mut maxy] = hi;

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

/// Centre and half extents of the box with the given axes around the points in use.
#[must_use]
pub fn get_extent_and_center(
    ps: &[Vec3s],
    ps2: Option<&[Vec3s]>,
    ts: Option<&[Triangle]>,
    indices: Option<&[usize]>,
    axes: &Matrix3s,
) -> (Vec3s, Vec3s) {
    let mut min_coord = Vec3s::repeat(f64::MAX);
    let mut max_coord = Vec3s::repeat(-f64::MAX);
    for_each_point(ps, ps2, ts, indices, |p| {
        let proj = axes.transpose() * p;
        for j in 0..3 {
            if proj[j] > max_coord[j] {
                max_coord[j] = proj[j];
            }
            if proj[j] < min_coord[j] {
                min_coord[j] = proj[j];
            }
        }
    });
    // The two variants halve before or after rotating back, as the reference does.
    let center = if ts.is_some() {
        axes * ((max_coord + min_coord) / 2.0)
    } else {
        axes * (max_coord + min_coord) / 2.0
    };
    (center, (max_coord - min_coord) / 2.0)
}

/// Centre and radius of the circumcircle of the triangle `a`, `b`, `c`.
#[must_use]
pub fn circum_circle_computation(a: &Vec3s, b: &Vec3s, c: &Vec3s) -> (Vec3s, f64) {
    let e1 = a - c;
    let e2 = b - c;
    let e1_len2 = e1.norm_squared();
    let e2_len2 = e2.norm_squared();
    let e3 = e1.cross(&e2);
    let e3_len2 = e3.norm_squared();
    let radius = e1_len2 * e2_len2 * (e1 - e2).norm_squared() / e3_len2;
    let radius = radius.sqrt() * 0.5;
    let center = (e2 * e1_len2 - e1 * e2_len2).cross(&e3) * (0.5 * 1.0 / e3_len2) + c;
    (center, radius)
}

/// Largest distance from `query` to a point in use.
#[must_use]
pub fn maximum_distance(
    ps: &[Vec3s],
    ps2: Option<&[Vec3s]>,
    ts: Option<&[Triangle]>,
    indices: Option<&[usize]>,
    query: &Vec3s,
) -> f64 {
    let mut max_d = 0.0;
    for_each_point(ps, ps2, ts, indices, |p| {
        let d = (p - query).norm_squared();
        if d > max_d {
            max_d = d;
        }
    });
    max_d.sqrt()
}

/// Model of the triangles of `model`, posed at `pose`, that touch `aabb`, with only the
/// vertices they use, in their original order.
///
/// A triangle is kept if a vertex is kept by an earlier triangle, a rotated vertex lies in
/// `aabb` moved by minus the pose translation, or GJK finds it within its tolerance of the
/// box of `aabb`. `None` if `model` is not a triangle mesh, nothing is kept, or building
/// the new model fails.
#[must_use]
pub fn bvh_extract<BV: Bv>(
    model: &BvhModel<BV>,
    pose: &Transform3s,
    aabb: &Aabb,
) -> Option<BvhModel<BV>> {
    let base = &model.base;
    if base.model_type() != BvhModelType::Triangles {
        return None;
    }
    let q = pose.rotation();
    let moved = aabb::translate(aabb, &-pose.translation());
    let bx = Box::from_side(&(aabb.max - aabb.min));
    let box_pose = pose.inverse_times(&Transform3s::from_translation(aabb.center()));
    let mut gjk = GjkSolver::default();
    let precision = gjk.get_distance_precision(false);

    let vertices = base.vertices();
    let mut keep_vertex = vec![false; vertices.len()];
    let mut kept = Vec::new();
    for t in base.triangles() {
        let ids = [t[0], t[1], t[2]];
        let mut keep = ids.iter().any(|&i| keep_vertex[i]);
        if !keep {
            keep = ids.iter().any(|&i| moved.contain(&(q * vertices[i])));
            let tri = TriangleP::new(vertices[ids[0]], vertices[ids[1]], vertices[ids[2]]);
            let identity = Transform3s::identity();
            let touches = gjk
                .shape_distance((&bx).into(), &box_pose, (&tri).into(), &identity, false)
                .is_ok_and(|d| d.distance <= precision);
            keep |= touches;
        }
        if keep {
            for i in ids {
                keep_vertex[i] = true;
            }
            kept.push(*t);
        }
    }
    if kept.is_empty() {
        return None;
    }

    let mut new_index = vec![0; vertices.len()];
    let mut new_vertices = Vec::new();
    for (i, v) in vertices.iter().enumerate().filter(|&(i, _)| keep_vertex[i]) {
        new_index[i] = new_vertices.len();
        new_vertices.push(*v);
    }
    let triangles: Vec<Triangle> = kept
        .iter()
        .map(|t| Triangle::new(new_index[t[0]], new_index[t[1]], new_index[t[2]]))
        .collect();
    let mut extracted = BvhModel::new();
    extracted
        .begin_model(triangles.len(), new_vertices.len())
        .ok()?;
    extracted
        .base
        .add_sub_model(&new_vertices, &triangles)
        .ok()?;
    extracted.end_model().ok()?;
    Some(extracted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> Vec3s {
        Vec3s::new(x, y, z)
    }

    #[test]
    fn covariance_of_symmetric_points() {
        let ps = [
            v(1.0, 0.0, 0.0),
            v(-1.0, 0.0, 0.0),
            v(0.0, 2.0, 0.0),
            v(0.0, -2.0, 0.0),
        ];
        let m = get_covariance(&ps, None, None, None);
        assert_eq!(m, Matrix3s::from_diagonal(&v(2.0, 8.0, 0.0)));
        let (c, e) = get_extent_and_center(&ps, None, None, None, &Matrix3s::identity());
        assert_eq!((c, e), (v(0.0, 0.0, 0.0), v(1.0, 2.0, 0.0)));
    }

    #[test]
    fn triangles_and_indices_select_points() {
        let ps = [
            v(0.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0),
            v(0.0, 1.0, 0.0),
            v(5.0, 5.0, 5.0),
        ];
        let ts = [Triangle::new(0, 1, 2), Triangle::new(1, 2, 3)];
        let ids = [0];
        let all = get_covariance(&ps[..3], None, None, None);
        assert_eq!(get_covariance(&ps, None, Some(&ts), Some(&ids)), all);
        let shifted: Vec<Vec3s> = ps.iter().map(|p| p + v(0.0, 0.0, 1.0)).collect();
        let (c, e) = get_extent_and_center(
            &ps,
            Some(&shifted),
            Some(&ts),
            Some(&ids),
            &Matrix3s::identity(),
        );
        assert_eq!((c, e), (v(0.5, 0.5, 0.5), v(0.5, 0.5, 0.5)));
        let far = maximum_distance(&ps, None, Some(&ts), None, &Vec3s::zeros());
        assert_eq!(far, 75f64.sqrt());
        let ids = [3, 0];
        assert_eq!(
            maximum_distance(&ps, None, None, Some(&ids), &v(1.0, 0.0, 0.0)),
            66f64.sqrt()
        );
    }

    #[test]
    fn circumcircle_of_right_triangle() {
        let (c, r) =
            circum_circle_computation(&v(2.0, 0.0, 0.0), &v(0.0, 2.0, 0.0), &v(0.0, 0.0, 0.0));
        assert!((c - v(1.0, 1.0, 0.0)).norm() < 1e-15);
        assert!((r - 2f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn swept_rectangle_encloses_points() {
        let ps = [
            v(0.0, 0.0, -0.1),
            v(2.0, 0.0, 0.1),
            v(2.0, 1.0, 0.0),
            v(0.0, 1.0, 0.0),
        ];
        let (origin, l, r) =
            get_radius_and_origin_and_rectangle_size(&ps, None, None, None, &Matrix3s::identity());
        assert!((r - 0.1).abs() < 1e-15);
        for p in &ps {
            let local = p - origin;
            let q = v(local[0].clamp(0.0, l[0]), local[1].clamp(0.0, l[1]), 0.0);
            assert!((local - q).norm() <= r + 1e-12);
        }
    }
}
