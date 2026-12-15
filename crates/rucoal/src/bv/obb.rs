//! Oriented bounding box, with the separating axis tests and the point-set
//! fitting helpers shared with the swept-sphere rectangle.

use std::ops::{Add, AddAssign};

use nalgebra::Vector4;

use super::aabb::{Aabb, ConvertBv, enclosing_aabb, positive_squared_norm};
use crate::collision::CollisionRequest;
use crate::math::tools::eigen;
use crate::math::{Matrix3s, Transform3s, Vec3s};

/// Box with orthonormal axes, centre and half extents.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Obb {
    /// Orientation; column `i` is axis `i`.
    pub axes: Matrix3s,
    /// Centre.
    pub to: Vec3s,
    /// Half extents along the axes.
    pub extent: Vec3s,
}

impl Default for Obb {
    /// All zero, axes included.
    fn default() -> Self {
        Self {
            axes: Matrix3s::zeros(),
            to: Vec3s::zeros(),
            extent: Vec3s::zeros(),
        }
    }
}

impl Obb {
    /// True if `p` lies inside or on the box.
    #[must_use]
    pub fn contain(&self, p: &Vec3s) -> bool {
        let local_p = p - self.to;
        (0..3).all(|i| {
            let proj = local_p.dot(&self.axes.column(i));
            !(proj > self.extent[i] || proj < -self.extent[i])
        })
    }

    /// True if the boxes overlap, by the separating axis test.
    #[must_use]
    pub fn overlap(&self, other: &Self) -> bool {
        let t = self.axes.transpose() * (other.to - self.to);
        let r = self.axes.transpose() * other.axes;
        !obb_disjoint(&r, &t, &self.extent, &other.extent)
    }

    /// True unless a separating axis keeps the boxes, inflated by the security
    /// margin of `request`, farther apart than its break distance.
    ///
    /// Writes a lower bound of the squared distance into `sqr_dist_lower_bound`.
    pub fn overlap_with_request(
        &self,
        other: &Self,
        request: &CollisionRequest,
        sqr_dist_lower_bound: &mut f64,
    ) -> bool {
        let t = self.axes.transpose() * (other.to - self.to);
        let r = self.axes.transpose() * other.axes;
        !obb_disjoint_and_lower_bound_distance(
            &r,
            &t,
            &self.extent,
            &other.extent,
            request,
            sqr_dist_lower_bound,
        )
    }

    /// Not implemented for boxes: always 0, and `pq` is left unchanged.
    #[must_use]
    pub fn distance(&self, _other: &Self, _pq: Option<(&mut Vec3s, &mut Vec3s)>) -> f64 {
        0.0
    }

    /// Squared norm of the half extents.
    #[must_use]
    pub fn size(&self) -> f64 {
        self.extent.norm_squared()
    }

    /// Centre.
    #[must_use]
    pub const fn center(&self) -> &Vec3s {
        &self.to
    }

    /// Full extent along the first axis.
    #[must_use]
    pub fn width(&self) -> f64 {
        2.0 * self.extent[0]
    }

    /// Full extent along the second axis.
    #[must_use]
    pub fn height(&self) -> f64 {
        2.0 * self.extent[1]
    }

    /// Full extent along the third axis.
    #[must_use]
    pub fn depth(&self) -> f64 {
        2.0 * self.extent[2]
    }

    /// Volume in cubic metres.
    #[must_use]
    pub fn volume(&self) -> f64 {
        self.width() * self.height() * self.depth()
    }
}

impl AddAssign<Vec3s> for Obb {
    /// Merges with a zero-size box at `p` with the same axes.
    fn add_assign(&mut self, p: Vec3s) {
        let bvp = Self {
            axes: self.axes,
            to: p,
            extent: Vec3s::zeros(),
        };
        *self += bvp;
    }
}

impl AddAssign for Obb {
    /// Replaces the box by `self + other`.
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Add for Obb {
    type Output = Self;
    /// Box enclosing both: fitted to their 16 corners when the centres are far
    /// apart, else with the mean orientation of both.
    fn add(self, other: Self) -> Self {
        let center_diff = self.to - other.to;
        let max_extent = self.extent[0].max(self.extent[1]).max(self.extent[2]);
        let max_extent2 = other.extent[0].max(other.extent[1]).max(other.extent[2]);
        if center_diff.norm() > 2.0 * (max_extent + max_extent2) {
            merge_largedist(&self, &other)
        } else {
            merge_smalldist(&self, &other)
        }
    }
}

/// The eight corners of `b`.
fn compute_vertices(b: &Obb) -> [Vec3s; 8] {
    let ext_axes = b.axes * Matrix3s::from_diagonal(&b.extent);
    [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ]
    .map(|(x, y, z)| b.to + ext_axes * Vec3s::new(x, y, z))
}

/// Covariance matrix (unnormalised) of a point set.
pub(crate) fn covariance(ps: &[Vec3s]) -> Matrix3s {
    let mut s1 = Vec3s::zeros();
    let mut s2 = Matrix3s::zeros();
    for p in ps {
        s1 += p;
        s2[(0, 0)] += p[0] * p[0];
        s2[(1, 1)] += p[1] * p[1];
        s2[(2, 2)] += p[2] * p[2];
        s2[(0, 1)] += p[0] * p[1];
        s2[(0, 2)] += p[0] * p[2];
        s2[(1, 2)] += p[1] * p[2];
    }
    #[expect(clippy::cast_precision_loss, reason = "point counts are small")]
    let n_points = ps.len() as f64;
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

/// Eigenvalues and row-wise eigenvectors of `m`, zeros if the iteration fails.
pub(crate) fn eigen_or_zero(m: &Matrix3s) -> ([f64; 3], [Vec3s; 3]) {
    eigen(m).unwrap_or(([0.0; 3], [Vec3s::zeros(); 3]))
}

/// Indices of the largest and the middle eigenvalue.
pub(crate) fn max_mid(s: &[f64; 3]) -> (usize, usize) {
    let (min, max) = if s[0] > s[1] { (1, 0) } else { (0, 1) };
    if s[2] < s[min] {
        (max, min)
    } else if s[2] > s[max] {
        (2, max)
    } else {
        (max, 2)
    }
}

/// Eigenvector `i` from row-wise eigenvectors.
pub(crate) fn eigen_column(e: &[Vec3s; 3], i: usize) -> Vec3s {
    Vec3s::new(e[0][i], e[1][i], e[2][i])
}

/// Centre and half extents of the box with the given axes around a point set.
pub(crate) fn extent_and_center(ps: &[Vec3s], axes: &Matrix3s) -> (Vec3s, Vec3s) {
    let mut min_coord = Vec3s::repeat(f64::MAX);
    let mut max_coord = Vec3s::repeat(-f64::MAX);
    for p in ps {
        let proj = axes.transpose() * p;
        for j in 0..3 {
            if proj[j] > max_coord[j] {
                max_coord[j] = proj[j];
            }
            if proj[j] < min_coord[j] {
                min_coord[j] = proj[j];
            }
        }
    }
    let center = axes * (max_coord + min_coord) / 2.0;
    let extent = (max_coord - min_coord) / 2.0;
    (center, extent)
}

/// Merge of boxes far apart: first axis along the centre offset, the others
/// from the covariance of the corners projected onto the orthogonal plane.
fn merge_largedist(b1: &Obb, b2: &Obb) -> Obb {
    let mut b = Obb::default();
    let mut vertex = [Vec3s::zeros(); 16];
    vertex[..8].copy_from_slice(&compute_vertices(b1));
    vertex[8..].copy_from_slice(&compute_vertices(b2));
    let axis0 = (b1.to - b2.to).normalize();
    b.axes.set_column(0, &axis0);
    let vertex_proj = vertex.map(|v| v - axis0 * v.dot(&axis0));
    let m = covariance(&vertex_proj);
    let (s, e) = eigen_or_zero(&m);
    let (max, mid) = max_mid(&s);
    b.axes.set_column(1, &eigen_column(&e, max));
    b.axes.set_column(2, &eigen_column(&e, mid));
    let (center, extent) = extent_and_center(&vertex, &b.axes);
    b.to = center;
    b.extent = extent;
    b
}

/// Merge of boxes close together: mean orientation of both, fitted to their corners.
#[expect(
    clippy::manual_midpoint,
    reason = "rounds and overflows like the reference"
)]
fn merge_smalldist(b1: &Obb, b2: &Obb) -> Obb {
    let mut b = Obb {
        to: (b1.to + b2.to) * 0.5,
        ..Obb::default()
    };
    let q0 = Transform3s::from_rotation(b1.axes).quat_rotation();
    let q1 = Transform3s::from_rotation(b2.axes).quat_rotation();
    let c0 = Vector4::new(q0.i, q0.j, q0.k, q0.w);
    let mut c1 = Vector4::new(q1.i, q1.j, q1.k, q1.w);
    if c0.dot(&c1) < 0.0 {
        c1 *= -1.0;
    }
    let c = c0 + c1;
    let n = c.norm_squared();
    let c = if n > 0.0 { c / n.sqrt() } else { c };
    let q =
        nalgebra::UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(c[3], c[0], c[1], c[2]));
    b.axes = *Transform3s::from_quat(&q, Vec3s::zeros()).rotation();
    let mut pmin = Vec3s::repeat(f64::MAX);
    let mut pmax = Vec3s::repeat(-f64::MAX);
    for vertex in compute_vertices(b1).iter().chain(&compute_vertices(b2)) {
        let diff = vertex - b.to;
        for j in 0..3 {
            let dot = diff.dot(&b.axes.column(j));
            // The first corner only sets the maximum, so on near-ties the result
            // depends on the last bit of `dot` and may not enclose every corner.
            if dot > pmax[j] {
                pmax[j] = dot;
            } else if dot < pmin[j] {
                pmin[j] = dot;
            }
        }
    }
    for j in 0..3 {
        b.to += b.axes.column(j) * (0.5 * (pmax[j] + pmin[j]));
        b.extent[j] = 0.5 * (pmax[j] - pmin[j]);
    }
    b
}

/// True if the boxes of half extents `a` and `b` are disjoint, the second at
/// rotation `rb` and translation `t` in the frame of the first.
///
/// Tests the 15 separating axes with absolute rotation entries padded by 1e-6.
#[must_use]
#[expect(clippy::many_single_char_names, reason = "standard SAT notation")]
pub fn obb_disjoint(rb: &Matrix3s, t: &Vec3s, a: &Vec3s, b: &Vec3s) -> bool {
    const REPS: f64 = 1e-6;
    let bf = rb.abs().add_scalar(REPS);
    let r = |i: usize, j: usize| rb[(i, j)];
    let f = |i: usize, j: usize| bf[(i, j)];

    if t[0].abs() > a[0] + bf.row(0).dot(&b.transpose()) {
        return true;
    }
    if rb.column(0).dot(t).abs() > b[0] + bf.column(0).dot(a) {
        return true;
    }
    if t[1].abs() > a[1] + bf.row(1).dot(&b.transpose()) {
        return true;
    }
    if t[2].abs() > a[2] + bf.row(2).dot(&b.transpose()) {
        return true;
    }
    if rb.column(1).dot(t).abs() > b[1] + bf.column(1).dot(a) {
        return true;
    }
    if rb.column(2).dot(t).abs() > b[2] + bf.column(2).dot(a) {
        return true;
    }

    // Edge cross products A_i x B_j.
    let cross_tests: [(f64, f64); 9] = [
        (
            t[2] * r(1, 0) - t[1] * r(2, 0),
            a[1] * f(2, 0) + a[2] * f(1, 0) + b[1] * f(0, 2) + b[2] * f(0, 1),
        ),
        (
            t[2] * r(1, 1) - t[1] * r(2, 1),
            a[1] * f(2, 1) + a[2] * f(1, 1) + b[0] * f(0, 2) + b[2] * f(0, 0),
        ),
        (
            t[2] * r(1, 2) - t[1] * r(2, 2),
            a[1] * f(2, 2) + a[2] * f(1, 2) + b[0] * f(0, 1) + b[1] * f(0, 0),
        ),
        (
            t[0] * r(2, 0) - t[2] * r(0, 0),
            a[0] * f(2, 0) + a[2] * f(0, 0) + b[1] * f(1, 2) + b[2] * f(1, 1),
        ),
        (
            t[0] * r(2, 1) - t[2] * r(0, 1),
            a[0] * f(2, 1) + a[2] * f(0, 1) + b[0] * f(1, 2) + b[2] * f(1, 0),
        ),
        (
            t[0] * r(2, 2) - t[2] * r(0, 2),
            a[0] * f(2, 2) + a[2] * f(0, 2) + b[0] * f(1, 1) + b[1] * f(1, 0),
        ),
        (
            t[1] * r(0, 0) - t[0] * r(1, 0),
            a[0] * f(1, 0) + a[1] * f(0, 0) + b[1] * f(2, 2) + b[2] * f(2, 1),
        ),
        (
            t[1] * r(0, 1) - t[0] * r(1, 1),
            a[0] * f(1, 1) + a[1] * f(0, 1) + b[0] * f(2, 2) + b[2] * f(2, 0),
        ),
        (
            t[1] * r(0, 2) - t[0] * r(1, 2),
            a[0] * f(1, 2) + a[1] * f(0, 2) + b[0] * f(2, 1) + b[1] * f(2, 0),
        ),
    ];
    cross_tests.iter().any(|&(s, bound)| s.abs() > bound)
}

/// Squared distance lower bound from the three face axes of the first box.
fn check_a_axis(t: &Vec3s, a: &Vec3s, b: &Vec3s, bf: &Matrix3s) -> f64 {
    let corner = t.abs() - a - bf * b;
    positive_squared_norm(&corner)
}

/// Squared distance lower bound from the three face axes of the second box.
fn check_b_axis(rb: &Matrix3s, t: &Vec3s, a: &Vec3s, b: &Vec3s, bf: &Matrix3s) -> f64 {
    let mut sum = 0.0;
    for i in 0..3 {
        let s = rb.column(i).dot(t).abs() - bf.column(i).dot(a) - b[i];
        if s > 0.0 {
            sum += s * s;
        }
    }
    sum
}

/// Edge axis `A_ia x B_ib`: true if it separates the boxes beyond the break distance.
#[expect(clippy::too_many_arguments, reason = "mirrors the SAT test inputs")]
fn check_ai_cross_bi(
    (ia, ja, ka): (usize, usize, usize),
    ib: usize,
    rb: &Matrix3s,
    t: &Vec3s,
    a: &Vec3s,
    b: &Vec3s,
    bf: &Matrix3s,
    break_distance2: f64,
    squared_lower_bound_distance: &mut f64,
) -> bool {
    let (jb, kb) = ((ib + 1) % 3, (ib + 2) % 3);
    let sinus2 = 1.0 - bf[(ia, ib)] * bf[(ia, ib)];
    if sinus2 < 1e-6 {
        return false;
    }
    let s = t[ka] * rb[(ja, ib)] - t[ja] * rb[(ka, ib)];
    let diff = s.abs()
        - (a[ja] * bf[(ka, ib)]
            + a[ka] * bf[(ja, ib)]
            + b[jb] * bf[(ia, kb)]
            + b[kb] * bf[(ia, jb)]);
    // The axis has length |sin|, so the gap scales by 1 / sin^2 when squared.
    if diff > 0.0 {
        *squared_lower_bound_distance = diff * diff / sinus2;
        if *squared_lower_bound_distance > break_distance2 {
            return true;
        }
    }
    false
}

/// Like [`obb_disjoint`] for boxes inflated by half the security margin of
/// `request` each, disjoint only if farther apart than its break distance.
///
/// Writes a lower bound of the squared distance into `squared_lower_bound_distance`.
pub fn obb_disjoint_and_lower_bound_distance(
    rb: &Matrix3s,
    t: &Vec3s,
    a: &Vec3s,
    b: &Vec3s,
    request: &CollisionRequest,
    squared_lower_bound_distance: &mut f64,
) -> bool {
    let break_distance2 = request.break_distance * request.break_distance;
    let bf = rb.abs();
    let inflate = |e: &Vec3s| {
        e.add_scalar(request.security_margin / 2.0)
            .map(|x| if x < 0.0 { 0.0 } else { x })
    };
    let a = inflate(a);
    let b = inflate(b);
    *squared_lower_bound_distance = check_a_axis(t, &a, &b, &bf);
    if *squared_lower_bound_distance > break_distance2 {
        return true;
    }
    *squared_lower_bound_distance = check_b_axis(rb, t, &a, &b, &bf);
    if *squared_lower_bound_distance > break_distance2 {
        return true;
    }
    let (mut ja, mut ka) = (1, 2);
    for ia in 0..3 {
        for ib in 0..3 {
            if check_ai_cross_bi(
                (ia, ja, ka),
                ib,
                rb,
                t,
                &a,
                &b,
                &bf,
                break_distance2,
                squared_lower_bound_distance,
            ) {
                return true;
            }
        }
        ja = ka;
        ka = ia;
    }
    false
}

/// Relative rotation and translation of `b2` in the frame of `b1` placed at `(r0, t0)`.
fn relative_pose(r0: &Matrix3s, t0: &Vec3s, b1: &Obb, b2: &Obb) -> (Matrix3s, Vec3s) {
    let t_temp = r0.transpose() * (b2.to - t0) - b1.to;
    let t = b1.axes.transpose() * t_temp;
    let r = b1.axes.transpose() * r0.transpose() * b2.axes;
    (r, t)
}

/// True if `b1` placed at `(r0, t0)` overlaps `b2` placed at the identity.
#[must_use]
pub fn overlap(r0: &Matrix3s, t0: &Vec3s, b1: &Obb, b2: &Obb) -> bool {
    let (r, t) = relative_pose(r0, t0, b1, b2);
    !obb_disjoint(&r, &t, &b1.extent, &b2.extent)
}

/// [`Obb::overlap_with_request`] of `b1` placed at `(r0, t0)` and `b2` at the identity.
pub fn overlap_with_request(
    r0: &Matrix3s,
    t0: &Vec3s,
    b1: &Obb,
    b2: &Obb,
    request: &CollisionRequest,
    sqr_dist_lower_bound: &mut f64,
) -> bool {
    let (r, t) = relative_pose(r0, t0, b1, b2);
    !obb_disjoint_and_lower_bound_distance(
        &r,
        &t,
        &b1.extent,
        &b2.extent,
        request,
        sqr_dist_lower_bound,
    )
}

/// `bv` moved by `t`.
#[must_use]
pub fn translate(bv: &Obb, t: &Vec3s) -> Obb {
    let mut res = *bv;
    res.to += t;
    res
}

impl ConvertBv<Self> for Obb {
    fn convert_bv(&self, tf: &Transform3s) -> Self {
        Self {
            extent: self.extent,
            to: tf.transform(&self.to),
            axes: tf.rotation() * self.axes,
        }
    }

    fn convert_bv_local(&self) -> Self {
        *self
    }
}

impl ConvertBv<Aabb> for Obb {
    /// Box around the circumscribed sphere, moved by `tf`.
    fn convert_bv(&self, tf: &Transform3s) -> Aabb {
        let extents = Vec3s::new(self.width(), self.height(), self.depth());
        enclosing_aabb(self.center(), &extents, Some(tf))
    }

    fn convert_bv_local(&self) -> Aabb {
        let extents = Vec3s::new(self.width(), self.height(), self.depth());
        enclosing_aabb(self.center(), &extents, None)
    }
}

impl ConvertBv<Obb> for Aabb {
    fn convert_bv(&self, tf: &Transform3s) -> Obb {
        Obb {
            to: tf.transform(&self.center()),
            extent: (self.max - self.min) * 0.5,
            axes: *tf.rotation(),
        }
    }

    fn convert_bv_local(&self) -> Obb {
        Obb {
            to: self.center(),
            extent: (self.max - self.min) * 0.5,
            axes: Matrix3s::identity(),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn v(x: f64, y: f64, z: f64) -> Vec3s {
        Vec3s::new(x, y, z)
    }

    pub(crate) fn rot_z(angle_rad: f64) -> Matrix3s {
        let (s, c) = angle_rad.sin_cos();
        Matrix3s::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
    }

    pub(crate) fn obb(axes: Matrix3s, to: Vec3s, extent: Vec3s) -> Obb {
        Obb { axes, to, extent }
    }

    #[test]
    fn measures_and_contain() {
        let b = obb(rot_z(0.5), v(1.0, 0.0, 0.0), v(0.5, 0.25, 1.0));
        assert_eq!((b.width(), b.height(), b.depth()), (1.0, 0.5, 2.0));
        assert_eq!(b.volume(), 1.0);
        assert_eq!(b.size(), 1.3125);
        assert_eq!(*b.center(), v(1.0, 0.0, 0.0));
        assert!(b.contain(&v(1.0, 0.0, 0.9)));
        assert!(b.contain(&(b.to + b.axes.column(0) * 0.49)));
        assert!(!b.contain(&(b.to + b.axes.column(1) * 0.26)));
        assert_eq!(b.distance(&b, None), 0.0);
    }

    #[test]
    fn separating_axes() {
        let a = obb(Matrix3s::identity(), v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0));
        // Rotated 45 deg about z: corner reaches sqrt(2) along x.
        let b = obb(
            rot_z(std::f64::consts::FRAC_PI_4),
            v(2.3, 0.0, 0.0),
            v(1.0, 1.0, 1.0),
        );
        assert!(a.overlap(&b));
        let c = translate(&b, &v(0.2, 0.0, 0.0));
        assert!(!a.overlap(&c));
        let mut sqr = 0.0;
        let request = CollisionRequest::default();
        assert!(!a.overlap_with_request(&c, &request, &mut sqr));
        let gap = 2.5 - 1.0 - std::f64::consts::SQRT_2;
        assert!((sqr - gap * gap).abs() < 1e-12);
        assert!(overlap(&Matrix3s::identity(), &v(0.2, 0.0, 0.0), &a, &c));
        assert!(overlap_with_request(
            &Matrix3s::identity(),
            &v(0.2, 0.0, 0.0),
            &a,
            &c,
            &request,
            &mut sqr
        ));
    }

    #[test]
    fn merge_contains_both() {
        let a = obb(rot_z(0.3), v(0.0, 0.0, 0.0), v(0.5, 0.2, 0.1));
        let near = obb(rot_z(0.5), v(0.3, 0.1, 0.0), v(0.4, 0.3, 0.2));
        let far = obb(rot_z(-0.4), v(5.0, 1.0, 0.5), v(0.4, 0.3, 0.2));
        for other in [near, far] {
            let m = a + other;
            for p in compute_vertices(&a).iter().chain(&compute_vertices(&other)) {
                let local = m.axes.transpose() * (p - m.to);
                assert!((0..3).all(|i| local[i].abs() <= m.extent[i] + 1e-12));
            }
        }
        let mut p = a;
        p += v(2.0, 0.0, 0.0);
        let local = p.axes.transpose() * (v(2.0, 0.0, 0.0) - p.to);
        assert!((0..3).all(|i| local[i].abs() <= p.extent[i] + 1e-12));
    }

    #[test]
    fn conversions() {
        let tf = Transform3s::new(rot_z(0.4), v(1.0, 2.0, 3.0));
        let a = Aabb::from_points(&v(0.0, 0.0, 0.0), &v(2.0, 1.0, 4.0));
        let b: Obb = a.convert_bv(&tf);
        assert_eq!(b.extent, v(1.0, 0.5, 2.0));
        assert_eq!(b.axes, rot_z(0.4));
        assert_eq!(b.to, tf.transform(&v(1.0, 0.5, 2.0)));
        let local: Obb = a.convert_bv_local();
        assert_eq!(local.axes, Matrix3s::identity());
        let c: Obb = b.convert_bv(&tf);
        assert_eq!(c.axes, rot_z(0.4) * rot_z(0.4));
        let d: Aabb = b.convert_bv_local();
        assert!((d.width() - 21f64.sqrt()).abs() < 1e-12);
        assert_eq!(<Obb as ConvertBv<Obb>>::convert_bv_local(&b), b);
    }

    #[test]
    fn covariance_of_symmetric_points() {
        let ps = [
            v(1.0, 0.0, 0.0),
            v(-1.0, 0.0, 0.0),
            v(0.0, 2.0, 0.0),
            v(0.0, -2.0, 0.0),
        ];
        let m = covariance(&ps);
        assert_eq!(m, Matrix3s::from_diagonal(&v(2.0, 8.0, 0.0)));
        let (s, _) = eigen_or_zero(&m);
        assert_eq!(max_mid(&s), (1, 0));
        let (c, e) = extent_and_center(&ps, &Matrix3s::identity());
        assert_eq!((c, e), (v(0.0, 0.0, 0.0), v(1.0, 2.0, 0.0)));
    }
}
