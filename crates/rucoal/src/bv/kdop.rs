//! Discrete oriented polytope with `N / 2` fixed slab directions (`N` = 16, 18 or 24).
//!
//! The first three directions are the coordinate axes; the others are the
//! diagonals `x + y, x + z, y + z, x - y, x - z` (16), plus `y - z` (18), plus
//! `x + y - z, x + z - y, y + z - x` (24).

use std::ops::{Add, AddAssign};

use super::aabb::{Aabb, ConvertBv, enclosing_aabb};
use super::obb::Obb;
use crate::collision::CollisionRequest;
use crate::math::{Transform3s, Vec3s};

/// Polytope bounded by `N / 2` slabs: `dist[i]` is the lower bound along
/// direction `i`, `dist[i + N / 2]` the upper bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kdop<const N: usize> {
    dist: [f64; N],
}

/// 16-DOP: 8 slab directions.
pub type Kdop16 = Kdop<16>;
/// 18-DOP: 9 slab directions.
pub type Kdop18 = Kdop<18>;
/// 24-DOP: 12 slab directions.
pub type Kdop24 = Kdop<24>;

/// `(a, b)` ordered.
fn minmax(a: f64, b: f64) -> (f64, f64) {
    if a > b { (b, a) } else { (a, b) }
}

/// Widens `[minv, maxv]` to contain `p`.
fn minmax_update(p: f64, minv: &mut f64, maxv: &mut f64) {
    if p > *maxv {
        *maxv = p;
    }
    if p < *minv {
        *minv = p;
    }
}

/// Projections of `p` on the diagonal directions; a `Kdop<N>` uses the first `(N - 6) / 2`.
fn get_distances(p: &Vec3s) -> [f64; 9] {
    [
        p[0] + p[1],
        p[0] + p[2],
        p[1] + p[2],
        p[0] - p[1],
        p[0] - p[2],
        p[1] - p[2],
        p[0] + p[1] - p[2],
        p[0] + p[2] - p[1],
        p[1] + p[2] - p[0],
    ]
}

impl<const N: usize> Default for Kdop<N> {
    /// Empty polytope: lower bounds `f64::MAX`, upper bounds `-f64::MAX`.
    fn default() -> Self {
        const { assert!(N == 16 || N == 18 || N == 24, "N must be 16, 18 or 24") };
        Self {
            dist: std::array::from_fn(|i| if i < N / 2 { f64::MAX } else { -f64::MAX }),
        }
    }
}

impl<const N: usize> Kdop<N> {
    const H: usize = N / 2;
    const P: usize = (N - 6) / 2;

    /// Empty polytope; see [`Kdop::default`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Zero-size polytope at `v`.
    #[must_use]
    pub fn from_point(v: &Vec3s) -> Self {
        let mut res = Self::default();
        for i in 0..3 {
            res.dist[i] = v[i];
            res.dist[Self::H + i] = v[i];
        }
        let d = get_distances(v);
        for i in 0..Self::P {
            res.dist[3 + i] = d[i];
            res.dist[3 + i + Self::H] = d[i];
        }
        res
    }

    /// Smallest polytope containing `a` and `b`.
    #[must_use]
    pub fn from_points(a: &Vec3s, b: &Vec3s) -> Self {
        let mut res = Self::default();
        for i in 0..3 {
            (res.dist[i], res.dist[i + Self::H]) = minmax(a[i], b[i]);
        }
        let (ad, bd) = (get_distances(a), get_distances(b));
        for i in 0..Self::P {
            (res.dist[3 + i], res.dist[3 + i + Self::H]) = minmax(ad[i], bd[i]);
        }
        res
    }

    /// True if every slab pair overlaps.
    #[must_use]
    #[expect(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "NaN compares like the reference"
    )]
    pub fn overlap(&self, other: &Self) -> bool {
        (0..Self::H).all(|i| !(self.dist[i] > other.dist[i + Self::H]))
            && (0..Self::H).all(|i| !(self.dist[i + Self::H] < other.dist[i]))
    }

    /// True unless some slab gap exceeds the break distance plus the security
    /// margin of `request`.
    ///
    /// When disjoint, writes the squared smallest gap into `sqr_dist_lower_bound`;
    /// when overlapping, writes the smaller of the two smallest (signed) gaps
    /// unsquared, as the reference does.
    pub fn overlap_with_request(
        &self,
        other: &Self,
        request: &CollisionRequest,
        sqr_dist_lower_bound: &mut f64,
    ) -> bool {
        let break_distance = request.break_distance + request.security_margin;
        let min_gap = |lo: &[f64; N], hi: &[f64; N]| {
            (0..Self::H)
                .map(|i| lo[i] - hi[i + Self::H])
                .reduce(|m, x| if x < m { x } else { m })
                .unwrap_or(f64::INFINITY)
        };
        let a = min_gap(&self.dist, &other.dist);
        if a > break_distance {
            *sqr_dist_lower_bound = a * a;
            return false;
        }
        let b = min_gap(&other.dist, &self.dist);
        if b > break_distance {
            *sqr_dist_lower_bound = b * b;
            return false;
        }
        *sqr_dist_lower_bound = if b < a { b } else { a };
        true
    }

    /// True if `p` lies within every slab.
    #[must_use]
    pub fn inside(&self, p: &Vec3s) -> bool {
        if (0..3).any(|i| p[i] < self.dist[i]) || (0..3).any(|i| p[i] > self.dist[Self::H + i]) {
            return false;
        }
        let d = get_distances(p);
        !((0..Self::P).any(|i| d[i] < self.dist[3 + i])
            || (0..Self::P).any(|i| d[i] > self.dist[3 + i + Self::H]))
    }

    /// Not implemented for polytopes: always 0, and `pq` is left unchanged.
    #[must_use]
    pub fn distance(&self, _other: &Self, _pq: Option<(&mut Vec3s, &mut Vec3s)>) -> f64 {
        0.0
    }

    /// Squared diagonal of the axis-aligned slabs.
    #[must_use]
    pub fn size(&self) -> f64 {
        self.width() * self.width() + self.height() * self.height() + self.depth() * self.depth()
    }

    /// Centre of the axis-aligned slabs.
    #[must_use]
    pub fn center(&self) -> Vec3s {
        Vec3s::from_fn(|i, _| self.dist[i] + self.dist[Self::H + i]) / 2.0
    }

    /// Extent along x.
    #[must_use]
    pub fn width(&self) -> f64 {
        self.dist[Self::H] - self.dist[0]
    }

    /// Extent along y.
    #[must_use]
    pub fn height(&self) -> f64 {
        self.dist[Self::H + 1] - self.dist[1]
    }

    /// Extent along z.
    #[must_use]
    pub fn depth(&self) -> f64 {
        self.dist[Self::H + 2] - self.dist[2]
    }

    /// Volume of the axis-aligned slabs.
    #[must_use]
    pub fn volume(&self) -> f64 {
        self.width() * self.height() * self.depth()
    }

    /// Bound `i`: lower bounds first, then upper bounds.
    #[must_use]
    pub const fn dist(&self, i: usize) -> f64 {
        self.dist[i]
    }

    /// Mutable bound `i`.
    pub const fn dist_mut(&mut self, i: usize) -> &mut f64 {
        &mut self.dist[i]
    }
}

impl<const N: usize> AddAssign<Vec3s> for Kdop<N> {
    /// Widens the slabs to contain `p`.
    fn add_assign(&mut self, p: Vec3s) {
        let h = Self::H;
        for i in 0..3 {
            let (lo, hi) = self.dist.split_at_mut(h);
            minmax_update(p[i], &mut lo[i], &mut hi[i]);
        }
        let pd = get_distances(&p);
        for i in 0..Self::P {
            let (lo, hi) = self.dist.split_at_mut(h);
            minmax_update(pd[i], &mut lo[3 + i], &mut hi[3 + i]);
        }
    }
}

impl<const N: usize> AddAssign for Kdop<N> {
    /// Widens the slabs to contain `other`.
    #[expect(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "NaN compares like the reference"
    )]
    fn add_assign(&mut self, other: Self) {
        let h = Self::H;
        for i in 0..h {
            if !(self.dist[i] < other.dist[i]) {
                self.dist[i] = other.dist[i];
            }
            if !(other.dist[i + h] < self.dist[i + h]) {
                self.dist[i + h] = other.dist[i + h];
            }
        }
    }
}

impl<const N: usize> Add for Kdop<N> {
    type Output = Self;
    /// Smallest polytope containing both.
    fn add(mut self, other: Self) -> Self {
        self += other;
        self
    }
}

/// `bv` moved by `t`.
#[must_use]
pub fn translate<const N: usize>(bv: &Kdop<N>, t: &Vec3s) -> Kdop<N> {
    let h = N / 2;
    let mut res = *bv;
    for i in 0..3 {
        res.dist[i] += t[i];
        res.dist[h + i] += t[i];
    }
    let d = get_distances(t);
    for i in 0..(N - 6) / 2 {
        res.dist[3 + i] += d[i];
        res.dist[3 + i + h] += d[i];
    }
    res
}

impl<const N: usize> Kdop<N> {
    fn extents(&self) -> Vec3s {
        Vec3s::new(self.width(), self.height(), self.depth())
    }
}

impl<const N: usize> ConvertBv<Aabb> for Kdop<N> {
    /// Box around the circumscribed sphere of the axis-aligned slabs, moved by `tf`.
    fn convert_bv(&self, tf: &Transform3s) -> Aabb {
        enclosing_aabb(&self.center(), &self.extents(), Some(tf))
    }

    fn convert_bv_local(&self) -> Aabb {
        enclosing_aabb(&self.center(), &self.extents(), None)
    }
}

impl<const N: usize> ConvertBv<Obb> for Kdop<N> {
    /// The box of [`ConvertBv<Aabb>`], moved by `tf`.
    fn convert_bv(&self, tf: &Transform3s) -> Obb {
        let aabb: Aabb = self.convert_bv_local();
        aabb.convert_bv(tf)
    }

    fn convert_bv_local(&self) -> Obb {
        let aabb: Aabb = self.convert_bv_local();
        aabb.convert_bv_local()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bv::obb::tests::v;

    #[test]
    fn construct_and_measure() {
        let e = Kdop16::default();
        assert_eq!((e.dist(0), e.dist(8)), (f64::MAX, -f64::MAX));
        let a = Kdop18::from_points(&v(0.0, 0.0, 0.0), &v(1.0, 2.0, 3.0));
        assert_eq!((a.width(), a.height(), a.depth()), (1.0, 2.0, 3.0));
        assert_eq!((a.volume(), a.size()), (6.0, 14.0));
        assert_eq!(a.center(), v(0.5, 1.0, 1.5));
        // y - z ranges over {0, -1}.
        assert_eq!((a.dist(8), a.dist(17)), (-1.0, 0.0));
        let p = Kdop24::from_point(&v(1.0, 2.0, 3.0));
        assert_eq!((p.dist(9), p.dist(21)), (0.0, 0.0));
        assert_eq!(p.dist(11), 4.0);
        let mut m = Kdop16::new();
        *m.dist_mut(0) = 1.0;
        assert_eq!(m.dist(0), 1.0);
    }

    #[test]
    fn inside_cuts_corners() {
        // The cube [0, 1]^3 as a 24-DOP: the diagonal slabs cut no corner.
        let mut cube = Kdop24::new();
        for x in [0.0, 1.0] {
            for y in [0.0, 1.0] {
                for z in [0.0, 1.0] {
                    cube += v(x, y, z);
                }
            }
        }
        assert!(cube.inside(&v(1.0, 1.0, 1.0)));
        // A segment's 16-DOP excludes points off the diagonal within the box.
        let seg = Kdop16::from_points(&v(0.0, 0.0, 0.0), &v(1.0, 1.0, 0.0));
        assert!(seg.inside(&v(0.5, 0.5, 0.0)));
        assert!(!seg.inside(&v(1.0, 0.0, 0.0)));
        assert!(!seg.inside(&v(0.5, 0.5, 0.1)));
    }

    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "short names for test geometry"
    )]
    fn overlap_merge_translate() {
        let a = Kdop16::from_points(&v(0.0, 0.0, 0.0), &v(1.0, 1.0, 0.0));
        let b = translate(&a, &v(0.6, -0.6, 0.0));
        // Boxes overlap but x - y slabs [0, 0] and [1.2, 1.2] do not.
        assert!(!a.overlap(&b));
        let mut sqr = 0.0;
        let request = CollisionRequest::default();
        // With a request only a gap along every slab at once separates them.
        assert!(a.overlap_with_request(&b, &request, &mut sqr));
        let far = translate(&a, &v(20.0, 10.0, 1.0));
        assert!(!a.overlap_with_request(&far, &request, &mut sqr));
        assert!((sqr - 1.0).abs() < 1e-12);
        let c = translate(&a, &v(0.5, 0.5, 0.0));
        assert!(a.overlap(&c));
        assert!(a.overlap_with_request(&c, &request, &mut sqr));
        assert!((sqr + 3.0).abs() < 1e-12);
        let m = a + b;
        assert!(m.inside(&v(0.6, -0.6, 0.0)) && m.inside(&v(0.0, 0.0, 0.0)));
        let mut n = a;
        n += b;
        assert_eq!(n, m);
        assert_eq!(a.distance(&b, None), 0.0);
        let x: Aabb = a.convert_bv_local();
        assert!((x.width() - 2f64.sqrt()).abs() < 1e-12);
        let o: Obb = a.convert_bv(&Transform3s::identity());
        assert!((o.to - v(0.5, 0.5, 0.0)).norm() < 1e-15);
    }
}
