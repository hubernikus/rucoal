//! Axis-aligned bounding box, and the conversion trait shared by all bounding volumes.

use std::ops::{Add, AddAssign};

use crate::broadphase::BoundingVolume;
use crate::collision::CollisionRequest;
use crate::math::{Matrix3s, Transform3s, Vec3s};
use crate::shape::{Halfspace, Plane};

/// Element-wise minimum, taking `a` unless `b < a` (NaN keeps `a`).
pub(crate) fn cwise_min(a: &Vec3s, b: &Vec3s) -> Vec3s {
    a.zip_map(b, |x, y| if y < x { y } else { x })
}

/// Element-wise maximum, taking `a` unless `a < b` (NaN keeps `a`).
pub(crate) fn cwise_max(a: &Vec3s, b: &Vec3s) -> Vec3s {
    a.zip_map(b, |x, y| if x < y { y } else { x })
}

/// Squared norm of the positive part of `v`.
pub(crate) fn positive_squared_norm(v: &Vec3s) -> f64 {
    v.map(|x| if x < 0.0 { 0.0 } else { x }).norm_squared()
}

/// Converts a bounding volume into another type that encloses it.
pub trait ConvertBv<T> {
    /// Bounding volume of type `T` enclosing `self` moved by `tf`.
    fn convert_bv(&self, tf: &Transform3s) -> T;
    /// Bounding volume of type `T` enclosing `self` in its own frame.
    fn convert_bv_local(&self) -> T;
}

/// Box in 3D space spanned by two diagonal corners.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Aabb {
    /// Minimum corner.
    pub min: Vec3s,
    /// Maximum corner.
    pub max: Vec3s,
}

impl Default for Aabb {
    /// Empty box: lower bound `f64::MAX`, upper bound `-f64::MAX`.
    fn default() -> Self {
        Self {
            min: Vec3s::repeat(f64::MAX),
            max: Vec3s::repeat(-f64::MAX),
        }
    }
}

impl Aabb {
    /// Empty box; see [`Aabb::default`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Zero-size box at `v`.
    #[must_use]
    pub const fn from_point(v: Vec3s) -> Self {
        Self { min: v, max: v }
    }

    /// Smallest box containing `a` and `b`.
    #[must_use]
    pub fn from_points(a: &Vec3s, b: &Vec3s) -> Self {
        Self {
            min: cwise_min(a, b),
            max: cwise_max(a, b),
        }
    }

    /// `core` grown by `delta` on every side.
    #[must_use]
    pub fn from_core(core: &Self, delta: &Vec3s) -> Self {
        Self {
            min: core.min - delta,
            max: core.max + delta,
        }
    }

    /// Smallest box containing `a`, `b` and `c`.
    #[must_use]
    pub fn from_three_points(a: &Vec3s, b: &Vec3s, c: &Vec3s) -> Self {
        Self {
            min: cwise_min(&cwise_min(a, b), c),
            max: cwise_max(&cwise_max(a, b), c),
        }
    }

    /// Resets the box to the smallest one containing `a` and `b`.
    pub fn update(&mut self, a: &Vec3s, b: &Vec3s) -> &mut Self {
        self.min = cwise_min(a, b);
        self.max = cwise_max(a, b);
        self
    }

    /// True if `p` lies inside or on the box.
    #[must_use]
    pub fn contain(&self, p: &Vec3s) -> bool {
        (0..3).all(|i| !(p[i] < self.min[i] || p[i] > self.max[i]))
    }

    /// True if `other` lies inside or on the box.
    #[must_use]
    pub fn contain_aabb(&self, other: &Self) -> bool {
        (0..3).all(|i| other.min[i] >= self.min[i] && other.max[i] <= self.max[i])
    }

    /// True if the boxes overlap or touch.
    #[must_use]
    #[expect(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "NaN compares like the reference"
    )]
    pub fn overlap(&self, other: &Self) -> bool {
        (0..3).all(|i| !(self.min[i] > other.max[i]))
            && (0..3).all(|i| !(self.max[i] < other.min[i]))
    }

    /// True if the boxes overlap; then writes their intersection into `overlap_part`.
    pub fn overlap_with_part(&self, other: &Self, overlap_part: &mut Self) -> bool {
        if !self.overlap(other) {
            return false;
        }
        overlap_part.min = cwise_max(&self.min, &other.min);
        overlap_part.max = cwise_min(&self.max, &other.max);
        true
    }

    /// True unless the boxes, inflated by the security margin of `request`, are
    /// farther apart than its break distance.
    ///
    /// Writes a lower bound of the squared distance into `sqr_dist_lower_bound`.
    #[expect(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "NaN compares like the reference"
    )]
    pub fn overlap_with_request(
        &self,
        other: &Self,
        request: &CollisionRequest,
        sqr_dist_lower_bound: &mut f64,
    ) -> bool {
        let break_distance_squared = request.break_distance * request.break_distance;
        let margin = Vec3s::repeat(request.security_margin);
        *sqr_dist_lower_bound = positive_squared_norm(&(self.min - other.max - margin));
        if *sqr_dist_lower_bound > break_distance_squared {
            return false;
        }
        *sqr_dist_lower_bound = positive_squared_norm(&(other.min - self.max - margin));
        !(*sqr_dist_lower_bound > break_distance_squared)
    }

    /// True if the box has corners on both sides of the plane, or, for a plane
    /// with a swept-sphere radius, straddles the inflated plane's surface.
    #[must_use]
    pub fn overlap_plane(&self, p: &Plane) -> bool {
        let halfside = (self.max - self.min) / 2.0;
        let center = (self.max + self.min) / 2.0;
        let support1 = select_positive(&p.n, &halfside) + center;
        let support2 = select_positive(&(-p.n), &halfside) + center;
        let dist1 = p.n.dot(&support1) - p.d;
        let dist2 = p.n.dot(&support2) - p.d;
        let sign1 = dist1 > 0.0;
        let sign2 = dist2 > 0.0;
        let ssr = p.base.swept_sphere_radius();
        if ssr > 0.0 {
            if sign1 != sign2 {
                return true;
            }
            let ssr_sign1 = dist1.abs() - ssr > 0.0;
            let ssr_sign2 = dist2.abs() - ssr > 0.0;
            return ssr_sign1 != ssr_sign2;
        }
        sign1 != sign2
    }

    /// True if the box reaches into the half-space.
    #[must_use]
    pub fn overlap_halfspace(&self, hs: &Halfspace) -> bool {
        let halfside = (self.max - self.min) / 2.0;
        let center = (self.max + self.min) / 2.0;
        let support = select_positive(&(-hs.n), &halfside) + center;
        hs.signed_distance(&support) < 0.0
    }

    /// True if the boxes overlap along axis `axis_id` (0, 1 or 2).
    #[must_use]
    pub fn axis_overlap(&self, other: &Self, axis_id: usize) -> bool {
        !(self.min[axis_id] > other.max[axis_id] || self.max[axis_id] < other.min[axis_id])
    }

    /// Distance between the boxes, 0 if they overlap.
    ///
    /// With `pq`, also writes the nearest points of `self` and `other`; along an
    /// axis where the boxes overlap both get the middle of the overlap.
    #[must_use]
    pub fn distance(&self, other: &Self, pq: Option<(&mut Vec3s, &mut Vec3s)>) -> f64 {
        let Some((p, q)) = pq else {
            let mut result = 0.0;
            for i in 0..3 {
                let (amin, amax, bmin, bmax) =
                    (self.min[i], self.max[i], other.min[i], other.max[i]);
                if amin > bmax {
                    let delta = bmax - amin;
                    result += delta * delta;
                } else if bmin > amax {
                    let delta = amax - bmin;
                    result += delta * delta;
                }
            }
            return f64::sqrt(result);
        };
        let mut result = 0.0;
        for i in 0..3 {
            let (amin, amax, bmin, bmax) = (self.min[i], self.max[i], other.min[i], other.max[i]);
            if amin > bmax {
                let delta = bmax - amin;
                result += delta * delta;
                p[i] = amin;
                q[i] = bmax;
            } else if bmin > amax {
                let delta = amax - bmin;
                result += delta * delta;
                p[i] = amax;
                q[i] = bmin;
            } else {
                #[expect(
                    clippy::manual_midpoint,
                    reason = "rounds and overflows like the reference"
                )]
                let t = if bmin >= amin {
                    0.5 * (amax + bmin)
                } else {
                    0.5 * (amin + bmax)
                };
                p[i] = t;
                q[i] = t;
            }
        }
        f64::sqrt(result)
    }

    /// Squared length of the diagonal, used to order boxes by size.
    #[must_use]
    pub fn size(&self) -> f64 {
        (self.max - self.min).norm_squared()
    }

    /// Centre of the box.
    #[must_use]
    pub fn center(&self) -> Vec3s {
        (self.min + self.max) * 0.5
    }

    /// Extent along x.
    #[must_use]
    pub fn width(&self) -> f64 {
        self.max[0] - self.min[0]
    }

    /// Extent along y.
    #[must_use]
    pub fn height(&self) -> f64 {
        self.max[1] - self.min[1]
    }

    /// Extent along z.
    #[must_use]
    pub fn depth(&self) -> f64 {
        self.max[2] - self.min[2]
    }

    /// Volume in cubic metres.
    #[must_use]
    pub fn volume(&self) -> f64 {
        self.width() * self.height() * self.depth()
    }

    /// Grows every side by `delta`, keeping the centre.
    pub fn expand(&mut self, delta: &Vec3s) -> &mut Self {
        self.min -= delta;
        self.max += delta;
        self
    }

    /// Grows every side by the scalar `delta`, keeping the centre.
    pub fn expand_scalar(&mut self, delta: f64) -> &mut Self {
        self.min.add_scalar_mut(-delta);
        self.max.add_scalar_mut(delta);
        self
    }

    /// Scales the corners by `ratio` and subtracts the corners of `core`.
    pub fn expand_ratio(&mut self, core: &Self, ratio: f64) -> &mut Self {
        self.min = self.min * ratio - core.min;
        self.max = self.max * ratio - core.max;
        self
    }
}

/// `v` where `n` is positive, `-v` elsewhere.
fn select_positive(n: &Vec3s, v: &Vec3s) -> Vec3s {
    n.zip_map(v, |ni, vi| if ni > 0.0 { vi } else { -vi })
}

impl AddAssign<Vec3s> for Aabb {
    /// Grows the box to contain `p`.
    fn add_assign(&mut self, p: Vec3s) {
        self.min = cwise_min(&self.min, &p);
        self.max = cwise_max(&self.max, &p);
    }
}

impl AddAssign for Aabb {
    /// Grows the box to contain `other`.
    fn add_assign(&mut self, other: Self) {
        self.min = cwise_min(&self.min, &other.min);
        self.max = cwise_max(&self.max, &other.max);
    }
}

impl Add for Aabb {
    type Output = Self;
    /// Smallest box containing both.
    fn add(mut self, other: Self) -> Self {
        self += other;
        self
    }
}

impl BoundingVolume for Aabb {
    fn min(&self) -> &Vec3s {
        &self.min
    }

    fn max(&self) -> &Vec3s {
        &self.max
    }

    fn merge(&self, other: &Self) -> Self {
        *self + *other
    }
}

/// `aabb` moved by `t`.
#[must_use]
pub fn translate(aabb: &Aabb, t: &Vec3s) -> Aabb {
    Aabb {
        min: aabb.min + t,
        max: aabb.max + t,
    }
}

/// Smallest box containing the eight corners of `aabb` rotated by `r`.
#[must_use]
pub fn rotate(aabb: &Aabb, r: &Matrix3s) -> Aabb {
    let mut res = Aabb::from_point(r * aabb.min);
    let mut corner = aabb.min;
    for ic in 1..8 {
        for i in 0..3 {
            corner[i] = if ic & (1 << i) == 0 {
                aabb.min[i]
            } else {
                aabb.max[i]
            };
        }
        res += r * corner;
    }
    res
}

/// True if `b1` placed at `(r0, t0)` overlaps `b2` placed at the identity.
#[must_use]
pub fn overlap(r0: &Matrix3s, t0: &Vec3s, b1: &Aabb, b2: &Aabb) -> bool {
    translate(&rotate(b1, r0), t0).overlap(b2)
}

/// [`Aabb::overlap_with_request`] of `b1` placed at `(r0, t0)` and `b2` at the identity.
pub fn overlap_with_request(
    r0: &Matrix3s,
    t0: &Vec3s,
    b1: &Aabb,
    b2: &Aabb,
    request: &CollisionRequest,
    sqr_dist_lower_bound: &mut f64,
) -> bool {
    translate(&rotate(b1, r0), t0).overlap_with_request(b2, request, sqr_dist_lower_bound)
}

/// Box around the sphere of diameter `|extents|` at `center`, moved by `tf` if given.
pub(crate) fn enclosing_aabb(center: &Vec3s, extents: &Vec3s, tf: Option<&Transform3s>) -> Aabb {
    let r = extents.norm() * 0.5;
    let center2 = tf.map_or(*center, |tf| tf.transform(center));
    Aabb {
        min: center2 - Vec3s::repeat(r),
        max: center2 + Vec3s::repeat(r),
    }
}

impl ConvertBv<Self> for Aabb {
    /// Box around the circumscribed sphere of `self` moved by `tf`.
    fn convert_bv(&self, tf: &Transform3s) -> Self {
        enclosing_aabb(&self.center(), &(self.max - self.min), Some(tf))
    }

    fn convert_bv_local(&self) -> Self {
        *self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> Vec3s {
        Vec3s::new(x, y, z)
    }

    fn sample() -> (Aabb, Aabb) {
        (
            Aabb::from_points(&v(0.1, -0.2, 0.3), &v(-0.4, 0.5, 0.9)),
            Aabb::from_points(&v(0.7, 0.2, -0.1), &v(1.2, 0.8, 0.6)),
        )
    }

    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "short names for test geometry"
    )]
    fn constructors_and_measures() {
        let e = Aabb::default();
        assert_eq!(e.min, Vec3s::repeat(f64::MAX));
        assert_eq!(e.max, Vec3s::repeat(-f64::MAX));
        let (a, _) = sample();
        assert_eq!(a.min, v(-0.4, -0.2, 0.3));
        assert_eq!(a.max, v(0.1, 0.5, 0.9));
        let c = Aabb::from_three_points(&v(1.0, 0.0, 0.0), &v(0.0, 2.0, 0.0), &v(0.0, 0.0, -3.0));
        assert_eq!((c.min, c.max), (v(0.0, 0.0, -3.0), v(1.0, 2.0, 0.0)));
        let g = Aabb::from_core(&c, &v(0.5, 0.5, 0.5));
        assert_eq!((g.width(), g.height(), g.depth()), (2.0, 3.0, 4.0));
        assert_eq!(g.volume(), 24.0);
        assert_eq!(g.size(), 29.0);
        assert_eq!(g.center(), v(0.5, 1.0, -1.5));
        assert_eq!(Aabb::from_point(v(1.0, 2.0, 3.0)).volume(), 0.0);
        let mut u = Aabb::new();
        u.update(&v(1.0, 0.0, 0.0), &v(0.0, 1.0, 1.0));
        assert_eq!((u.min, u.max), (v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0)));
    }

    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "short names for test geometry"
    )]
    fn contain_and_merge() {
        let (a, b) = sample();
        assert!(a.contain(&v(0.0, 0.0, 0.5)));
        assert!(a.contain(&a.max));
        assert!(!a.contain(&v(0.0, 0.0, 1.0)));
        let m = a + b;
        assert!(m.contain_aabb(&a) && m.contain_aabb(&b) && !a.contain_aabb(&m));
        let mut p = a;
        p += v(2.0, -1.0, 0.5);
        assert_eq!((p.min, p.max), (v(-0.4, -1.0, 0.3), v(2.0, 0.5, 0.9)));
        let mut e = Aabb::default();
        e += a;
        assert_eq!(e, a);
    }

    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "short names for test geometry"
    )]
    fn overlap_and_distance() {
        let (a, b) = sample();
        assert!(!a.overlap(&b));
        assert!(a.axis_overlap(&b, 1) && !a.axis_overlap(&b, 0));
        assert!((a.distance(&b, None) - 0.6).abs() < 1e-15);
        let (mut p, mut q) = (Vec3s::zeros(), Vec3s::zeros());
        let d = a.distance(&b, Some((&mut p, &mut q)));
        assert!((d - 0.6).abs() < 1e-15);
        assert!((p - v(0.1, 0.35, 0.45)).norm() < 1e-15);
        assert!((q - v(0.7, 0.35, 0.45)).norm() < 1e-15);
        let c = translate(&b, &v(-0.8, 0.0, 0.0));
        let mut part = Aabb::default();
        assert!(c.overlap_with_part(&a, &mut part));
        assert!((part.min - v(-0.1, 0.2, 0.3)).norm() < 1e-15);
        assert!((part.max - v(0.1, 0.5, 0.6)).norm() < 1e-15);
        assert_eq!(c.distance(&a, None), 0.0);
    }

    #[test]
    fn overlap_with_request_bounds_distance() {
        let (a, b) = sample();
        let mut request = CollisionRequest::default();
        let mut sqr = -1.0;
        assert!(!a.overlap_with_request(&b, &request, &mut sqr));
        assert!((sqr - 0.36).abs() < 1e-14);
        request.security_margin = 0.55;
        assert!(!a.overlap_with_request(&b, &request, &mut sqr));
        request.break_distance = 0.1;
        assert!(a.overlap_with_request(&b, &request, &mut sqr));
        assert!((sqr - 0.0025).abs() < 1e-14);
    }

    #[test]
    fn rotate_encloses_corners() {
        let a = Aabb::from_points(&v(0.0, 0.0, 0.0), &v(1.0, 2.0, 0.0));
        let r = Matrix3s::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        let b = rotate(&a, &r);
        assert_eq!((b.min, b.max), (v(-2.0, 0.0, 0.0), v(0.0, 1.0, 0.0)));
        assert!(overlap(&r, &v(1.5, 0.0, 0.0), &a, &a));
        assert!(!overlap(&r, &v(-0.5, 0.0, 0.0), &a, &a));
        let mut sqr = 0.0;
        let request = CollisionRequest::default();
        assert!(!overlap_with_request(
            &r,
            &v(-0.5, 0.0, 0.0),
            &a,
            &a,
            &request,
            &mut sqr
        ));
        assert!((sqr - 0.25).abs() < 1e-15);
    }

    #[test]
    fn plane_and_halfspace() {
        let a = Aabb::from_points(&v(-1.0, -1.0, -1.0), &v(1.0, 1.0, 1.0));
        assert!(a.overlap_plane(&Plane::new(v(0.0, 0.0, 1.0), 0.5)));
        let mut far = Plane::new(v(0.0, 0.0, 1.0), 1.5);
        assert!(!a.overlap_plane(&far));
        far.base.set_swept_sphere_radius(0.6).unwrap();
        assert!(a.overlap_plane(&far));
        assert!(a.overlap_halfspace(&Halfspace::new(v(0.0, 0.0, 1.0), -0.5)));
        assert!(!a.overlap_halfspace(&Halfspace::new(v(0.0, 0.0, 1.0), -1.5)));
    }

    #[test]
    fn expand_variants() {
        let mut a = Aabb::from_points(&v(0.0, 0.0, 0.0), &v(1.0, 1.0, 1.0));
        a.expand(&v(0.1, 0.2, 0.3));
        assert_eq!(a.min, v(-0.1, -0.2, -0.3));
        a.expand_scalar(0.5);
        assert!((a.max - v(1.6, 1.7, 1.8)).norm() < 1e-15);
        let core = Aabb::from_points(&v(0.0, 0.0, 0.0), &v(1.0, 1.0, 1.0));
        let mut b = Aabb::from_points(&v(1.0, 1.0, 1.0), &v(2.0, 2.0, 2.0));
        b.expand_ratio(&core, 2.0);
        assert_eq!((b.min, b.max), (v(2.0, 2.0, 2.0), v(3.0, 3.0, 3.0)));
    }

    #[test]
    fn bounding_volume_for_the_broad_phase() {
        let (a, b) = sample();
        let m = BoundingVolume::merge(&a, &b);
        assert_eq!(m, a + b);
        assert_eq!(
            (BoundingVolume::min(&m), BoundingVolume::max(&m)),
            (&m.min, &m.max)
        );
        assert_eq!(BoundingVolume::merge(&Aabb::default(), &a), a);
        assert!(BoundingVolume::contain(&m, &a));
        assert_eq!(BoundingVolume::distance(&a, &b), a.distance(&b, None));
    }

    #[test]
    fn convert_to_aabb() {
        let a = Aabb::from_points(&v(0.0, 0.0, 0.0), &v(2.0, 2.0, 1.0));
        assert_eq!(<Aabb as ConvertBv<Aabb>>::convert_bv_local(&a), a);
        let tf = Transform3s::from_translation(v(1.0, 0.0, 0.0));
        let b: Aabb = a.convert_bv(&tf);
        assert_eq!(b.center(), v(2.0, 1.0, 0.5));
        assert!((b.width() - 3.0).abs() < 1e-15);
    }
}
