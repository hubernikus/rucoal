//! Intersection of up to five spheres and an oriented box.

use std::ops::{Add, AddAssign};

use super::aabb::{Aabb, ConvertBv, enclosing_aabb};
use super::obb::Obb;
use crate::collision::CollisionRequest;
use crate::math::{Matrix3s, Transform3s, Vec3s};

/// Sphere of a [`Kios`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KiosSphere {
    /// Centre.
    pub o: Vec3s,
    /// Radius.
    pub r: f64,
}

/// Smallest sphere of the two-sphere family enclosing `s0` and `s1`.
///
/// The centre distance is rounded to single precision, as the reference does.
fn enclose_sphere(s0: &KiosSphere, s1: &KiosSphere) -> KiosSphere {
    let d = s1.o - s0.o;
    let dist2 = d.norm_squared();
    let diff_r = s1.r - s0.r;
    if diff_r * diff_r >= dist2 {
        // The larger sphere encloses the other.
        if s1.r > s0.r { *s1 } else { *s0 }
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the reference rounds this distance to single precision"
        )]
        let dist = f64::from(dist2.sqrt() as f32);
        let r = dist + s0.r + s1.r;
        let o = if dist > 0.0 {
            s0.o + d * ((r - s0.r) / dist)
        } else {
            s0.o
        };
        KiosSphere { o, r }
    }
}

/// Bounding volume: the intersection of `num_spheres` spheres and a box.
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Kios {
    /// Spheres; only the first `num_spheres` are used.
    pub spheres: [KiosSphere; Self::MAX_NUM_SPHERES],
    /// Number of spheres in use, at most [`Kios::MAX_NUM_SPHERES`].
    pub num_spheres: usize,
    /// Box.
    pub obb: Obb,
}

impl PartialEq for Kios {
    /// Equal box, sphere count and used spheres.
    fn eq(&self, other: &Self) -> bool {
        self.obb == other.obb
            && self.num_spheres == other.num_spheres
            && self.spheres[..self.num_spheres] == other.spheres[..other.num_spheres]
    }
}

impl Kios {
    /// Maximum number of spheres.
    pub const MAX_NUM_SPHERES: usize = 5;

    fn used(&self) -> &[KiosSphere] {
        &self.spheres[..self.num_spheres]
    }

    /// True if `p` lies in every sphere (the box is not tested).
    #[must_use]
    #[expect(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "NaN compares like the reference"
    )]
    pub fn contain(&self, p: &Vec3s) -> bool {
        self.used()
            .iter()
            .all(|s| !((s.o - p).norm_squared() > s.r * s.r))
    }

    /// True if every pair of spheres and the boxes overlap.
    #[must_use]
    pub fn overlap(&self, other: &Self) -> bool {
        for s in self.used() {
            for so in other.used() {
                let o_dist = (s.o - so.o).norm_squared();
                let sum_r = s.r + so.r;
                if o_dist > sum_r * sum_r {
                    return false;
                }
            }
        }
        self.obb.overlap(&other.obb)
    }

    /// Like [`Kios::overlap`], with [`Obb::overlap_with_request`] for the boxes.
    ///
    /// A disjoint sphere pair writes its squared gap into `sqr_dist_lower_bound`.
    pub fn overlap_with_request(
        &self,
        other: &Self,
        request: &CollisionRequest,
        sqr_dist_lower_bound: &mut f64,
    ) -> bool {
        for s in self.used() {
            for so in other.used() {
                let o_dist = (s.o - so.o).norm_squared();
                let sum_r = s.r + so.r;
                if o_dist > sum_r * sum_r {
                    let gap = o_dist.sqrt() - sum_r;
                    *sqr_dist_lower_bound = gap * gap;
                    return false;
                }
            }
        }
        self.obb
            .overlap_with_request(&other.obb, request, sqr_dist_lower_bound)
    }

    /// Largest gap between a sphere of `self` and one of `other`, 0 if none is positive.
    ///
    /// With `pq` and a positive gap, writes points on the two spheres of `self`
    /// indexed by the pair, as the reference does (not on the spheres of `other`).
    #[must_use]
    pub fn distance(&self, other: &Self, pq: Option<(&mut Vec3s, &mut Vec3s)>) -> f64 {
        let mut d_max = 0.0;
        let mut ids = None;
        for (i, s) in self.used().iter().enumerate() {
            for (j, so) in other.used().iter().enumerate() {
                let d = (s.o - so.o).norm() - (s.r + so.r);
                if d_max < d {
                    d_max = d;
                    ids = Some((i, j));
                }
            }
        }
        if let (Some((p, q)), Some((id_a, id_b))) = (pq, ids) {
            let (sa, sb) = (&self.spheres[id_a], &self.spheres[id_b]);
            let v = sa.o - sb.o;
            let len_v = v.norm();
            *p = sa.o - v * (sa.r / len_v);
            *q = sb.o + v * (sb.r / len_v);
        }
        d_max
    }

    /// Volume of the box.
    #[must_use]
    pub fn size(&self) -> f64 {
        self.volume()
    }

    /// Centre of the first sphere.
    #[must_use]
    pub const fn center(&self) -> &Vec3s {
        &self.spheres[0].o
    }

    /// Width of the box.
    #[must_use]
    pub fn width(&self) -> f64 {
        self.obb.width()
    }

    /// Height of the box.
    #[must_use]
    pub fn height(&self) -> f64 {
        self.obb.height()
    }

    /// Depth of the box.
    #[must_use]
    pub fn depth(&self) -> f64 {
        self.obb.depth()
    }

    /// Volume of the box.
    #[must_use]
    pub fn volume(&self) -> f64 {
        self.obb.volume()
    }
}

impl AddAssign<Vec3s> for Kios {
    /// Grows every sphere and the box to reach `p`.
    fn add_assign(&mut self, p: Vec3s) {
        let n = self.num_spheres;
        for s in &mut self.spheres[..n] {
            let new_r_sqr = (p - s.o).norm_squared();
            if new_r_sqr > s.r * s.r {
                s.r = new_r_sqr.sqrt();
            }
        }
        self.obb += p;
    }
}

impl AddAssign for Kios {
    /// Replaces the volume by `self + other`.
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Add for Kios {
    type Output = Self;
    /// Pairwise enclosing spheres (as many as the smaller count) and merged boxes.
    fn add(self, other: Self) -> Self {
        let mut result = Self::default();
        let n = self.num_spheres.min(other.num_spheres);
        for i in 0..n {
            result.spheres[i] = enclose_sphere(&self.spheres[i], &other.spheres[i]);
        }
        result.num_spheres = n;
        result.obb = self.obb + other.obb;
        result
    }
}

/// `b2` expressed in the frame where `b1` is placed at `(r0, t0)`.
fn to_frame(r0: &Matrix3s, t0: &Vec3s, b2: &Kios) -> Kios {
    let mut b2_temp = *b2;
    let n = b2_temp.num_spheres;
    for s in &mut b2_temp.spheres[..n] {
        s.o = r0.transpose() * (s.o - t0);
    }
    b2_temp.obb.to = r0.transpose() * (b2_temp.obb.to - t0);
    b2_temp.obb.axes = r0.transpose() * b2_temp.obb.axes;
    b2_temp
}

/// True if `b1` placed at `(r0, t0)` overlaps `b2` placed at the identity.
#[must_use]
pub fn overlap(r0: &Matrix3s, t0: &Vec3s, b1: &Kios, b2: &Kios) -> bool {
    b1.overlap(&to_frame(r0, t0, b2))
}

/// [`Kios::overlap_with_request`] of `b1` placed at `(r0, t0)` and `b2` at the identity.
pub fn overlap_with_request(
    r0: &Matrix3s,
    t0: &Vec3s,
    b1: &Kios,
    b2: &Kios,
    request: &CollisionRequest,
    sqr_dist_lower_bound: &mut f64,
) -> bool {
    b1.overlap_with_request(&to_frame(r0, t0, b2), request, sqr_dist_lower_bound)
}

/// [`Kios::distance`] of `b1` and the spheres of `b2` placed at `(r0, t0)`.
#[must_use]
pub fn distance(
    r0: &Matrix3s,
    t0: &Vec3s,
    b1: &Kios,
    b2: &Kios,
    pq: Option<(&mut Vec3s, &mut Vec3s)>,
) -> f64 {
    let mut b2_temp = *b2;
    let n = b2_temp.num_spheres;
    for s in &mut b2_temp.spheres[..n] {
        s.o = r0 * s.o + t0;
    }
    b1.distance(&b2_temp, pq)
}

/// `bv` with its spheres moved by `t`; the box stays in place, as in the reference.
#[must_use]
pub fn translate(bv: &Kios, t: &Vec3s) -> Kios {
    let mut res = *bv;
    let n = res.num_spheres;
    for s in &mut res.spheres[..n] {
        s.o += t;
    }
    res
}

impl Kios {
    fn extents(&self) -> Vec3s {
        Vec3s::new(self.width(), self.height(), self.depth())
    }
}

impl ConvertBv<Aabb> for Kios {
    /// Box around the sphere with the box's diagonal at the first sphere's
    /// centre, moved by `tf`.
    fn convert_bv(&self, tf: &Transform3s) -> Aabb {
        enclosing_aabb(self.center(), &self.extents(), Some(tf))
    }

    fn convert_bv_local(&self) -> Aabb {
        enclosing_aabb(self.center(), &self.extents(), None)
    }
}

impl ConvertBv<Obb> for Kios {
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
    use crate::bv::obb::tests::{obb, v};

    fn sphere(o: Vec3s, r: f64) -> KiosSphere {
        KiosSphere { o, r }
    }

    fn kios(spheres: &[KiosSphere], obb: Obb) -> Kios {
        let mut k = Kios {
            num_spheres: spheres.len(),
            obb,
            ..Kios::default()
        };
        k.spheres[..spheres.len()].copy_from_slice(spheres);
        k
    }

    fn unit_box(c: Vec3s) -> Kios {
        kios(
            &[sphere(c, 3f64.sqrt()), sphere(c + v(0.0, 0.0, 0.5), 2.0)],
            obb(Matrix3s::identity(), c, v(1.0, 1.0, 1.0)),
        )
    }

    #[test]
    fn enclose() {
        let big = sphere(v(0.0, 0.0, 0.0), 2.0);
        let small = sphere(v(0.5, 0.0, 0.0), 1.0);
        assert_eq!(enclose_sphere(&big, &small), big);
        assert_eq!(enclose_sphere(&small, &big), big);
        let s = enclose_sphere(
            &sphere(v(0.0, 0.0, 0.0), 1.0),
            &sphere(v(3.0, 0.0, 0.0), 0.5),
        );
        // r = dist + r0 + r1, centre moved by r - r0 along the offset.
        assert_eq!(s.r, 4.5);
        assert_eq!(s.o, v(3.5, 0.0, 0.0));
    }

    #[test]
    fn queries() {
        let a = unit_box(v(0.0, 0.0, 0.0));
        let b = unit_box(v(1.5, 0.0, 0.0));
        let far = unit_box(v(6.0, 0.0, 0.0));
        assert!(a.contain(&v(0.5, 0.5, 0.5)));
        assert!(!a.contain(&v(1.8, 0.0, 0.0)));
        assert!(a.overlap(&b) && !a.overlap(&far));
        let mut sqr = 0.0;
        let request = CollisionRequest::default();
        assert!(!a.overlap_with_request(&far, &request, &mut sqr));
        let gap = 6.0 - 2.0 * 3f64.sqrt();
        assert!((sqr - gap * gap).abs() < 1e-12);
        assert!(a.overlap_with_request(&b, &request, &mut sqr));
        let (mut p, mut q) = (Vec3s::zeros(), Vec3s::zeros());
        assert!((a.distance(&far, Some((&mut p, &mut q))) - gap).abs() < 1e-12);
        assert_eq!(a.distance(&b, None), 0.0);
        assert_eq!((a.width(), a.volume(), a.size()), (2.0, 8.0, 8.0));
        assert_eq!(*a.center(), v(0.0, 0.0, 0.0));
        let back = v(-6.0, 0.0, 0.0);
        assert!(overlap(&Matrix3s::identity(), &back, &far, &a));
        assert!(overlap_with_request(
            &Matrix3s::identity(),
            &back,
            &far,
            &a,
            &request,
            &mut sqr
        ));
        assert!(distance(&Matrix3s::identity(), &back, &a, &far, None).abs() < 1e-12);
    }

    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "short names for test geometry"
    )]
    fn merge_and_translate() {
        let a = unit_box(v(0.0, 0.0, 0.0));
        let mut b = unit_box(v(1.0, 0.0, 0.0));
        b.num_spheres = 1;
        let m = a + b;
        assert_eq!(m.num_spheres, 1);
        assert!(m.contain(&v(1.9, 0.0, 0.0)));
        let mut g = a;
        g += v(3.0, 0.0, 0.0);
        assert!(g.contain(&v(2.9, 0.0, 0.0)));
        let t = translate(&a, &v(1.0, 2.0, 3.0));
        assert_eq!(t.spheres[1].o, v(1.0, 2.0, 3.5));
        assert_eq!(t.obb, a.obb);
        assert_ne!(t, a);
        let x: Aabb = a.convert_bv_local();
        assert!((x.width() - 12f64.sqrt()).abs() < 1e-12);
        let o: Obb = a.convert_bv(&Transform3s::identity());
        assert_eq!(o.axes, Matrix3s::identity());
    }
}
