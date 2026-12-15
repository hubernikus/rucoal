//! Pair of an oriented box, used for overlap tests, and a swept rectangle,
//! used for distances.

use std::ops::{Add, AddAssign};

use super::aabb::{Aabb, ConvertBv, enclosing_aabb};
use super::obb::{self, Obb};
use super::rss::{self, Rss};
use crate::collision::CollisionRequest;
use crate::math::{Matrix3s, Transform3s, Vec3s};

/// Oriented box and swept rectangle bounding the same geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Obbrss {
    /// Box, for containment and overlap.
    pub obb: Obb,
    /// Swept rectangle, for distance.
    pub rss: Rss,
}

impl Obbrss {
    /// True if `p` lies in the box.
    #[must_use]
    pub fn contain(&self, p: &Vec3s) -> bool {
        self.obb.contain(p)
    }

    /// True if the boxes overlap.
    #[must_use]
    pub fn overlap(&self, other: &Self) -> bool {
        self.obb.overlap(&other.obb)
    }

    /// [`Obb::overlap_with_request`] of the boxes.
    pub fn overlap_with_request(
        &self,
        other: &Self,
        request: &CollisionRequest,
        sqr_dist_lower_bound: &mut f64,
    ) -> bool {
        self.obb
            .overlap_with_request(&other.obb, request, sqr_dist_lower_bound)
    }

    /// [`Rss::distance`] of the swept rectangles.
    #[must_use]
    pub fn distance(&self, other: &Self, pq: Option<(&mut Vec3s, &mut Vec3s)>) -> f64 {
        self.rss.distance(&other.rss, pq)
    }

    /// Size of the box.
    #[must_use]
    pub fn size(&self) -> f64 {
        self.obb.size()
    }

    /// Centre of the box.
    #[must_use]
    pub const fn center(&self) -> &Vec3s {
        self.obb.center()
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

impl AddAssign<Vec3s> for Obbrss {
    /// Grows both volumes to reach `p`.
    fn add_assign(&mut self, p: Vec3s) {
        self.obb += p;
        self.rss += p;
    }
}

impl AddAssign for Obbrss {
    /// Replaces the volumes by `self + other`.
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Add for Obbrss {
    type Output = Self;
    /// Merges the boxes and the swept rectangles separately.
    fn add(self, other: Self) -> Self {
        Self {
            obb: self.obb + other.obb,
            rss: self.rss + other.rss,
        }
    }
}

/// [`obb::overlap`] of the boxes.
#[must_use]
pub fn overlap(r0: &Matrix3s, t0: &Vec3s, b1: &Obbrss, b2: &Obbrss) -> bool {
    obb::overlap(r0, t0, &b1.obb, &b2.obb)
}

/// [`obb::overlap_with_request`] of the boxes.
pub fn overlap_with_request(
    r0: &Matrix3s,
    t0: &Vec3s,
    b1: &Obbrss,
    b2: &Obbrss,
    request: &CollisionRequest,
    sqr_dist_lower_bound: &mut f64,
) -> bool {
    obb::overlap_with_request(r0, t0, &b1.obb, &b2.obb, request, sqr_dist_lower_bound)
}

/// [`rss::distance`] of the swept rectangles.
#[must_use]
pub fn distance(
    r0: &Matrix3s,
    t0: &Vec3s,
    b1: &Obbrss,
    b2: &Obbrss,
    pq: Option<(&mut Vec3s, &mut Vec3s)>,
) -> f64 {
    rss::distance(r0, t0, &b1.rss, &b2.rss, pq)
}

/// `bv` moved by `t`.
#[must_use]
pub fn translate(bv: &Obbrss, t: &Vec3s) -> Obbrss {
    let mut res = *bv;
    res.obb.to += t;
    res.rss.tr += t;
    res
}

impl ConvertBv<Obb> for Obbrss {
    fn convert_bv(&self, tf: &Transform3s) -> Obb {
        self.obb.convert_bv(tf)
    }

    fn convert_bv_local(&self) -> Obb {
        self.obb
    }
}

impl ConvertBv<Rss> for Obbrss {
    fn convert_bv(&self, tf: &Transform3s) -> Rss {
        self.rss.convert_bv(tf)
    }

    fn convert_bv_local(&self) -> Rss {
        self.rss
    }
}

impl ConvertBv<Aabb> for Obbrss {
    /// Box around the circumscribed sphere of the box, moved by `tf`.
    fn convert_bv(&self, tf: &Transform3s) -> Aabb {
        let extents = Vec3s::new(self.width(), self.height(), self.depth());
        enclosing_aabb(self.center(), &extents, Some(tf))
    }

    fn convert_bv_local(&self) -> Aabb {
        let extents = Vec3s::new(self.width(), self.height(), self.depth());
        enclosing_aabb(self.center(), &extents, None)
    }
}

impl ConvertBv<Obbrss> for Aabb {
    fn convert_bv(&self, tf: &Transform3s) -> Obbrss {
        Obbrss {
            obb: self.convert_bv(tf),
            rss: self.convert_bv(tf),
        }
    }

    fn convert_bv_local(&self) -> Obbrss {
        Obbrss {
            obb: self.convert_bv_local(),
            rss: self.convert_bv_local(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bv::obb::tests::{rot_z, v};

    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "short names for test geometry"
    )]
    fn delegates_to_parts() {
        let a = Aabb::from_points(&v(0.0, 0.0, 0.0), &v(1.0, 2.0, 0.5));
        let b: Obbrss = a.convert_bv_local();
        assert_eq!(b.obb, a.convert_bv_local());
        assert_eq!(b.rss, a.convert_bv_local());
        assert!(b.contain(&v(0.5, 1.0, 0.25)));
        assert_eq!(
            (b.width(), b.height(), b.depth(), b.volume()),
            (1.0, 2.0, 0.5, 1.0)
        );
        assert_eq!(b.size(), b.obb.size());
        assert_eq!(*b.center(), v(0.5, 1.0, 0.25));
        let c = translate(&b, &v(3.0, 0.0, 0.0));
        assert_eq!(c.obb.to, v(3.5, 1.0, 0.25));
        assert_eq!(c.rss.tr, b.rss.tr + v(3.0, 0.0, 0.0));
        assert!(!b.overlap(&c));
        assert!((b.distance(&c, None) - 2.0).abs() < 1e-12);
        let mut sqr = 0.0;
        let request = CollisionRequest::default();
        assert!(!b.overlap_with_request(&c, &request, &mut sqr));
        let back = v(-3.0, 0.0, 0.0);
        assert!(overlap(&Matrix3s::identity(), &back, &c, &b));
        assert!(overlap_with_request(
            &Matrix3s::identity(),
            &back,
            &c,
            &b,
            &request,
            &mut sqr
        ));
        assert_eq!(distance(&Matrix3s::identity(), &back, &b, &c, None), 0.0);
        let m = b + c;
        assert!(m.contain(&v(3.9, 1.9, 0.4)));
        let mut p = b;
        p += v(0.5, 1.0, 2.0);
        assert!(p.obb.contain(&v(0.5, 1.0, 2.0)));
        let tf = Transform3s::new(rot_z(0.2), v(0.0, 1.0, 0.0));
        let o: Obb = b.convert_bv(&tf);
        assert_eq!(o, b.obb.convert_bv(&tf));
        let r: Rss = b.convert_bv(&tf);
        assert_eq!(r, b.rss.convert_bv(&tf));
        let x: Aabb = b.convert_bv_local();
        assert!((x.center() - v(0.5, 1.0, 0.25)).norm() < 1e-15);
    }
}
