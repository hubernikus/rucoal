//! Bounding volumes against reference values from the C++ library.
//!
//! `data/bv_reference.rs` was generated once from the reference library 3.0.3; do not edit it.
//! Each row holds the inputs and outputs of one case, in this order (`inputs | outputs`):
//!
//! - `OBB`: b1, b2, p, r0, t0, margin, break | overlap, `overlap_req`, sqr, contain, b1 + b2,
//!   b1 + p, overlap(r0, t0), `overlap_req(r0, t0)`, sqr.
//! - `RSS`: b1, b2, p, r0, t0, margin | distance, P, Q, overlap, contain, b1 + p, b1 + b2,
//!   distance(r0, t0), P, Q, overlap(r0, t0), `overlap_req(r0, t0)`, sqr.
//! - `KIOS`: k1, k2, p, r0, t0, margin, break | overlap, `overlap_req`, sqr, distance, P, Q,
//!   contain, k1 + p, k1 + k2, overlap(r0, t0), `overlap_req(r0, t0)`, sqr, distance(r0, t0),
//!   P, Q.
//! - `KDOP16`, `KDOP18`, `KDOP24`: a1, b1, a2, b2, p, t, margin, break | k1 and k2 built from
//!   the corner pairs, overlap, `overlap_req`, sqr, inside(p), k1 + k2, k1 + p,
//!   `translate(k1, t)`, center, size.
//! - `CONVERT`: aabb, tf (R, T), obb, rss | AABB->AABB, AABB->OBB, AABB->RSS, OBB->AABB,
//!   OBB->OBB, OBB->RSS, RSS->AABB, RSS->OBB, RSS->RSS, AABB->RSS local.
//!
//! Matrices are row-major, booleans 0 or 1, and `sqr` is the squared distance the overlap
//! with a request reports. Volumes are flat: AABB min, max; OBB axes, center, extents; RSS
//! axes, center, two lengths, radius; kIOS number of spheres, five spheres (center, radius),
//! OBB; k-DOP its distances.

use rucoal::bv::aabb::{Aabb, ConvertBv};
use rucoal::bv::kdop::Kdop;
use rucoal::bv::kios::{Kios, KiosSphere};
use rucoal::bv::obb::Obb;
use rucoal::bv::rss::Rss;
use rucoal::bv::{kdop, kios, obb, rss};
use rucoal::collision::CollisionRequest;
use rucoal::math::{Matrix3s, Transform3s, Vec3s};

#[expect(
    clippy::excessive_precision,
    clippy::unreadable_literal,
    reason = "generated round-trip values"
)]
#[rustfmt::skip]
#[path = "data/bv_reference.rs"]
mod data;

const TOL: f64 = 1e-12;

/// Reads a row of generated values in order.
struct Row<'a> {
    v: &'a [f64],
    i: usize,
}

impl<'a> Row<'a> {
    const fn new(v: &'a [f64]) -> Self {
        Self { v, i: 0 }
    }
    fn f(&mut self) -> f64 {
        self.i += 1;
        self.v[self.i - 1]
    }
    fn b(&mut self) -> bool {
        self.f() != 0.0
    }
    fn v3(&mut self) -> Vec3s {
        Vec3s::new(self.f(), self.f(), self.f())
    }
    fn m3(&mut self) -> Matrix3s {
        Matrix3s::from_fn(|_, _| self.f()).transpose()
    }
    fn obb(&mut self) -> Obb {
        Obb {
            axes: self.m3(),
            to: self.v3(),
            extent: self.v3(),
        }
    }
    fn rss(&mut self) -> Rss {
        Rss {
            axes: self.m3(),
            tr: self.v3(),
            length: [self.f(), self.f()],
            radius: self.f(),
        }
    }
    fn aabb(&mut self) -> Aabb {
        Aabb {
            min: self.v3(),
            max: self.v3(),
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "small sphere count"
    )]
    fn kios(&mut self) -> Kios {
        let mut k = Kios {
            num_spheres: self.f() as usize,
            ..Kios::default()
        };
        for s in &mut k.spheres {
            *s = KiosSphere {
                o: self.v3(),
                r: self.f(),
            };
        }
        k.obb = self.obb();
        k
    }
    fn kdop<const N: usize>(&mut self) -> [f64; N] {
        std::array::from_fn(|_| self.f())
    }
    fn done(&self) {
        assert_eq!(self.i, self.v.len(), "row not fully read");
    }
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got.is_nan() && want.is_nan()) || (got - want).abs() <= TOL,
        "{what}: got {got}, want {want}"
    );
}

fn close_v(got: &Vec3s, want: &Vec3s, what: &str) {
    for i in 0..3 {
        close(got[i], want[i], what);
    }
}

fn close_m(got: &Matrix3s, want: &Matrix3s, what: &str) {
    for i in 0..9 {
        close(got[i], want[i], what);
    }
}

fn close_obb(got: &Obb, want: &Obb, what: &str) {
    close_m(&got.axes, &want.axes, what);
    close_v(&got.to, &want.to, what);
    close_v(&got.extent, &want.extent, what);
}

fn close_rss(got: &Rss, want: &Rss, what: &str) {
    close_m(&got.axes, &want.axes, what);
    close_v(&got.tr, &want.tr, what);
    close(got.length[0], want.length[0], what);
    close(got.length[1], want.length[1], what);
    close(got.radius, want.radius, what);
}

fn close_aabb(got: &Aabb, want: &Aabb, what: &str) {
    close_v(&got.min, &want.min, what);
    close_v(&got.max, &want.max, what);
}

/// Only the used spheres are defined in the reference.
fn close_kios(got: &Kios, want: &Kios, what: &str) {
    assert_eq!(got.num_spheres, want.num_spheres, "{what}");
    for i in 0..got.num_spheres {
        close_v(&got.spheres[i].o, &want.spheres[i].o, what);
        close(got.spheres[i].r, want.spheres[i].r, what);
    }
    close_obb(&got.obb, &want.obb, what);
}

fn request(margin: f64, brk: f64) -> CollisionRequest {
    CollisionRequest {
        security_margin: margin,
        break_distance: brk,
        ..CollisionRequest::default()
    }
}

#[test]
fn obb_matches_reference() {
    for (k, row) in data::OBB.iter().enumerate() {
        let mut r = Row::new(row);
        let (b1, b2, p, r0, t0) = (r.obb(), r.obb(), r.v3(), r.m3(), r.v3());
        let req = request(r.f(), r.f());
        let what = format!("OBB case {k}");
        assert_eq!(b1.overlap(&b2), r.b(), "{what} overlap");
        let mut sqr = -1.0;
        assert_eq!(
            b1.overlap_with_request(&b2, &req, &mut sqr),
            r.b(),
            "{what}"
        );
        close(sqr, r.f(), &what);
        assert_eq!(b1.contain(&p), r.b(), "{what} contain");
        close_obb(&(b1 + b2), &r.obb(), &format!("{what} merge"));
        let mut bp = b1;
        bp += p;
        close_obb(&bp, &r.obb(), &format!("{what} add point"));
        assert_eq!(obb::overlap(&r0, &t0, &b1, &b2), r.b(), "{what} placed");
        let mut sqr = -1.0;
        let hit = obb::overlap_with_request(&r0, &t0, &b1, &b2, &req, &mut sqr);
        assert_eq!(hit, r.b(), "{what} placed request");
        close(sqr, r.f(), &what);
        r.done();
    }
}

#[test]
fn rss_matches_reference() {
    for (k, row) in data::RSS.iter().enumerate() {
        let mut r = Row::new(row);
        let (b1, b2, p, r0, t0) = (r.rss(), r.rss(), r.v3(), r.m3(), r.v3());
        let req = request(r.f(), 0.0);
        let what = format!("RSS case {k}");
        let (mut pp, mut qq) = (Vec3s::repeat(7.0), Vec3s::repeat(7.0));
        close(b1.distance(&b2, Some((&mut pp, &mut qq))), r.f(), &what);
        close_v(&pp, &r.v3(), &format!("{what} P"));
        close_v(&qq, &r.v3(), &format!("{what} Q"));
        assert_eq!(b1.overlap(&b2), r.b(), "{what} overlap");
        assert_eq!(b1.contain(&p), r.b(), "{what} contain");
        let mut bp = b1;
        bp += p;
        close_rss(&bp, &r.rss(), &format!("{what} add point"));
        close_rss(&(b1 + b2), &r.rss(), &format!("{what} merge"));
        let (mut pp, mut qq) = (Vec3s::repeat(7.0), Vec3s::repeat(7.0));
        let d = rss::distance(&r0, &t0, &b1, &b2, Some((&mut pp, &mut qq)));
        close(d, r.f(), &format!("{what} placed distance"));
        close_v(&pp, &r.v3(), &format!("{what} placed P"));
        close_v(&qq, &r.v3(), &format!("{what} placed Q"));
        assert_eq!(rss::overlap(&r0, &t0, &b1, &b2), r.b(), "{what} placed");
        let mut sqr = -1.0;
        let hit = rss::overlap_with_request(&r0, &t0, &b1, &b2, &req, &mut sqr);
        assert_eq!(hit, r.b(), "{what} placed request");
        close(sqr, r.f(), &what);
        r.done();
    }
}

#[test]
fn kios_matches_reference() {
    for (k, row) in data::KIOS.iter().enumerate() {
        let mut r = Row::new(row);
        let (k1, k2, p, r0, t0) = (r.kios(), r.kios(), r.v3(), r.m3(), r.v3());
        let req = request(r.f(), r.f());
        let what = format!("kIOS case {k}");
        assert_eq!(k1.overlap(&k2), r.b(), "{what} overlap");
        let mut sqr = -1.0;
        assert_eq!(
            k1.overlap_with_request(&k2, &req, &mut sqr),
            r.b(),
            "{what}"
        );
        close(sqr, r.f(), &what);
        let (mut pp, mut qq) = (Vec3s::repeat(7.0), Vec3s::repeat(7.0));
        close(k1.distance(&k2, Some((&mut pp, &mut qq))), r.f(), &what);
        close_v(&pp, &r.v3(), &format!("{what} P"));
        close_v(&qq, &r.v3(), &format!("{what} Q"));
        assert_eq!(k1.contain(&p), r.b(), "{what} contain");
        let mut kp = k1;
        kp += p;
        close_kios(&kp, &r.kios(), &format!("{what} add point"));
        close_kios(&(k1 + k2), &r.kios(), &format!("{what} merge"));
        assert_eq!(kios::overlap(&r0, &t0, &k1, &k2), r.b(), "{what} placed");
        let mut sqr = -1.0;
        let hit = kios::overlap_with_request(&r0, &t0, &k1, &k2, &req, &mut sqr);
        assert_eq!(hit, r.b(), "{what} placed request");
        close(sqr, r.f(), &what);
        let (mut pp, mut qq) = (Vec3s::repeat(7.0), Vec3s::repeat(7.0));
        let d = kios::distance(&r0, &t0, &k1, &k2, Some((&mut pp, &mut qq)));
        close(d, r.f(), &format!("{what} placed distance"));
        close_v(&pp, &r.v3(), &format!("{what} placed P"));
        close_v(&qq, &r.v3(), &format!("{what} placed Q"));
        r.done();
    }
}

fn close_kdop<const N: usize>(got: &Kdop<N>, want: &[f64; N], what: &str) {
    for (i, w) in want.iter().enumerate() {
        close(got.dist(i), *w, what);
    }
}

fn check_kdop<const N: usize>(rows: &[&[f64]]) {
    for (k, row) in rows.iter().enumerate() {
        let mut r = Row::new(row);
        let (a1, b1, a2, b2, p, t) = (r.v3(), r.v3(), r.v3(), r.v3(), r.v3(), r.v3());
        let req = request(r.f(), r.f());
        let what = format!("KDOP{N} case {k}");
        let k1 = Kdop::<N>::from_points(&a1, &b1);
        let k2 = Kdop::<N>::from_points(&a2, &b2);
        close_kdop(&k1, &r.kdop(), &what);
        close_kdop(&k2, &r.kdop(), &what);
        assert_eq!(k1.overlap(&k2), r.b(), "{what} overlap");
        let mut sqr = -1.0;
        assert_eq!(
            k1.overlap_with_request(&k2, &req, &mut sqr),
            r.b(),
            "{what}"
        );
        close(sqr, r.f(), &what);
        assert_eq!(k1.inside(&p), r.b(), "{what} inside");
        close_kdop(&(k1 + k2), &r.kdop(), &format!("{what} merge"));
        let mut kp = k1;
        kp += p;
        close_kdop(&kp, &r.kdop(), &format!("{what} add point"));
        close_kdop(
            &kdop::translate(&k1, &t),
            &r.kdop(),
            &format!("{what} translate"),
        );
        close_v(&k1.center(), &r.v3(), &what);
        close(k1.size(), r.f(), &what);
        r.done();
    }
}

#[test]
fn kdop_matches_reference() {
    check_kdop::<16>(data::KDOP16);
    check_kdop::<18>(data::KDOP18);
    check_kdop::<24>(data::KDOP24);
}

#[test]
fn conversions_match_reference() {
    for (k, row) in data::CONVERT.iter().enumerate() {
        let mut r = Row::new(row);
        let a = r.aabb();
        let tf = Transform3s::new(r.m3(), r.v3());
        let (o, s) = (r.obb(), r.rss());
        let what = format!("conversion case {k}");
        close_aabb(&ConvertBv::<Aabb>::convert_bv(&a, &tf), &r.aabb(), &what);
        close_obb(&ConvertBv::<Obb>::convert_bv(&a, &tf), &r.obb(), &what);
        close_rss(&ConvertBv::<Rss>::convert_bv(&a, &tf), &r.rss(), &what);
        close_aabb(&ConvertBv::<Aabb>::convert_bv(&o, &tf), &r.aabb(), &what);
        close_obb(&ConvertBv::<Obb>::convert_bv(&o, &tf), &r.obb(), &what);
        close_rss(&ConvertBv::<Rss>::convert_bv(&o, &tf), &r.rss(), &what);
        close_aabb(&ConvertBv::<Aabb>::convert_bv(&s, &tf), &r.aabb(), &what);
        close_obb(&ConvertBv::<Obb>::convert_bv(&s, &tf), &r.obb(), &what);
        close_rss(&ConvertBv::<Rss>::convert_bv(&s, &tf), &r.rss(), &what);
        close_rss(&ConvertBv::<Rss>::convert_bv_local(&a), &r.rss(), &what);
        r.done();
    }
}
