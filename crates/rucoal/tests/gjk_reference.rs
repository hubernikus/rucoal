//! GJK/EPA distances, witness points and normals against reference values.
//!
//! `data/gjk_reference.rs` comes from `data/gen_gjk_reference.py`: separated,
//! near-touching (1e-9 m) and deeply penetrating pairs, every GJK variant and
//! convergence criterion.

use std::sync::Arc;

use rucoal::collision::{DistanceRequest, DistanceResult};
use rucoal::math::{
    GjkConvergenceCriterion, GjkConvergenceCriterionType, GjkVariant, Matrix3s, Transform3s, Vec3s,
};
use rucoal::narrowphase::gjk_solver::GjkSolver;
use rucoal::narrowphase::support_functions::ShapeRef;
use rucoal::shape::{Box, Capsule, Cone, ConvexBase, Cylinder, Ellipsoid, Neighbors, Sphere};

enum Spec {
    Box([f64; 3]),
    Ellipsoid([f64; 3]),
    Capsule(f64, f64),
    Cone(f64, f64),
    Cylinder(f64, f64),
    Sphere(f64),
    Convex(usize),
}

type Tf = ([[f64; 3]; 3], [f64; 3]);
/// Points and vertex neighbours of a convex.
type ConvexData = (&'static [[f64; 3]], &'static [&'static [u32]]);
type Res<T> = Result<T, std::boxed::Box<dyn std::error::Error>>;

struct Case {
    name: &'static str,
    s1: Spec,
    s2: Spec,
    swept: (f64, f64),
    tf1: Tf,
    tf2: Tf,
    variant: GjkVariant,
    criterion: GjkConvergenceCriterion,
    criterion_type: GjkConvergenceCriterionType,
    distance: f64,
    p1: [f64; 3],
    p2: [f64; 3],
    normal: [f64; 3],
    cached_guess: [f64; 3],
    cached_hint: [i32; 2],
}

#[expect(clippy::unreadable_literal, reason = "generated reference values")]
mod reference {
    use super::{
        Case, ConvexData, GjkConvergenceCriterion, GjkConvergenceCriterionType, GjkVariant, Spec,
    };
    include!("data/gjk_reference.rs");
}
use reference::{CASES, CONVEXES};

/// The shape of a spec, owned so a `ShapeRef` can borrow it.
enum Owned {
    Box(Box),
    Ellipsoid(Ellipsoid),
    Capsule(Capsule),
    Cone(Cone),
    Cylinder(Cylinder),
    Sphere(Sphere),
    Convex(ConvexBase),
}

fn convex(i: usize) -> Res<ConvexBase> {
    let (pts, nn) = CONVEXES[i];
    let mut c = ConvexBase {
        num_points: u32::try_from(pts.len())?,
        points: Some(Arc::new(pts.iter().map(|p| Vec3s::from(*p)).collect())),
        neighbors: Some(Arc::new(Neighbors {
            offsets: std::iter::once(Ok(0))
                .chain(nn.iter().scan(0, |end, n| {
                    *end += n.len();
                    Some(u32::try_from(*end))
                }))
                .collect::<Result<_, _>>()?,
            indices: nn.concat(),
        })),
        ..ConvexBase::default()
    };
    c.build_support_warm_start();
    Ok(c)
}

fn build(spec: &Spec, swept: f64) -> Res<Owned> {
    let mut s = match *spec {
        Spec::Box(s) => Owned::Box(Box::new(s[0], s[1], s[2])),
        Spec::Ellipsoid(r) => Owned::Ellipsoid(Ellipsoid::new(r[0], r[1], r[2])),
        Spec::Capsule(r, l) => Owned::Capsule(Capsule::new(r, l)),
        Spec::Cone(r, l) => Owned::Cone(Cone::new(r, l)),
        Spec::Cylinder(r, l) => Owned::Cylinder(Cylinder::new(r, l)),
        Spec::Sphere(r) => Owned::Sphere(Sphere::new(r)),
        Spec::Convex(i) => Owned::Convex(convex(i)?),
    };
    let base = match &mut s {
        Owned::Box(x) => &mut x.base,
        Owned::Ellipsoid(x) => &mut x.base,
        Owned::Capsule(x) => &mut x.base,
        Owned::Cone(x) => &mut x.base,
        Owned::Cylinder(x) => &mut x.base,
        Owned::Sphere(x) => &mut x.base,
        Owned::Convex(x) => &mut x.base,
    };
    base.set_swept_sphere_radius(swept)?;
    Ok(s)
}

fn shape_ref(s: &Owned) -> ShapeRef<'_> {
    match s {
        Owned::Box(x) => x.into(),
        Owned::Ellipsoid(x) => x.into(),
        Owned::Capsule(x) => x.into(),
        Owned::Cone(x) => x.into(),
        Owned::Cylinder(x) => x.into(),
        Owned::Sphere(x) => x.into(),
        Owned::Convex(x) => x.into(),
    }
}

fn transform((r, t): &Tf) -> Transform3s {
    Transform3s::new(Matrix3s::from_fn(|i, j| r[i][j]), Vec3s::from(*t))
}

/// Largest difference, relative for coordinates above 1.
fn max_diff(a: &Vec3s, b: &[f64; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| match (x.is_nan(), y.is_nan()) {
            (true, true) => 0.0,
            (false, false) => (x - y).abs() / y.abs().max(1.0),
            _ => f64::INFINITY,
        })
        .fold(0.0, f64::max)
}

#[test]
fn gjk_epa_match_reference() {
    let tol: f64 = 1e-6;
    let point_tol = tol.sqrt();
    let mut worst = [0.0_f64; 3];
    for c in CASES {
        let s1 = build(&c.s1, c.swept.0).unwrap();
        let s2 = build(&c.s2, c.swept.1).unwrap();
        let mut req = DistanceRequest::default();
        req.query.gjk_variant = c.variant;
        req.query.gjk_convergence_criterion = c.criterion;
        req.query.gjk_convergence_criterion_type = c.criterion_type;
        let mut solver = GjkSolver::from_distance_request(&req);
        let d = solver
            .shape_distance(
                shape_ref(&s1),
                &transform(&c.tf1),
                shape_ref(&s2),
                &transform(&c.tf2),
                req.enable_signed_distance,
            )
            .unwrap();
        // The distance query keeps a result only if it beats the initial f64::MAX.
        let mut r = DistanceResult::new(f64::MAX);
        r.update_with_points(d.distance, -1, -1, d.p1, d.p2, d.normal);
        let dd = (r.min_distance - c.distance).abs();
        let [p1, p2] = r.nearest_points;
        let dp = max_diff(&p1, &c.p1).max(max_diff(&p2, &c.p2));
        let dn = max_diff(&r.normal, &c.normal);
        assert!(
            dd <= tol,
            "{}: distance {} vs {}",
            c.name,
            r.min_distance,
            c.distance
        );
        assert!(dp <= point_tol, "{}: witness points differ by {dp}", c.name);
        assert!(dn <= point_tol, "{}: normal differs by {dn}", c.name);
        assert!(
            max_diff(&solver.cached_guess, &c.cached_guess) <= point_tol,
            "{}: cached guess",
            c.name
        );
        assert_eq!(
            [
                solver.support_func_cached_guess[0],
                solver.support_func_cached_guess[1]
            ],
            c.cached_hint,
            "{}: support hints",
            c.name
        );
        worst = [worst[0].max(dd), worst[1].max(dp), worst[2].max(dn)];
    }
    // Faithful port: in practice the results agree far below the tolerances.
    assert!(
        worst.iter().all(|&w| w < 1e-9),
        "worst differences {worst:?}"
    );
}
