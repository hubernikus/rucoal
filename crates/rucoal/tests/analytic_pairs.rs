//! Analytic shape-pair distances against reference values computed with coal 3.0.3.
//!
//! `data/analytic_pairs.txt` and `data/analytic_pairs_2.txt` are written by
//! `data/gen_analytic_pairs.py`; see its docstring for the line format.
//! A line of two different shapes also checks the reversed order.

// Helpers sit in a test module so the test-only unwrap and panic allowances apply.
#[cfg(test)]
mod tests {
    use rucoal::math::{Matrix3s, Transform3s, Vec3s};
    use std::sync::Arc;

    use rucoal::narrowphase::distance::{
        box_halfspace, box_plane, box_sphere, capsule_capsule, capsule_halfspace, capsule_plane,
        cone_halfspace, cone_plane, convex_halfspace, convex_plane, cylinder_halfspace,
        cylinder_plane, ellipsoid_halfspace, ellipsoid_plane, halfspace_halfspace, halfspace_plane,
        plane_plane, sphere_capsule, sphere_cylinder, sphere_halfspace, sphere_plane,
        sphere_sphere, triangle_halfspace, triangle_plane, triangle_sphere, triangle_triangle,
    };
    use rucoal::narrowphase::gjk_solver::GjkSolver;
    use rucoal::shape::{
        Box, Capsule, Cone, ConvexBase, Cylinder, Ellipsoid, Halfspace, Plane, Sphere, TriangleP,
    };

    const DATA: &str = include_str!("data/analytic_pairs.txt");
    const DATA_2: &str = include_str!("data/analytic_pairs_2.txt");
    const TOL_M: f64 = 1e-12;

    type Output = (f64, Vec3s, Vec3s, Vec3s);

    /// Parsed shape of one data line.
    enum Shape {
        Sphere(Sphere),
        Capsule(Capsule),
        Cylinder(Cylinder),
        Box(Box),
        Triangle(TriangleP),
        Halfspace(Halfspace),
        Plane(Plane),
        Cone(Cone),
        Ellipsoid(Ellipsoid),
        Convex(ConvexBase),
    }

    fn take<'a>(it: &mut impl Iterator<Item = &'a str>, n: usize) -> Vec<f64> {
        (0..n)
            .map(|_| it.next().unwrap().parse().unwrap())
            .collect()
    }

    fn vec3(v: &[f64]) -> Vec3s {
        Vec3s::new(v[0], v[1], v[2])
    }

    fn shape<'a>(kind: &str, it: &mut impl Iterator<Item = &'a str>) -> Shape {
        let n = match kind {
            "sphere" => 1,
            "capsule" | "cylinder" | "cone" => 2,
            "box" | "ellipsoid" => 3,
            "convex" | "hull" => {
                let num_points: usize = it.next().unwrap().trim_end_matches(".0").parse().unwrap();
                3 * num_points
            }
            "triangle" => 9,
            "halfspace" | "plane" => 4,
            _ => panic!("unknown shape {kind}"),
        };
        let p = take(it, n + 1);
        let ssr = p[n];
        let mut s = match kind {
            "sphere" => Shape::Sphere(Sphere::new(p[0])),
            "capsule" => Shape::Capsule(Capsule::new(p[0], p[1])),
            "cylinder" => Shape::Cylinder(Cylinder::new(p[0], p[1])),
            "box" => Shape::Box(Box::new(p[0], p[1], p[2])),
            "triangle" => Shape::Triangle(TriangleP::new(
                vec3(&p[0..3]),
                vec3(&p[3..6]),
                vec3(&p[6..9]),
            )),
            "halfspace" => Shape::Halfspace(Halfspace::new(vec3(&p[0..3]), p[3])),
            "cone" => Shape::Cone(Cone::new(p[0], p[1])),
            "ellipsoid" => Shape::Ellipsoid(Ellipsoid::new(p[0], p[1], p[2])),
            "convex" => {
                let points: Vec<Vec3s> = p[..n].chunks(3).map(vec3).collect();
                Shape::Convex(ConvexBase {
                    num_points: u32::try_from(points.len()).unwrap(),
                    points: Some(Arc::new(points)),
                    ..ConvexBase::default()
                })
            }
            "hull" => {
                let points: Vec<Vec3s> = p[..n].chunks(3).map(vec3).collect();
                let hull = ConvexBase::convex_hull(&points, false, None).unwrap().base;
                assert!(hull.neighbors.is_some(), "hull without neighbours");
                Shape::Convex(hull)
            }
            _ => Shape::Plane(Plane::new(vec3(&p[0..3]), p[3])),
        };
        let base = match &mut s {
            Shape::Sphere(x) => &mut x.base,
            Shape::Capsule(x) => &mut x.base,
            Shape::Cylinder(x) => &mut x.base,
            Shape::Box(x) => &mut x.base,
            Shape::Triangle(x) => &mut x.base,
            Shape::Halfspace(x) => &mut x.base,
            Shape::Plane(x) => &mut x.base,
            Shape::Cone(x) => &mut x.base,
            Shape::Ellipsoid(x) => &mut x.base,
            Shape::Convex(x) => &mut x.base,
        };
        base.set_swept_sphere_radius(ssr).unwrap();
        s
    }

    fn transform<'a>(it: &mut impl Iterator<Item = &'a str>) -> Transform3s {
        let v = take(it, 12);
        Transform3s::new(Matrix3s::from_row_slice(&v[0..9]), vec3(&v[9..12]))
    }

    #[expect(clippy::too_many_lines, reason = "one match arm per pair and order")]
    fn run(s1: &Shape, tf1: &Transform3s, s2: &Shape, tf2: &Transform3s) -> Output {
        use Shape as S;
        match (s1, s2) {
            (S::Sphere(a), S::Sphere(b)) => sphere_sphere::sphere_sphere_distance(a, tf1, b, tf2),
            (S::Sphere(a), S::Capsule(b)) => {
                sphere_capsule::sphere_capsule_distance(a, tf1, b, tf2)
            }
            (S::Capsule(a), S::Sphere(b)) => {
                sphere_capsule::capsule_sphere_distance(a, tf1, b, tf2)
            }
            (S::Sphere(a), S::Cylinder(b)) => {
                sphere_cylinder::sphere_cylinder_distance(a, tf1, b, tf2)
            }
            (S::Cylinder(a), S::Sphere(b)) => {
                sphere_cylinder::cylinder_sphere_distance(a, tf1, b, tf2)
            }
            (S::Box(a), S::Sphere(b)) => box_sphere::box_sphere_distance(a, tf1, b, tf2),
            (S::Sphere(a), S::Box(b)) => box_sphere::sphere_box_distance(a, tf1, b, tf2),
            (S::Capsule(a), S::Capsule(b)) => {
                capsule_capsule::capsule_capsule_distance(a, tf1, b, tf2)
            }
            (S::Sphere(a), S::Triangle(b)) => {
                triangle_sphere::sphere_triangle_distance(a, tf1, b, tf2)
            }
            (S::Triangle(a), S::Sphere(b)) => {
                triangle_sphere::triangle_sphere_distance(a, tf1, b, tf2)
            }
            (S::Halfspace(a), S::Halfspace(b)) => {
                halfspace_halfspace::halfspace_halfspace_distance(a, tf1, b, tf2)
            }
            (S::Halfspace(a), S::Plane(b)) => {
                halfspace_plane::halfspace_plane_distance(a, tf1, b, tf2)
            }
            (S::Plane(a), S::Halfspace(b)) => {
                halfspace_plane::plane_halfspace_distance(a, tf1, b, tf2)
            }
            (S::Plane(a), S::Plane(b)) => plane_plane::plane_plane_distance(a, tf1, b, tf2),
            (S::Halfspace(a), S::Box(b)) => box_halfspace::halfspace_box_distance(a, tf1, b, tf2),
            (S::Box(a), S::Halfspace(b)) => box_halfspace::box_halfspace_distance(a, tf1, b, tf2),
            (S::Plane(a), S::Box(b)) => box_plane::plane_box_distance(a, tf1, b, tf2),
            (S::Box(a), S::Plane(b)) => box_plane::box_plane_distance(a, tf1, b, tf2),
            (S::Halfspace(a), S::Capsule(b)) => {
                capsule_halfspace::halfspace_capsule_distance(a, tf1, b, tf2)
            }
            (S::Capsule(a), S::Halfspace(b)) => {
                capsule_halfspace::capsule_halfspace_distance(a, tf1, b, tf2)
            }
            (S::Plane(a), S::Capsule(b)) => capsule_plane::plane_capsule_distance(a, tf1, b, tf2),
            (S::Capsule(a), S::Plane(b)) => capsule_plane::capsule_plane_distance(a, tf1, b, tf2),
            (S::Halfspace(a), S::Cone(b)) => {
                cone_halfspace::halfspace_cone_distance(a, tf1, b, tf2)
            }
            (S::Cone(a), S::Halfspace(b)) => {
                cone_halfspace::cone_halfspace_distance(a, tf1, b, tf2)
            }
            (S::Plane(a), S::Cone(b)) => cone_plane::plane_cone_distance(a, tf1, b, tf2),
            (S::Cone(a), S::Plane(b)) => cone_plane::cone_plane_distance(a, tf1, b, tf2),
            (S::Halfspace(a), S::Convex(b)) => {
                convex_halfspace::halfspace_convex_distance(a, tf1, b, tf2)
            }
            (S::Convex(a), S::Halfspace(b)) => {
                convex_halfspace::convex_halfspace_distance(a, tf1, b, tf2)
            }
            (S::Plane(a), S::Convex(b)) => convex_plane::plane_convex_distance(a, tf1, b, tf2),
            (S::Convex(a), S::Plane(b)) => convex_plane::convex_plane_distance(a, tf1, b, tf2),
            (S::Halfspace(a), S::Cylinder(b)) => {
                cylinder_halfspace::halfspace_cylinder_distance(a, tf1, b, tf2)
            }
            (S::Cylinder(a), S::Halfspace(b)) => {
                cylinder_halfspace::cylinder_halfspace_distance(a, tf1, b, tf2)
            }
            (S::Plane(a), S::Cylinder(b)) => {
                cylinder_plane::plane_cylinder_distance(a, tf1, b, tf2)
            }
            (S::Cylinder(a), S::Plane(b)) => {
                cylinder_plane::cylinder_plane_distance(a, tf1, b, tf2)
            }
            (S::Halfspace(a), S::Ellipsoid(b)) => {
                ellipsoid_halfspace::halfspace_ellipsoid_distance(a, tf1, b, tf2)
            }
            (S::Ellipsoid(a), S::Halfspace(b)) => {
                ellipsoid_halfspace::ellipsoid_halfspace_distance(a, tf1, b, tf2)
            }
            (S::Plane(a), S::Ellipsoid(b)) => {
                ellipsoid_plane::plane_ellipsoid_distance(a, tf1, b, tf2)
            }
            (S::Ellipsoid(a), S::Plane(b)) => {
                ellipsoid_plane::ellipsoid_plane_distance(a, tf1, b, tf2)
            }
            (S::Halfspace(a), S::Sphere(b)) => {
                sphere_halfspace::halfspace_sphere_distance(a, tf1, b, tf2)
            }
            (S::Sphere(a), S::Halfspace(b)) => {
                sphere_halfspace::sphere_halfspace_distance(a, tf1, b, tf2)
            }
            (S::Plane(a), S::Sphere(b)) => sphere_plane::plane_sphere_distance(a, tf1, b, tf2),
            (S::Sphere(a), S::Plane(b)) => sphere_plane::sphere_plane_distance(a, tf1, b, tf2),
            (S::Halfspace(a), S::Triangle(b)) => {
                triangle_halfspace::halfspace_triangle_distance(a, tf1, b, tf2)
            }
            (S::Triangle(a), S::Halfspace(b)) => {
                triangle_halfspace::triangle_halfspace_distance(a, tf1, b, tf2)
            }
            (S::Plane(a), S::Triangle(b)) => {
                triangle_plane::plane_triangle_distance(a, tf1, b, tf2)
            }
            (S::Triangle(a), S::Plane(b)) => {
                triangle_plane::triangle_plane_distance(a, tf1, b, tf2)
            }
            (S::Triangle(a), S::Triangle(b)) => {
                // A fresh solver, as the reference generator's collide call uses.
                triangle_triangle::triangle_triangle_distance(
                    a,
                    tf1,
                    b,
                    tf2,
                    &mut GjkSolver::default(),
                )
            }
            _ => panic!("no analytic distance for this pair"),
        }
    }

    /// Absolute tolerance, relative for the `-f64::MAX` results of unseparable pairs.
    fn close(got: f64, want: f64) -> bool {
        (got - want).abs() <= TOL_M * want.abs().max(1.0)
    }

    fn check(pair: &str, case: &str, (d, p1, p2, n): Output, want: &[f64]) {
        let got = [d, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z, n.x, n.y, n.z];
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(close(*g, *w), "{pair} {case} field {i}: got {g}, want {w}");
        }
    }

    #[test]
    fn analytic_pairs_match_reference() {
        let mut cases = std::collections::BTreeMap::<String, Vec<String>>::new();
        for line in DATA.lines() {
            let mut it = line.split_whitespace();
            let pair = it.next().unwrap();
            let case = it.next().unwrap();
            let (k1, k2) = pair.split_once('_').unwrap();
            let s1 = shape(k1, &mut it);
            let s2 = shape(k2, &mut it);
            let tf1 = transform(&mut it);
            let tf2 = transform(&mut it);
            let want = take(&mut it, 10);
            assert!(it.next().is_none(), "{pair} {case}: trailing fields");

            check(pair, case, run(&s1, &tf1, &s2, &tf2), &want);
            cases
                .entry(pair.to_owned())
                .or_default()
                .push(case.to_owned());
            if k1 != k2 {
                // The reversed order swaps the witness points and negates the normal.
                let (d, p1, p2, n) = (&want[0..1], &want[1..4], &want[4..7], &want[7..10]);
                let reversed: Vec<f64> = [d, p2, p1]
                    .concat()
                    .into_iter()
                    .chain(n.iter().map(|x| -x))
                    .collect();
                let pair = format!("{k2}_{k1}");
                check(&pair, case, run(&s2, &tf2, &s1, &tf1), &reversed);
                cases.entry(pair).or_default().push(case.to_owned());
            }
        }
        assert_eq!(cases.len(), 14, "pairs in the data: {:?}", cases.keys());
        for (pair, names) in &cases {
            for required in ["separated", "touching", "penetrating", "random0"] {
                assert!(
                    names.iter().any(|n| n == required),
                    "{pair} lacks {required}"
                );
            }
        }
    }

    /// The pairs of a half-space or plane with a convex shape, and the triangle pair.
    /// A `hull` is a convex built with its neighbours, so its support climbs over them.
    #[test]
    fn support_and_triangle_pairs_match_reference() {
        let mut cases = std::collections::BTreeMap::<String, Vec<String>>::new();
        for line in DATA_2.lines() {
            let mut it = line.split_whitespace();
            let pair = it.next().unwrap();
            let case = it.next().unwrap();
            let (k1, k2) = pair.split_once('_').unwrap();
            let s1 = shape(k1, &mut it);
            let s2 = shape(k2, &mut it);
            let tf1 = transform(&mut it);
            let tf2 = transform(&mut it);
            let want = take(&mut it, 10);
            assert!(it.next().is_none(), "{pair} {case}: trailing fields");

            check(pair, case, run(&s1, &tf1, &s2, &tf2), &want);
            cases
                .entry(pair.to_owned())
                .or_default()
                .push(case.to_owned());
            if k1 != k2 {
                let (d, p1, p2, n) = (&want[0..1], &want[1..4], &want[4..7], &want[7..10]);
                let reversed: Vec<f64> = [d, p2, p1]
                    .concat()
                    .into_iter()
                    .chain(n.iter().map(|x| -x))
                    .collect();
                let pair = format!("{k2}_{k1}");
                check(&pair, case, run(&s2, &tf2, &s1, &tf1), &reversed);
                cases.entry(pair).or_default().push(case.to_owned());
            }
        }
        assert_eq!(cases.len(), 37, "pairs in the data: {:?}", cases.keys());
        for (pair, names) in &cases {
            for required in ["separated", "touching", "penetrating", "random0"] {
                assert!(
                    names.iter().any(|n| n == required),
                    "{pair} lacks {required}"
                );
            }
        }
    }
}
