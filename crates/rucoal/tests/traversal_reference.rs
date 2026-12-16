//! Mesh-mesh and mesh-shape collision and distance against the C++ library.
//!
//! `data/traversal_reference.rs` was generated once from the reference library 3.0.3; do not
//! edit it. It holds the meshes, the cases and per supported volume type and case one result
//! row, matrices row-major, transforms as rotation then translation:
//!
//! - `MESHES`: number of vertices and triangles, vertices, triangles.
//! - `CASES`: shape (-1 for the second mesh), tf1, tf2, security margin, max contacts.
//! - `COLLIDE`: bv, case, number of contacts, distance lower bound, then per contact b1, b2,
//!   penetration depth, normal, nearest points.
//! - `DISTANCE`: bv, case, minimum distance, b1, b2, nearest points, normal (NaN for
//!   mesh-mesh).
//! - `SHAPE_BVS`: half-space (0) or plane (1) at the identity, raw normal, offset, AABB min
//!   and max, then the distances of the 16-, 18- and 24-DOP.
//!
//! Volume types are numbered AABB, OBB, RSS, kIOS, OBBRSS, KDOP16, KDOP18, KDOP24 from 0;
//! queries a type does not support have no row. Contact counts and
//! primitive indices must match exactly, values to `TOL`. The volumes of half-spaces and
//! planes with normals along the polytope directions must match exactly.

#[expect(
    clippy::excessive_precision,
    clippy::unreadable_literal,
    reason = "generated round-trip values"
)]
#[rustfmt::skip]
#[path = "data/traversal_reference.rs"]
mod data;

// Helpers sit in a test module so the test-only expect and panic allowances apply.
#[cfg(test)]
mod tests {
    use rucoal::bv::aabb::Aabb;
    use rucoal::bv::kdop::Kdop;
    use rucoal::bv::kios::Kios;
    use rucoal::bv::obb::Obb;
    use rucoal::bv::obbrss::Obbrss;
    use rucoal::bv::rss::Rss;
    use rucoal::bvh::BvhModel;
    use rucoal::collision::{
        CollisionRequest, CollisionRequestFlag, CollisionResult, DistanceRequest, DistanceResult,
    };
    use rucoal::math::{Matrix3s, Transform3s, Triangle, Vec3s};
    use rucoal::narrowphase::gjk_solver::GjkSolver;
    use rucoal::narrowphase::intersect::sqr_tri_distance;
    use rucoal::shape::convex::Convex;
    use rucoal::shape::geometric_shapes_utility::ComputeBv;
    use rucoal::shape::{
        Box, Capsule, Cone, ConvexBase, Cylinder, Ellipsoid, Halfspace, Plane, Sphere,
    };
    use rucoal::traversal::{
        self, BvhFrontList, MeshCollisionTraversalNode, MeshQueries, Oriented,
    };
    use std::sync::Arc;

    use super::data;

    const TOL: f64 = 1e-9;

    struct Mesh {
        vertices: Vec<Vec3s>,
        triangles: Vec<Triangle>,
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "generated counts and indices"
    )]
    fn meshes() -> Vec<Mesh> {
        data::MESHES
            .iter()
            .map(|r| {
                let (nv, nt) = (r[0] as usize, r[1] as usize);
                let t0 = 2 + 3 * nv;
                Mesh {
                    vertices: (0..nv)
                        .map(|i| Vec3s::from_column_slice(&r[2 + 3 * i..5 + 3 * i]))
                        .collect(),
                    triangles: (0..nt)
                        .map(|i| {
                            let t = &r[t0 + 3 * i..];
                            Triangle::new(t[0] as usize, t[1] as usize, t[2] as usize)
                        })
                        .collect(),
                }
            })
            .collect()
    }

    fn build<BV: MeshQueries>(mesh: &Mesh) -> BvhModel<BV> {
        let mut m = BvhModel::<BV>::new();
        assert!(m.begin_model(0, 0).is_ok());
        assert!(
            m.base
                .add_sub_model(&mesh.vertices, &mesh.triangles)
                .is_ok()
        );
        assert!(m.end_model().is_ok());
        m
    }

    /// The shapes the cases index, in their order.
    struct Shapes {
        r#box: Box,
        sphere: Sphere,
        capsule: Capsule,
        cone: Cone,
        cylinder: Cylinder,
        convex: Convex,
        halfspace: Halfspace,
        plane: Plane,
        ellipsoid: Ellipsoid,
    }

    fn shapes() -> Shapes {
        let points = [
            (0.5, 0.0, 0.0),
            (-0.5, 0.0, 0.0),
            (0.0, 0.4, 0.0),
            (0.0, -0.4, 0.0),
            (0.0, 0.0, 0.6),
            (0.0, 0.0, -0.6),
        ]
        .map(|(x, y, z)| Vec3s::new(x, y, z));
        let faces = [
            (0, 2, 4),
            (2, 1, 4),
            (1, 3, 4),
            (3, 0, 4),
            (2, 0, 5),
            (1, 2, 5),
            (3, 1, 5),
            (0, 3, 5),
        ]
        .map(|(a, b, c)| Triangle::new(a, b, c));
        let n = Vec3s::new(0.2, 0.3, 1.0).normalize();
        Shapes {
            r#box: Box::new(1.0, 0.6, 0.8),
            sphere: Sphere::new(0.5),
            capsule: Capsule::new(0.3, 1.0),
            cone: Cone::new(0.4, 0.9),
            cylinder: Cylinder::new(0.35, 0.8),
            convex: Convex::new(Arc::new(points.to_vec()), Arc::new(faces.to_vec()))
                .expect("valid polytope"),
            halfspace: Halfspace::new(n, -0.3),
            plane: Plane::new(n, 0.1),
            ellipsoid: Ellipsoid::new(0.5, 0.3, 0.4),
        }
    }

    /// Evaluates `$body` with `$s` bound to the shape of index `$i`.
    macro_rules! with_shape {
        ($shapes:expr, $i:expr, |$s:ident| $body:expr) => {
            match $i {
                0 => {
                    let $s = &$shapes.r#box;
                    $body
                }
                1 => {
                    let $s = &$shapes.sphere;
                    $body
                }
                2 => {
                    let $s = &$shapes.capsule;
                    $body
                }
                3 => {
                    let $s = &$shapes.cone;
                    $body
                }
                4 => {
                    let $s = &$shapes.cylinder;
                    $body
                }
                5 => {
                    let $s = &$shapes.convex.base;
                    $body
                }
                6 => {
                    let $s = &$shapes.halfspace;
                    $body
                }
                7 => {
                    let $s = &$shapes.plane;
                    $body
                }
                8 => {
                    let $s = &$shapes.ellipsoid;
                    $body
                }
                _ => unreachable!("shape index"),
            }
        };
    }

    struct Case {
        shape: Option<usize>,
        tf1: Transform3s,
        tf2: Transform3s,
        security_margin: f64,
        num_max_contacts: usize,
    }

    fn pose(r: &[f64]) -> Transform3s {
        Transform3s::new(
            Matrix3s::from_row_slice(&r[..9]),
            Vec3s::from_column_slice(&r[9..12]),
        )
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "generated counts and indices"
    )]
    fn cases() -> Vec<Case> {
        data::CASES
            .iter()
            .map(|r| Case {
                shape: (r[0] >= 0.0).then_some(r[0] as usize),
                tf1: pose(&r[1..13]),
                tf2: pose(&r[13..25]),
                security_margin: r[25],
                num_max_contacts: r[26] as usize,
            })
            .collect()
    }

    #[expect(clippy::float_cmp, reason = "equal infinite bounds")]
    fn close(what: &str, got: f64, want: f64) {
        assert!(
            got == want || (got - want).abs() <= TOL * want.abs().max(1.0),
            "{what}: {got} != {want}"
        );
    }

    fn close3(what: &str, got: &Vec3s, want: &[f64]) {
        for i in 0..3 {
            close(what, got[i], want[i]);
        }
    }

    #[expect(clippy::cast_possible_truncation, reason = "generated indices")]
    fn index(x: f64) -> i32 {
        x as i32
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "generated indices"
    )]
    fn at(x: f64) -> usize {
        x as usize
    }

    /// Triangle `b` of `mesh` placed at `tf`.
    fn triangle(mesh: &Mesh, tf: &Transform3s, b: i32) -> [Vec3s; 3] {
        let t = mesh.triangles[usize::try_from(b).expect("primitive index")];
        [0, 1, 2].map(|k| tf.transform(&mesh.vertices[t[k]]))
    }

    fn collide<BV: MeshQueries>(row: &[f64], meshes: &[Mesh], shapes: &Shapes, cases: &[Case])
    where
        Box: ComputeBv<BV>,
        Sphere: ComputeBv<BV>,
        Capsule: ComputeBv<BV>,
        Cone: ComputeBv<BV>,
        Cylinder: ComputeBv<BV>,
        ConvexBase: ComputeBv<BV>,
        Halfspace: ComputeBv<BV>,
        Plane: ComputeBv<BV>,
        Ellipsoid: ComputeBv<BV>,
    {
        let (m1, m2) = (build::<BV>(&meshes[0]), build::<BV>(&meshes[1]));
        let c = &cases[at(row[1])];
        let what = format!("bv {} case {}", row[0], row[1]);
        let mut request = CollisionRequest::with_flag(
            CollisionRequestFlag::CONTACT | CollisionRequestFlag::DISTANCE_LOWER_BOUND,
            c.num_max_contacts,
        );
        request.security_margin = c.security_margin;
        let mut result = CollisionResult::default();
        let n = match c.shape {
            None => BV::mesh_collide(&m1, &c.tf1, &m2, &c.tf2, &request, &mut result),
            Some(i) => with_shape!(shapes, i, |s| {
                let mut solver = GjkSolver::from_collision_request(&request);
                BV::mesh_shape_collide(&m1, &c.tf1, s, &c.tf2, &mut solver, &request, &mut result)
            }),
        }
        .expect("supported query");
        assert_eq!(n, at(row[2]), "{what}: number of contacts");
        if n == 0 && matches!(c.shape, Some(3 | 4)) && matches!(at(row[0]), 2..=4) {
            // The bounding vertices of cones and cylinders have a circular covariance, so the
            // fitted rectangle turns with the rounding; any bound up to the distance is valid.
            let exact = data::DISTANCE
                .iter()
                .find(|d| at(d[0]) == at(row[0]) && at(d[1]) == at(row[1]))
                .expect("distance row")[2];
            let dlb = result.distance_lower_bound;
            assert!(
                dlb > 0.0 && dlb <= exact - c.security_margin + TOL,
                "{what}: lower bound {dlb}"
            );
        } else {
            close(
                &format!("{what} lower bound"),
                result.distance_lower_bound,
                row[3],
            );
        }
        for (k, (contact, want)) in result
            .contacts()
            .iter()
            .zip(row[4..].chunks(12))
            .enumerate()
        {
            let what = format!("{what} contact {k}");
            assert_eq!(
                (contact.b1, contact.b2),
                (index(want[0]), index(want[1])),
                "{what}"
            );
            close(&what, contact.penetration_depth, want[2]);
            close3(&what, &contact.normal, &want[3..6]);
            close3(&what, &contact.nearest_points[0], &want[6..9]);
            close3(&what, &contact.nearest_points[1], &want[9..12]);
        }
    }

    fn distance<BV: MeshQueries>(row: &[f64], meshes: &[Mesh], shapes: &Shapes, cases: &[Case])
    where
        Box: ComputeBv<BV>,
        Sphere: ComputeBv<BV>,
        Capsule: ComputeBv<BV>,
        Cone: ComputeBv<BV>,
        Cylinder: ComputeBv<BV>,
        ConvexBase: ComputeBv<BV>,
        Halfspace: ComputeBv<BV>,
        Plane: ComputeBv<BV>,
        Ellipsoid: ComputeBv<BV>,
    {
        let (m1, m2) = (build::<BV>(&meshes[0]), build::<BV>(&meshes[1]));
        let c = &cases[at(row[1])];
        let what = format!("bv {} case {}", row[0], row[1]);
        let request = DistanceRequest::default();
        let mut result = DistanceResult::default();
        let d = match c.shape {
            None => BV::mesh_distance(&m1, &c.tf1, &m2, &c.tf2, &request, &mut result),
            Some(i) => with_shape!(shapes, i, |s| {
                let mut solver = GjkSolver::from_distance_request(&request);
                BV::mesh_shape_distance(&m1, &c.tf1, s, &c.tf2, &mut solver, &request, &mut result)
            }),
        }
        .expect("supported query");
        close(&what, d, row[2]);
        close(&what, result.min_distance, row[2]);
        close3(&what, &result.nearest_points[0], &row[5..8]);
        close3(&what, &result.nearest_points[1], &row[8..11]);
        let want = (index(row[3]), index(row[4]));
        if c.shape.is_none() && (result.b1, result.b2) != want {
            // Triangles sharing the nearest feature tie; either pair is a valid answer.
            let pair = |b1: i32, b2: i32| {
                sqr_tri_distance(
                    &triangle(&meshes[0], &c.tf1, b1),
                    &triangle(&meshes[1], &c.tf2, b2),
                )
                .0
                .sqrt()
            };
            let (got, other) = (pair(result.b1, result.b2), pair(want.0, want.1));
            close(&format!("{what} tie"), got, row[2]);
            assert!(
                (got - other).abs() <= 1e-12,
                "{what}: pairs {:?} and {want:?} do not tie: {got} != {other}",
                (result.b1, result.b2)
            );
        } else {
            assert_eq!((result.b1, result.b2), want, "{what}");
        }
        if c.shape.is_some() {
            close3(&what, &result.normal, &row[11..14]);
        }
    }

    type Query = fn(&[f64], &[Mesh], &Shapes, &[Case]);

    /// Runs `$query` with the volume type of index `$bv`.
    macro_rules! per_bv {
        ($query:ident, $bv:expr) => {
            match $bv {
                0 => $query::<Aabb> as Query,
                1 => $query::<Obb>,
                2 => $query::<Rss>,
                3 => $query::<Kios>,
                4 => $query::<Obbrss>,
                5 => $query::<Kdop<16>>,
                6 => $query::<Kdop<18>>,
                7 => $query::<Kdop<24>>,
                _ => unreachable!("volume index"),
            }
        };
    }

    #[test]
    fn collide_matches_reference() {
        let (meshes, shapes, cases) = (meshes(), shapes(), cases());
        for row in data::COLLIDE {
            per_bv!(collide, at(row[0]))(row, &meshes, &shapes, &cases);
        }
    }

    #[test]
    fn distance_matches_reference() {
        let (meshes, shapes, cases) = (meshes(), shapes(), cases());
        for row in data::DISTANCE {
            per_bv!(distance, at(row[0]))(row, &meshes, &shapes, &cases);
        }
    }

    #[test]
    fn front_list_restart_finds_the_same_collisions() {
        let (meshes, cases) = (meshes(), cases());
        let (m1, m2) = (build::<Obbrss>(&meshes[0]), build::<Obbrss>(&meshes[1]));
        let rows = data::COLLIDE.iter().filter(|r| at(r[0]) == 4);
        for (c, row) in rows
            .map(|r| (&cases[at(r[1])], r))
            .filter(|(c, _)| c.shape.is_none())
        {
            let mut request = CollisionRequest::with_flag(CollisionRequestFlag::CONTACT, 1000);
            request.security_margin = c.security_margin;
            let mut front = BvhFrontList::new();
            for pass in 0..2 {
                let mut result = CollisionResult::default();
                let mut node = MeshCollisionTraversalNode::<Obbrss, Oriented>::new(
                    &m1,
                    &c.tf1,
                    &m2,
                    &c.tf2,
                    &request,
                    &mut result,
                )
                .expect("triangle meshes");
                traversal::collide(&mut node, Some(&mut front), true).expect("collision");
                assert_eq!(
                    result.is_collision(),
                    row[2] > 0.0,
                    "case {} pass {pass}",
                    row[1]
                );
                assert_ne!(front.len(), 0);
            }
        }
    }

    fn shape_bvs<S>(s: &S, row: &[f64])
    where
        S: ComputeBv<Aabb> + ComputeBv<Kdop<16>> + ComputeBv<Kdop<18>> + ComputeBv<Kdop<24>>,
    {
        let what = format!("shape {} normal {:?}", row[0], &row[1..4]);
        let id = Transform3s::identity();
        let aabb: Aabb = s.compute_bv(&id).expect("volume");
        let mut got: Vec<f64> = aabb.min.iter().chain(aabb.max.iter()).copied().collect();
        let k16: Kdop<16> = s.compute_bv(&id).expect("volume");
        let k18: Kdop<18> = s.compute_bv(&id).expect("volume");
        let k24: Kdop<24> = s.compute_bv(&id).expect("volume");
        got.extend((0..16).map(|i| k16.dist(i)));
        got.extend((0..18).map(|i| k18.dist(i)));
        got.extend((0..24).map(|i| k24.dist(i)));
        assert_eq!(got.as_slice(), &row[5..], "{what}");
    }

    #[test]
    fn half_space_and_plane_volumes_match_reference() {
        for row in data::SHAPE_BVS {
            let n = Vec3s::from_column_slice(&row[1..4]);
            if row[0] == 0.0 {
                shape_bvs(&Halfspace::new(n, row[4]), row);
            } else {
                shape_bvs(&Plane::new(n, row[4]), row);
            }
        }
    }
}
