//! Convex hulls, neighbours and mass properties against reference values generated
//! by `data/gen_convex.py`.
//!
//! Hulls may list vertices and planes in another order, so they are compared as sets.

use std::sync::Arc;

use rucoal::math::{Matrix3s, Triangle, Vec3s};
use rucoal::shape::ConvexBase;
use rucoal::shape::convex::Convex;
use rucoal::shape::geometric_shapes_utility::MassProperties;

/// Expected hull of `points`.
struct HullCase {
    name: &'static str,
    keep_triangles: bool,
    points: &'static [[f64; 3]],
    vertices: &'static [[f64; 3]],
    neighbors: &'static [&'static [u32]],
    /// Outward unit normal and offset, `n . x + offset = 0`.
    planes: &'static [[f64; 4]],
    /// Volume, centre of mass and inertia about the origin.
    mass: Option<(f64, [f64; 3], [[f64; 3]; 3])>,
}

mod data {
    #![expect(clippy::unreadable_literal, reason = "generated reference values")]
    use super::HullCase;
    include!("data/convex_ref.rs");
}

const TOL: f64 = 1e-12;

fn matrix(rows: [[f64; 3]; 3]) -> Matrix3s {
    Matrix3s::from_fn(|i, j| rows[i][j])
}

/// Index in `got` of each expected vertex.
fn match_vertices(case: &HullCase, got: &[Vec3s]) -> Vec<usize> {
    assert_eq!(
        got.len(),
        case.vertices.len(),
        "{}: vertex count",
        case.name
    );
    case.vertices
        .iter()
        .map(|v| {
            let v = Vec3s::from(*v);
            let found = got.iter().position(|g| (g - v).norm() <= TOL);
            assert!(found.is_some(), "{}: vertex {v:?} missing", case.name);
            found.unwrap_or_default()
        })
        .collect()
}

#[test]
fn hulls_match_reference() {
    for case in data::HULL_CASES {
        let points: Vec<Vec3s> = case.points.iter().map(|p| Vec3s::from(*p)).collect();
        let hull = ConvexBase::convex_hull(&points, case.keep_triangles, None).unwrap();
        let what = format!("{} keep_triangles={}", case.name, case.keep_triangles);
        let base = &hull.base;
        let got = base.points.as_deref().unwrap();
        let to_got = match_vertices(case, got);

        // Neighbour sets are unique for merged faces and for simplicial hulls.
        let neighbors = base.neighbors.as_deref().unwrap();
        let simplicial = !case.name.starts_with("cube") && case.name != "box_grid";
        if !case.keep_triangles || simplicial {
            for (i, expected) in case.neighbors.iter().enumerate() {
                let mut want: Vec<usize> = expected.iter().map(|&n| to_got[n as usize]).collect();
                want.sort_unstable();
                let have: Vec<usize> = neighbors[to_got[i]].iter().map(|&n| n as usize).collect();
                assert_eq!(have, want, "{what}: neighbours of vertex {i}");
            }
        }

        assert_eq!(
            base.num_normals_and_offsets as usize,
            case.planes.len(),
            "{what}: plane count"
        );
        let normals = base.normals.as_deref().unwrap();
        let offsets = base.offsets.as_deref().unwrap();
        for plane in case.planes {
            let n = Vec3s::new(plane[0], plane[1], plane[2]);
            let found = normals
                .iter()
                .zip(offsets)
                .any(|(gn, go)| (gn - n).norm() <= TOL && (go - plane[3]).abs() <= TOL);
            assert!(found, "{what}: plane {plane:?} missing");
        }

        if let Some((volume, com, inertia)) = case.mass {
            assert_eq!(hull.num_polygons as usize, case.planes.len(), "{what}");
            assert!(
                (hull.compute_volume() - volume).abs() <= TOL,
                "{what}: volume"
            );
            assert!(
                (hull.compute_com() - Vec3s::from(com)).norm() <= TOL,
                "{what}: com"
            );
            let diff = hull.compute_moment_of_inertia() - matrix(inertia);
            assert!(diff.abs().max() <= TOL, "{what}: inertia");
        } else {
            assert!(hull.polygons.is_none(), "{what}");
        }
    }
}

#[test]
fn hull_triangles_point_outwards() {
    for case in data::HULL_CASES.iter().filter(|c| c.keep_triangles) {
        let points: Vec<Vec3s> = case.points.iter().map(|p| Vec3s::from(*p)).collect();
        let hull = ConvexBase::convex_hull(&points, true, None).unwrap();
        let pts = hull.base.points.as_deref().unwrap();
        for tri in hull.polygons.as_deref().unwrap() {
            let (a, b, c) = (pts[tri[0]], pts[tri[1]], pts[tri[2]]);
            let n = (b - a).cross(&(c - a));
            for p in pts {
                assert!(
                    n.dot(&(p - a)) <= TOL,
                    "{}: vertex outside a face",
                    case.name
                );
            }
        }
    }
}

#[test]
fn convex_from_triangles_matches_reference() {
    let points = Arc::new(data::TETRA_POINTS.iter().map(|p| Vec3s::from(*p)).collect());
    let tris = Arc::new(
        data::TETRA_TRIS
            .iter()
            .map(|t| Triangle::new(t[0], t[1], t[2]))
            .collect(),
    );
    let convex = Convex::new(points, tris).unwrap();
    let neighbors = convex.base.neighbors.as_deref().unwrap();
    assert_eq!(neighbors.len(), data::TETRA_NEIGHBORS.len());
    for (i, want) in data::TETRA_NEIGHBORS.iter().enumerate() {
        assert_eq!(&neighbors[i], *want);
    }
    assert!((convex.compute_volume() - data::TETRA_VOLUME).abs() <= TOL);
    assert!((convex.compute_com() - Vec3s::from(data::TETRA_COM)).norm() <= TOL);
    let diff = convex.compute_moment_of_inertia() - matrix(data::TETRA_INERTIA);
    assert!(diff.abs().max() <= TOL);
}
