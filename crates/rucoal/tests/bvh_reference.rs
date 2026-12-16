//! BVH models against reference values from the C++ library.
//!
//! `data/bvh_reference.rs` was generated once from the reference library 3.0.3; do not edit it.
//! It holds the meshes and one row per case, matrices row-major:
//!
//! - `MESHES`: number of vertices and triangles, vertices, triangles, replaced vertices,
//!   updated vertices.
//! - `HIERARCHIES`: mesh, bv (AABB, OBB, RSS, kIOS, OBBRSS, KDOP16, KDOP18, KDOP24), split
//!   (mean, median, center), stage, number of nodes, per node first child, first primitive,
//!   number of primitives and bounding volume, number of primitives, primitive indices.
//!   Stages: 0 built, 1 parent relative, 2 and 3 replaced and refitted bottom-up and
//!   top-down, 4 updated and refitted bottom-up, 5 updated and rebuilt.
//! - `MASS`: mesh, local AABB, its center and radius, volume, COM, inertia, inertia at COM.
//! - `EXTRACT`: mesh, pose rotation and translation, AABB, found, then if found number of
//!   vertices and triangles, vertices, triangles, number of nodes.
//!
//! Volumes are flat as `Flat` writes them. Hierarchies are compared node by node: tree
//! links and primitive order exactly, volumes to `TOL`.

use rucoal::bv::aabb::Aabb;
use rucoal::bv::kdop::Kdop;
use rucoal::bv::kios::Kios;
use rucoal::bv::obb::Obb;
use rucoal::bv::obbrss::Obbrss;
use rucoal::bv::rss::Rss;
use rucoal::bvh::bvh_utility::bvh_extract;
use rucoal::bvh::{Bv, BvhModel, SplitMethodType};
use rucoal::math::{Matrix3s, Transform3s, Triangle, Vec3s};
use rucoal::shape::geometric_shapes_utility::MassProperties;

#[expect(clippy::unreadable_literal, reason = "generated round-trip values")]
#[rustfmt::skip]
#[path = "data/bvh_reference.rs"]
mod data;

const TOL: f64 = 1e-12;

/// Flat values of a bounding volume in the data's layout: AABB min, max; OBB axes, center,
/// extents; RSS axes, center, two lengths, radius; OBBRSS both; kIOS number of spheres,
/// the used spheres (center, radius), OBB; k-DOP its distances.
trait Flat {
    fn flat(&self, out: &mut Vec<f64>);
}

fn v3(out: &mut Vec<f64>, v: &Vec3s) {
    out.extend(v.iter());
}

fn m3(out: &mut Vec<f64>, m: &Matrix3s) {
    out.extend((0..9).map(|k| m[(k / 3, k % 3)]));
}

impl Flat for Aabb {
    fn flat(&self, out: &mut Vec<f64>) {
        v3(out, &self.min);
        v3(out, &self.max);
    }
}

impl Flat for Obb {
    fn flat(&self, out: &mut Vec<f64>) {
        m3(out, &self.axes);
        v3(out, &self.to);
        v3(out, &self.extent);
    }
}

impl Flat for Rss {
    fn flat(&self, out: &mut Vec<f64>) {
        m3(out, &self.axes);
        v3(out, &self.tr);
        out.extend([self.length[0], self.length[1], self.radius]);
    }
}

impl Flat for Obbrss {
    fn flat(&self, out: &mut Vec<f64>) {
        self.obb.flat(out);
        self.rss.flat(out);
    }
}

impl Flat for Kios {
    #[expect(clippy::cast_precision_loss, reason = "small sphere count")]
    fn flat(&self, out: &mut Vec<f64>) {
        out.push(self.num_spheres as f64);
        for s in &self.spheres[..self.num_spheres] {
            v3(out, &s.o);
            out.push(s.r);
        }
        self.obb.flat(out);
    }
}

impl<const N: usize> Flat for Kdop<N> {
    fn flat(&self, out: &mut Vec<f64>) {
        out.extend((0..N).map(|i| self.dist(i)));
    }
}

/// A generated mesh: triangles empty for a point cloud.
struct Mesh {
    vertices: Vec<Vec3s>,
    triangles: Vec<Triangle>,
    replaced: Vec<Vec3s>,
    updated: Vec<Vec3s>,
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
            let points = |at: usize| -> Vec<Vec3s> {
                (0..nv)
                    .map(|i| Vec3s::from_column_slice(&r[at + 3 * i..at + 3 * i + 3]))
                    .collect()
            };
            let t0 = 2 + 3 * nv;
            Mesh {
                vertices: points(2),
                triangles: (0..nt)
                    .map(|i| {
                        let t = &r[t0 + 3 * i..];
                        Triangle::new(t[0] as usize, t[1] as usize, t[2] as usize)
                    })
                    .collect(),
                replaced: points(t0 + 3 * nt),
                updated: points(t0 + 3 * nt + 3 * nv),
            }
        })
        .collect()
}

fn build<BV: Bv>(mesh: &Mesh, split: SplitMethodType) -> BvhModel<BV> {
    let mut m = BvhModel::<BV>::new();
    m.split_method = split;
    assert!(m.begin_model(0, 0).is_ok());
    let r = if mesh.triangles.is_empty() {
        m.base.add_sub_model_points(&mesh.vertices)
    } else {
        m.base.add_sub_model(&mesh.vertices, &mesh.triangles)
    };
    assert!(r.is_ok());
    assert!(m.end_model().is_ok());
    m
}

/// Flat nodes and primitive order in the data's layout.
#[expect(clippy::cast_precision_loss, reason = "small counts and indices")]
fn nodes<BV: Bv + Flat>(m: &BvhModel<BV>) -> Vec<f64> {
    let mut out = vec![m.get_num_bvs() as f64];
    for n in m.bvs() {
        out.extend([
            n.base.first_child as f64,
            n.base.first_primitive as f64,
            n.base.num_primitives as f64,
        ]);
        n.bv.flat(&mut out);
    }
    out.push(m.primitive_indices().len() as f64);
    out.extend(m.primitive_indices().iter().map(|&i| i as f64));
    out
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "generated indices"
)]
const fn index(x: f64) -> usize {
    x as usize
}

fn check<BV: Bv + Flat>(mesh: &Mesh, row: &[f64]) {
    let split = [
        SplitMethodType::Mean,
        SplitMethodType::Median,
        SplitMethodType::BvCenter,
    ][index(row[2])];
    let stage = index(row[3]);
    let mut m = build::<BV>(mesh, split);
    match stage {
        1 => m.make_parent_relative(),
        2 | 3 => {
            assert!(m.base.begin_replace_model().is_ok());
            assert!(m.base.replace_sub_model(&mesh.replaced).is_ok());
            assert!(m.end_replace_model(true, stage == 2).is_ok());
        }
        4 | 5 => {
            assert!(m.base.begin_update_model().is_ok());
            assert!(m.base.update_sub_model(&mesh.updated).is_ok());
            assert!(m.end_update_model(stage == 4, true).is_ok());
        }
        _ => {}
    }
    let got = nodes(&m);
    let want = &row[4..];
    let what = format!(
        "mesh {} bv {} split {} stage {stage}",
        row[0], row[1], row[2]
    );
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= TOL, "{what} value {i}: got {g}, want {w}");
    }
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "generated indices"
)]
fn hierarchies_match_reference() {
    let meshes = meshes();
    for row in data::HIERARCHIES {
        let mesh = &meshes[row[0] as usize];
        match row[1] as usize {
            0 => check::<Aabb>(mesh, row),
            1 => check::<Obb>(mesh, row),
            2 => check::<Rss>(mesh, row),
            3 => check::<Kios>(mesh, row),
            4 => check::<Obbrss>(mesh, row),
            5 => check::<Kdop<16>>(mesh, row),
            6 => check::<Kdop<18>>(mesh, row),
            _ => check::<Kdop<24>>(mesh, row),
        }
    }
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "generated indices"
)]
fn local_aabb_and_mass_match_reference() {
    let meshes = meshes();
    for row in data::MASS {
        let mut m = build::<Obbrss>(&meshes[row[0] as usize], SplitMethodType::Mean);
        m.base.compute_local_aabb();
        let mut got = Vec::new();
        m.base.aabb_local.flat(&mut got);
        v3(&mut got, &m.base.aabb_center);
        got.push(m.base.aabb_radius);
        got.push(m.base.compute_volume());
        v3(&mut got, &m.base.compute_com());
        m3(&mut got, &m.base.compute_moment_of_inertia());
        m3(&mut got, &m.base.compute_moment_of_inertia_related_to_com());
        let want = &row[1..];
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= TOL,
                "mesh {} value {i}: got {g}, want {w}",
                row[0]
            );
        }
    }
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "generated counts and indices"
)]
fn extract_matches_reference() {
    let meshes = meshes();
    for row in data::EXTRACT {
        let m = build::<Obbrss>(&meshes[row[0] as usize], SplitMethodType::Mean);
        let rot = Matrix3s::from_row_slice(&row[1..10]);
        let pose = Transform3s::new(rot, Vec3s::from_column_slice(&row[10..13]));
        let aabb = Aabb {
            min: Vec3s::from_column_slice(&row[13..16]),
            max: Vec3s::from_column_slice(&row[16..19]),
        };
        let got = bvh_extract(&m, &pose, &aabb).map(|e| {
            let mut out = vec![e.base.num_vertices() as f64, e.base.num_tris() as f64];
            e.base.vertices().iter().for_each(|v| v3(&mut out, v));
            for t in e.base.triangles() {
                out.extend([t[0] as f64, t[1] as f64, t[2] as f64]);
            }
            out.push(e.get_num_bvs() as f64);
            out
        });
        assert_eq!(got.is_some(), row[19] != 0.0, "found");
        if let Some(got) = got {
            assert_eq!(got, &row[20..]);
        }
    }
}
