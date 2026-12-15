//! Imported scene and the steps that turn its faces into an indexed triangle mesh.
//!
//! Ports of the assimp post-processing steps the mesh loader requests, run in assimp's order:
//! triangulation, degenerate face detection, removal of points and lines, joining of
//! identical vertices, and reordering of triangles for vertex cache locality.
//!
//! Copyright (c) 2006-2026, assimp team; BSD-3-Clause, see `THIRD_PARTY_NOTICES` at the repository root.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use super::earcut::earcut;

/// Single precision point, as the importers store vertex positions.
pub(super) type Vec3f = [f32; 3];

/// A mesh of an imported scene: vertex positions and faces of 1 to n vertex indices.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Mesh {
    pub(super) name: String,
    pub(super) vertices: Vec<Vec3f>,
    pub(super) faces: Vec<Vec<usize>>,
}

/// The meshes of one child of the scene root; the root itself holds no meshes.
pub(super) type Node = Vec<Mesh>;

/// Vertex cache size the triangle reordering optimizes for.
const CACHE_SIZE: u32 = 12;

/// Runs all steps on every mesh of `nodes`.
///
/// Fails like the reference loader on a mesh without faces or when no triangle is left.
pub(super) fn process(nodes: &mut [Node]) -> Result<(), String> {
    for mesh in nodes.iter_mut().flatten() {
        triangulate(mesh);
        find_degenerates(mesh);
    }
    sort_by_primitive_type(nodes)?;
    for mesh in nodes.iter_mut().flatten() {
        join_identical_vertices(mesh);
        improve_cache_locality(mesh);
    }
    Ok(())
}

/// Remembers the first vertex of the last emitted polygon, so that the next triangle
/// cannot be mistaken for a part of it.
struct NgonEncoder {
    last_first_index: Option<usize>,
}

impl NgonEncoder {
    /// Rotates `tri` if it starts at the last polygon's first vertex.
    fn encode_triangle(&mut self, tri: &mut [usize]) {
        if self.last_first_index == Some(tri[0]) {
            tri.rotate_right(1);
        }
        self.last_first_index = Some(tri[0]);
    }

    /// Fans both quad triangles from their opposite vertex if they start at the last
    /// polygon's first vertex.
    fn encode_quad(&mut self, tri1: &mut [usize; 3], tri2: &mut [usize; 3]) {
        if self.last_first_index == Some(tri1[0]) {
            tri1.rotate_right(1);
            tri2.rotate_left(1);
        }
        self.last_first_index = Some(tri1[0]);
    }
}

fn sub(a: Vec3f, b: Vec3f) -> Vec3f {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: Vec3f, b: Vec3f) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `v` scaled to unit length; a zero vector stays zero.
fn normalize(v: Vec3f) -> Vec3f {
    let l = dot(v, v).sqrt();
    if l == 0.0 {
        return v;
    }
    let inv = 1.0 / l;
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

/// Index of the concave corner of a quad, or 0 if it is convex.
fn concave_corner(vertices: &[Vec3f], quad: &[usize]) -> usize {
    (0..4)
        .find(|&i| {
            let v = vertices[quad[i]];
            let left = normalize(sub(vertices[quad[(i + 3) % 4]], v));
            let diag = normalize(sub(vertices[quad[(i + 2) % 4]], v));
            let right = normalize(sub(vertices[quad[(i + 1) % 4]], v));
            dot(left, diag).acos() + dot(right, diag).acos() > std::f32::consts::PI
        })
        .unwrap_or(0)
}

/// Newell normal of a polygon (not normalized).
fn newell_normal(points: &[Vec3f]) -> Vec3f {
    let n = points.len();
    let (mut xy, mut yz, mut zx) = (0.0_f32, 0.0_f32, 0.0_f32);
    for k in 0..n {
        let (low, mid, high) = (points[k], points[(k + 1) % n], points[(k + 2) % n]);
        xy += mid[0] * (high[1] - low[1]);
        yz += mid[1] * (high[2] - low[2]);
        zx += mid[2] * (high[0] - low[0]);
    }
    [yz, zx, xy]
}

/// Triangles of a polygon of more than four vertices, as indices into the polygon.
///
/// Projects the polygon onto the coordinate plane its normal is most aligned with, keeping
/// the winding, and cuts ears.
fn triangulate_polygon(vertices: &[Vec3f], face: &[usize]) -> Vec<usize> {
    let points: Vec<Vec3f> = face.iter().map(|&i| vertices[i]).collect();
    let n = newell_normal(&points);
    let (ax, ay, az) = (n[0].abs(), n[1].abs(), n[2].abs());
    let (mut ac, mut bc, mut inv) = (0, 1, n[2]);
    if ax > ay {
        if ax > az {
            (ac, bc, inv) = (1, 2, n[0]);
        }
    } else if ay > az {
        (ac, bc, inv) = (2, 0, n[1]);
    }
    if inv < 0.0 {
        std::mem::swap(&mut ac, &mut bc);
    }
    let ring: Vec<[f64; 2]> = points
        .iter()
        .map(|p| [f64::from(p[ac]), f64::from(p[bc])])
        .collect();
    earcut(&ring)
}

/// Splits faces of more than three vertices into triangles.
///
/// Quads are fanned from their concave corner, larger polygons are cut into ears. Only
/// meshes with such faces are touched; there, triangles may be rotated so that they are
/// not taken as part of the preceding polygon.
fn triangulate(mesh: &mut Mesh) {
    if !mesh.faces.iter().any(|f| f.len() > 3) {
        return;
    }
    let mut encoder = NgonEncoder {
        last_first_index: None,
    };
    let mut out = Vec::with_capacity(mesh.faces.len());
    for mut face in std::mem::take(&mut mesh.faces) {
        match face.len() {
            0..=2 => out.push(face),
            3 => {
                encoder.encode_triangle(&mut face);
                out.push(face);
            }
            4 => {
                let s = concave_corner(&mesh.vertices, &face);
                let mut first = [face[s], face[(s + 1) % 4], face[(s + 2) % 4]];
                let mut second = [face[s], face[(s + 2) % 4], face[(s + 3) % 4]];
                encoder.encode_quad(&mut first, &mut second);
                out.push(first.to_vec());
                out.push(second.to_vec());
            }
            _ => {
                for tri in triangulate_polygon(&mesh.vertices, &face)
                    .as_chunks::<3>()
                    .0
                {
                    let mut tri = vec![face[tri[0]], face[tri[1]], face[tri[2]]];
                    encoder.encode_triangle(&mut tri);
                    out.push(tri);
                }
            }
        }
    }
    mesh.faces = out;
}

/// Drops repeated vertex positions from faces, so degenerate triangles become lines or
/// points. Positions compare exactly, with `-0.0 == 0.0`.
#[expect(
    clippy::float_cmp,
    reason = "degenerate faces repeat a position exactly"
)]
fn find_degenerates(mesh: &mut Mesh) {
    for face in &mut mesh.faces {
        let mut i = 0;
        while i < face.len() {
            let mut limit = face.len();
            if face.len() > 4 {
                limit = limit.min(i + 2);
            }
            let mut t = i + 1;
            while t < limit {
                if mesh.vertices[face[i]] == mesh.vertices[face[t]] {
                    face.remove(t);
                    limit -= 1;
                } else {
                    t += 1;
                }
            }
            i += 1;
        }
    }
}

/// Removes point and line faces; meshes with nothing else are removed.
///
/// A mesh that keeps only part of its faces gets a new vertex array with one vertex per
/// triangle corner, in face order. A mesh with no faces at all is an error.
fn sort_by_primitive_type(nodes: &mut [Node]) -> Result<(), String> {
    if nodes.iter().all(Vec::is_empty) {
        return Ok(());
    }
    for node in nodes.iter_mut() {
        let mut kept = Vec::with_capacity(node.len());
        for mesh in std::mem::take(node) {
            if mesh.faces.is_empty() {
                return Err(format!("Mesh with invalid primitive type: {}", mesh.name));
            }
            let triangles = mesh.faces.iter().filter(|f| f.len() == 3).count();
            if triangles == mesh.faces.len() {
                kept.push(mesh);
            } else if triangles > 0 {
                let mut vertices = Vec::with_capacity(triangles * 3);
                let mut faces = Vec::with_capacity(triangles);
                for face in mesh.faces.iter().filter(|f| f.len() == 3) {
                    faces.push((vertices.len()..vertices.len() + 3).collect());
                    vertices.extend(face.iter().map(|&i| mesh.vertices[i]));
                }
                kept.push(Mesh {
                    name: mesh.name,
                    vertices,
                    faces,
                });
            }
        }
        *node = kept;
    }
    if nodes.iter().all(Vec::is_empty) {
        return Err("No meshes remaining".to_owned());
    }
    Ok(())
}

/// Hash key of a position: its bits, with `-0.0` taken as `0.0`.
fn position_key(v: Vec3f) -> [u32; 3] {
    v.map(|c| if c == 0.0 { 0 } else { c.to_bits() })
}

/// Merges vertices with the same position and drops unused ones.
///
/// Vertices keep the order of their first use in the vertex array, not in the faces.
/// Positions match by bits (`-0.0` equals `0.0`), so `NaN`s with equal bits merge too.
fn join_identical_vertices(mesh: &mut Mesh) {
    if mesh.vertices.is_empty() || mesh.faces.is_empty() {
        return;
    }
    let mut used = vec![false; mesh.vertices.len()];
    for &i in mesh.faces.iter().flatten() {
        used[i] = true;
    }
    let mut unique = Vec::with_capacity(mesh.vertices.len());
    let mut replace = vec![0; mesh.vertices.len()];
    let mut index_of = HashMap::with_capacity(mesh.vertices.len());
    for (a, &v) in mesh.vertices.iter().enumerate() {
        if !used[a] {
            continue;
        }
        replace[a] = match index_of.entry(position_key(v)) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                unique.push(v);
                *e.insert(unique.len() - 1)
            }
        };
    }
    mesh.vertices = unique;
    for i in mesh.faces.iter_mut().flatten() {
        *i = replace[*i];
    }
}

/// Reorders the triangle corners for a small post-transform vertex cache.
///
/// Port of assimp's Tipsify variant: fans around a vertex, emits its triangles and moves to
/// the candidate vertex most likely still cached. Triangles get new corners from the output
/// stream in order, so a triangle may start at another corner or take another's place.
/// Meshes of at most `CACHE_SIZE` vertices stay as they are.
fn improve_cache_locality(mesh: &mut Mesh) {
    let n = mesh.vertices.len();
    if mesh.faces.is_empty() || n <= CACHE_SIZE as usize {
        return;
    }
    // Vertex-triangle adjacency; `live` has one extra zero entry past the last vertex.
    let mut live = vec![0_u32; n + 1];
    for &v in mesh.faces.iter().flatten() {
        live[v] += 1;
    }
    let total: u32 = live.iter().sum();
    let mut offsets = Vec::with_capacity(n + 1);
    let mut sum = 0;
    for &count in &live {
        offsets.push(sum);
        sum += count as usize;
    }
    let mut adjacency = vec![0; total as usize];
    let mut cursor = offsets.clone();
    for (f, face) in mesh.faces.iter().enumerate() {
        for &v in face {
            adjacency[cursor[v]] = f;
            cursor[v] += 1;
        }
    }
    let triangle_counts = live.clone();

    let mut stamps = vec![0_u32; n];
    let mut emitted = vec![false; mesh.faces.len()];
    let mut dead_ends = Vec::new();
    let mut candidates = Vec::new();
    let mut out = Vec::with_capacity(mesh.faces.len() * 3);
    let mut stamp = CACHE_SIZE + 1;
    let mut fan = Some(0);
    let mut cursor_vertex = 1;
    while let Some(v) = fan {
        candidates.clear();
        let adjacent = &adjacency[offsets[v]..offsets[v] + triangle_counts[v] as usize];
        for &f in adjacent {
            if emitted[f] {
                continue;
            }
            for &dp in &mesh.faces[f] {
                if dp != v {
                    dead_ends.push(dp);
                    candidates.push(dp);
                    live[dp] -= 1;
                }
                out.push(dp);
                if stamp.wrapping_sub(stamps[dp]) > CACHE_SIZE {
                    stamps[dp] = stamp;
                    stamp += 1;
                }
            }
            emitted[f] = true;
        }
        live[v] = 0;

        // Next fan: the live candidate that stays in the cache longest after fanning.
        fan = None;
        let mut max_priority = -1_i64;
        for &dp in &candidates {
            if live[dp] > 0 {
                let age = stamp.wrapping_sub(stamps[dp]);
                let priority = if age + 2 * live[dp] <= CACHE_SIZE {
                    i64::from(age)
                } else {
                    0
                };
                if priority > max_priority {
                    max_priority = priority;
                    fan = Some(dp);
                }
            }
        }
        if fan.is_none() {
            while let Some(dp) = dead_ends.pop() {
                if live[dp] > 0 {
                    fan = Some(dp);
                    break;
                }
            }
        }
        if fan.is_none() {
            while cursor_vertex < n {
                cursor_vertex += 1;
                if live[cursor_vertex] > 0 {
                    fan = Some(cursor_vertex);
                    break;
                }
            }
        }
    }
    for (face, corners) in mesh.faces.iter_mut().zip(out.as_chunks::<3>().0) {
        face.copy_from_slice(corners);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh(vertices: &[Vec3f], faces: &[&[usize]]) -> Mesh {
        Mesh {
            name: "m".to_owned(),
            vertices: vertices.to_vec(),
            faces: faces.iter().map(|f| f.to_vec()).collect(),
        }
    }

    #[test]
    fn quads_fan_from_their_concave_corner() {
        let v = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [1.0, 0.5, 0.0],
        ];
        let mut m = mesh(&v, &[&[0, 1, 2, 3], &[3, 0, 1, 2]]);
        triangulate(&mut m);
        // The second quad would fan from the first quad's first vertex: it turns around.
        assert_eq!(m.faces, [[3, 0, 1], [3, 1, 2], [1, 3, 0], [1, 2, 3]]);
    }

    #[test]
    fn triangles_after_a_polygon_from_the_same_vertex_rotate() {
        let v = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let mut m = mesh(&v, &[&[0, 1, 2, 3], &[0, 2, 3]]);
        triangulate(&mut m);
        assert_eq!(m.faces, [vec![0, 1, 2], vec![0, 2, 3], vec![3, 0, 2]]);
    }

    #[test]
    fn degenerate_triangles_become_lines_and_are_removed() {
        let v = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-0.0, 0.0, 0.0],
        ];
        let mut nodes = vec![vec![mesh(&v, &[&[0, 1, 3], &[2, 1, 0]])]];
        find_degenerates(&mut nodes[0][0]);
        assert_eq!(nodes[0][0].faces, [vec![0, 1], vec![2, 1, 0]]);
        assert_eq!(sort_by_primitive_type(&mut nodes), Ok(()));
        // The remaining triangle gets its own corners in face order.
        assert_eq!(nodes[0][0].vertices, [v[2], v[1], v[0]]);
        assert_eq!(nodes[0][0].faces, [[0, 1, 2]]);
    }

    #[test]
    fn meshes_without_triangles_are_errors() {
        let v = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let mut lines = vec![vec![mesh(&v, &[&[0, 1]])]];
        assert_eq!(
            sort_by_primitive_type(&mut lines),
            Err("No meshes remaining".to_owned())
        );
        let mut empty = vec![vec![mesh(&v, &[])]];
        assert_eq!(
            sort_by_primitive_type(&mut empty),
            Err("Mesh with invalid primitive type: m".to_owned())
        );
        assert_eq!(sort_by_primitive_type(&mut []), Ok(()));
    }

    #[test]
    fn identical_vertices_join_in_array_order() {
        let v = [
            [9.0, 9.0, 9.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-0.0, 0.0, 0.0],
        ];
        let mut m = mesh(&v, &[&[2, 1, 3], &[4, 3, 1]]);
        join_identical_vertices(&mut m);
        assert_eq!(m.vertices, [v[1], v[2], v[3]]);
        assert_eq!(m.faces, [[1, 0, 2], [1, 2, 0]]);
    }

    #[test]
    fn small_meshes_keep_their_triangle_order() {
        let v = [[0.0; 3]; 12];
        let mut m = mesh(&v, &[&[0, 1, 2], &[3, 4, 5], &[1, 0, 6]]);
        improve_cache_locality(&mut m);
        assert_eq!(m.faces, [[0, 1, 2], [3, 4, 5], [1, 0, 6]]);
    }

    #[test]
    fn cache_locality_fans_around_vertices() {
        // A strip of 14 vertices: fanning starts at vertex 0 and walks along the strip.
        let v: Vec<Vec3f> = (0_u8..14).map(|k| [f32::from(k), 0.0, 0.0]).collect();
        let faces: Vec<Vec<usize>> = (0..12).rev().map(|k| vec![k, k + 1, k + 2]).collect();
        let mut m = Mesh {
            name: String::new(),
            vertices: v,
            faces,
        };
        improve_cache_locality(&mut m);
        let mut sorted: Vec<Vec<usize>> = m.faces.clone();
        for f in &mut sorted {
            f.sort_unstable();
        }
        assert_eq!(sorted[0], [0, 1, 2]);
        assert_eq!(sorted[1], [1, 2, 3]);
        assert_eq!(m.faces.len(), 12);
    }
}
