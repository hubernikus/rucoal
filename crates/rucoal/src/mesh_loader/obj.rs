//! Wavefront OBJ reader.
//!
//! Port of assimp's `ObjFileParser.cpp` and `ObjFileImporter.cpp` for geometry: vertex
//! positions, faces, lines and points, split into meshes by `o`, `g` and `usemtl`.
//! Like assimp, every face corner gets its own vertex; joining them is left to the
//! post-processing. Parsing quirks are kept, e.g. a coordinate written as `.5` does not
//! count as a number, so `v .5 0 0` defines no vertex.
//!
//! Copyright (c) 2006-2026, assimp team; BSD-3-Clause, see `THIRD_PARTY_NOTICES` at the repository root.

use super::fast_atof::{at, fast_atof, starts_with_ignore_case};
use super::post_process::{Mesh, Node, Vec3f};

/// Smallest file size the importer accepts, in bytes.
const MIN_SIZE: usize = 16;

/// Largest size of the buffer lines are parsed from, in bytes.
const LINE_BUFFER_SIZE: usize = 1 << 24;

/// Object name used for faces before any `o` or `g`.
const DEFAULT_OBJECT_NAME: &str = "defaultobject";

fn is_line_end(c: u8) -> bool {
    matches!(c, b'\r' | b'\n' | 0 | 0x0c)
}

fn is_space(c: u8) -> bool {
    c == b' ' || c == b'\t'
}

fn is_space_or_newline(c: u8) -> bool {
    is_space(c) || is_line_end(c)
}

/// Primitive kind of a face statement.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Polygon,
    Line,
    Point,
}

struct Face {
    kind: Kind,
    /// Vertex indices, resolved but not yet range checked.
    vertices: Vec<i64>,
}

struct ObjMesh {
    name: String,
    faces: Vec<Face>,
    material: Option<String>,
}

struct Object {
    name: String,
    meshes: Vec<usize>,
}

/// Parser state: everything read so far and the current object, mesh, material and group.
#[derive(Default)]
struct Model {
    vertices: Vec<Vec3f>,
    objects: Vec<Object>,
    meshes: Vec<ObjMesh>,
    current_object: Option<usize>,
    current_mesh: Option<usize>,
    current_material: Option<String>,
    active_group: String,
    has_texture_coords: bool,
    normal_count: usize,
}

/// Splits `data` into lines, each ending in `\n`, joining lines that end in a backslash.
///
/// Every `\r`, `\n`, `\f` and NUL ends a line, so `\r\n` also yields an empty line.
/// The byte after a joined line break is always kept, even a line end, so a continuation
/// followed by an empty line swallows the line after it.
fn data_lines(data: &[u8]) -> Vec<Vec<u8>> {
    let mut lines = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        let mut line = Vec::new();
        while pos < data.len() {
            let c = data[pos];
            if c == b'\\' && is_line_end(at(data, pos + 1)) {
                pos += 1;
                while pos < data.len() && data[pos] != b'\n' {
                    pos += 1;
                }
                pos += 1;
                if let Some(&kept) = data.get(pos) {
                    line.push(kept);
                    pos += 1;
                }
            } else if is_line_end(c) {
                break;
            } else {
                line.push(c);
                pos += 1;
            }
        }
        line.push(b'\n');
        pos += 1;
        lines.push(line);
    }
    lines
}

/// Skips blanks; true if a character other than a line end follows.
fn skip_spaces(s: &[u8], pos: &mut usize) -> bool {
    while *pos < s.len() && is_space(s[*pos]) {
        *pos += 1;
    }
    *pos < s.len() && !is_line_end(s[*pos])
}

/// Moves to the next blank or line end.
fn next_delimiter(s: &[u8], pos: &mut usize) {
    while *pos < s.len() && !is_space_or_newline(s[*pos]) {
        *pos += 1;
    }
}

/// Skips blanks, stopping at a line end.
fn next_word(s: &[u8], pos: &mut usize) {
    while *pos < s.len() && is_space(s[*pos]) {
        *pos += 1;
    }
}

/// Moves past the current word to the start of the next.
fn next_token(s: &[u8], pos: &mut usize) {
    next_delimiter(s, pos);
    next_word(s, pos);
}

/// The word at `pos`, up to a blank or line end.
fn word_at(s: &[u8], pos: usize) -> &[u8] {
    let mut end = pos;
    next_delimiter(s, &mut end);
    &s[pos.min(end)..end]
}

/// Copies the next word and moves past it.
fn copy_next_word(s: &[u8], pos: &mut usize) -> Vec<u8> {
    next_word(s, pos);
    if at(s, *pos) == b'\\' {
        *pos += 2;
        next_word(s, pos);
    }
    let start = (*pos).min(s.len());
    next_delimiter(s, pos);
    s[start..(*pos).max(start)].to_vec()
}

/// Reads the next word as a number.
fn next_float(s: &[u8], pos: &mut usize) -> Result<f32, String> {
    let mut word = copy_next_word(s, pos);
    word.push(0);
    fast_atof(&word)
}

/// Reads the next three words as numbers.
fn next_vec3(s: &[u8], pos: &mut usize) -> Result<Vec3f, String> {
    Ok([
        next_float(s, pos)?,
        next_float(s, pos)?,
        next_float(s, pos)?,
    ])
}

/// Number of numeric words before the line end or a comment.
///
/// A word counts if it starts with a digit or sign, or with `nan` or `inf`.
fn component_count(s: &[u8], mut pos: usize) -> usize {
    let mut count = 0;
    loop {
        if at(s, pos) == b'\\' && is_line_end(at(s, pos + 1)) {
            pos += 2;
        }
        if !skip_spaces(s, &mut pos) || s[pos] == b'#' {
            break;
        }
        let c = s[pos];
        if c.is_ascii_digit()
            || c == b'-'
            || c == b'+'
            || starts_with_ignore_case(s, pos, b"nan")
            || starts_with_ignore_case(s, pos, b"inf")
        {
            count += 1;
        }
        next_delimiter(s, &mut pos);
        if !skip_spaces(s, &mut pos) || s[pos] == b'#' {
            break;
        }
    }
    count
}

/// C `atoi`: optional sign and digits, saturating like `strtol` and truncated to `int`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "atoi truncates strtol's long to int"
)]
fn atoi(s: &[u8], mut pos: usize) -> i32 {
    let negative = at(s, pos) == b'-';
    if negative || at(s, pos) == b'+' {
        pos += 1;
    }
    let mut value: i64 = 0;
    while at(s, pos).is_ascii_digit() {
        let digit = i64::from(at(s, pos) - b'0');
        value = value.saturating_mul(10).saturating_add(digit);
        pos += 1;
    }
    (if negative { -value } else { value }) as i32
}

impl Model {
    fn create_mesh(&mut self, name: &str) {
        self.meshes.push(ObjMesh {
            name: name.to_owned(),
            faces: Vec::new(),
            material: None,
        });
        let id = self.meshes.len() - 1;
        self.current_mesh = Some(id);
        // A mesh created before any object is never part of the scene.
        if let Some(object) = self.current_object {
            self.objects[object].meshes.push(id);
        }
    }

    fn create_object(&mut self, name: &str) {
        self.objects.push(Object {
            name: name.to_owned(),
            meshes: Vec::new(),
        });
        self.current_object = Some(self.objects.len() - 1);
        self.create_mesh(name);
        if let (Some(material), Some(mesh)) = (&self.current_material, self.current_mesh) {
            self.meshes[mesh].material = Some(material.clone());
        }
    }

    /// True if faces with `material` need a new mesh: one mesh holds one material.
    fn needs_new_mesh(&self, material: &str) -> bool {
        let Some(mesh) = self.current_mesh.map(|m| &self.meshes[m]) else {
            return true;
        };
        mesh.material.as_deref().is_some_and(|m| m != material) && !mesh.faces.is_empty()
    }

    /// `v x y z`, `v x y z w` or `v x y z r g b`; other component counts define nothing.
    fn vertex(&mut self, line: &[u8], mut pos: usize) -> Result<(), String> {
        match component_count(line, pos) {
            3 => {
                let p = next_vec3(line, &mut pos)?;
                self.vertices.push(p);
            }
            4 => {
                let [x, y, z] = next_vec3(line, &mut pos)?;
                let w = next_float(line, &mut pos)?;
                if w == 0.0 {
                    return Err(
                        "OBJ: Invalid component in homogeneous vector (Division by zero)"
                            .to_owned(),
                    );
                }
                self.vertices.push([x / w, y / w, z / w]);
            }
            6 => {
                let p = next_vec3(line, &mut pos)?;
                next_vec3(line, &mut pos)?;
                self.vertices.push(p);
            }
            _ => {}
        }
        Ok(())
    }

    /// `f`, `l` or `p` statement; only the vertex index before the first `/` of each corner
    /// is kept. Indices are 1-based, negative ones count back from the last vertex.
    fn face(&mut self, s: &[u8], kind: Kind) -> Result<(), String> {
        let mut pos = 0;
        next_token(s, &mut pos);
        if pos >= s.len() || s[pos] == 0 {
            return Ok(());
        }
        let vertex_count = i64::try_from(self.vertices.len()).unwrap_or(i64::MAX);
        let mut vertices = Vec::new();
        let mut slot = 0;
        while pos < s.len() {
            let c = s[pos];
            if is_line_end(c) || c == b'#' {
                break;
            }
            let mut step = 1;
            if c == b'/' {
                slot += 1;
            } else if is_space_or_newline(c) || c == 0x0b {
                slot = 0;
            } else {
                let value = atoi(s, pos);
                if value < 0 {
                    step += 1;
                }
                let mut rest = value / 10;
                while rest != 0 {
                    step += 1;
                    rest /= 10;
                }
                if value == 0 {
                    return Err("OBJ: Invalid face index.".to_owned());
                }
                // Without texture coordinates, `v/n` gives the normal in the second slot.
                if slot == 1 && !self.has_texture_coords && self.normal_count > 0 {
                    slot = 2;
                }
                if slot > 2 {
                    // An unsupported token skips to the next line of the buffer, which holds
                    // the tail of an earlier, longer line or zeros, and goes on parsing there.
                    while pos + 1 < s.len() && !is_line_end(s[pos]) {
                        pos += 1;
                    }
                    pos = (pos + 1).min(s.len());
                    next_word(s, &mut pos);
                }
                if slot == 0 {
                    vertices.push(if value > 0 {
                        i64::from(value) - 1
                    } else {
                        vertex_count + i64::from(value)
                    });
                }
            }
            pos += step;
        }
        if vertices.is_empty() {
            return Ok(());
        }
        if self.current_object.is_none() {
            self.create_object(DEFAULT_OBJECT_NAME);
        }
        if self.current_mesh.is_none() {
            self.create_mesh(DEFAULT_OBJECT_NAME);
        }
        if let Some(mesh) = self.current_mesh {
            self.meshes[mesh].faces.push(Face { kind, vertices });
        }
        Ok(())
    }

    /// `usemtl name`: a new material starts a new mesh once the current one has faces.
    fn use_material(&mut self, s: &[u8]) {
        let mut pos = 0;
        next_token(s, &mut pos);
        let rest = &s[pos.min(s.len())..];
        let end = rest
            .iter()
            .position(|&c| is_line_end(c))
            .unwrap_or(rest.len());
        let name = String::from_utf8_lossy(rest[..end].trim_ascii()).into_owned();
        if name.is_empty() || self.current_material.as_deref() == Some(name.as_str()) {
            return;
        }
        self.current_material = Some(name.clone());
        if self.needs_new_mesh(&name) {
            let mesh_name = if self.active_group.is_empty() {
                name.clone()
            } else {
                self.active_group.clone()
            };
            self.create_mesh(&mesh_name);
        }
        if let Some(mesh) = self.current_mesh {
            self.meshes[mesh].material = Some(name);
        }
    }

    /// `g name`: a group change starts a new object.
    fn group(&mut self, s: &[u8]) {
        let mut pos = 0;
        next_token(s, &mut pos);
        let rest = &s[pos.min(s.len())..];
        let end = rest
            .iter()
            .position(|&c| is_line_end(c))
            .unwrap_or(rest.len());
        let name = String::from_utf8_lossy(&rest[..end]).into_owned();
        if self.active_group != name {
            self.create_object(&name);
            self.active_group = name;
        }
    }

    /// `o name`: continues the object of that name or starts a new one.
    fn object(&mut self, s: &[u8]) {
        let mut pos = 0;
        next_token(s, &mut pos);
        let name = String::from_utf8_lossy(word_at(s, pos)).into_owned();
        if name.is_empty() {
            return;
        }
        self.current_object = self.objects.iter().position(|o| o.name == name);
        if self.current_object.is_none() {
            self.create_object(&name);
        }
    }

    /// Parses one line.
    fn line(&mut self, s: &[u8]) -> Result<(), String> {
        match at(s, 0) {
            b'v' => match at(s, 1) {
                b' ' | b'\t' => self.vertex(s, 1)?,
                b't' => match component_count(s, 2) {
                    n @ (2 | 3) => {
                        let mut pos = 2;
                        for _ in 0..n {
                            next_float(s, &mut pos)?;
                        }
                        self.has_texture_coords = true;
                    }
                    _ => return Err("OBJ: Invalid number of components".to_owned()),
                },
                b'n' => {
                    next_vec3(s, &mut 2)?;
                    self.normal_count += 1;
                }
                _ => {}
            },
            b'f' => self.face(s, Kind::Polygon)?,
            b'l' => self.face(s, Kind::Line)?,
            b'p' => self.face(s, Kind::Point)?,
            b'u' if word_at(s, 0) == b"usemtl" => self.use_material(s),
            b'g' => self.group(s),
            b'o' => self.object(s),
            _ => {}
        }
        Ok(())
    }

    /// Converts a mesh into one vertex per face corner, with lines and points split into
    /// faces of two and one vertices.
    ///
    /// The vertex slots are counted first: one per polygon corner and point, two per line
    /// segment. A line of one vertex has no segment but still takes a slot, so it overruns them.
    fn topology(&self, mesh: &ObjMesh) -> Result<Mesh, String> {
        let slots: usize = mesh
            .faces
            .iter()
            .map(|f| match f.kind {
                Kind::Line => 2 * f.vertices.len().saturating_sub(1),
                Kind::Polygon | Kind::Point => f.vertices.len(),
            })
            .sum();
        if slots == 0 {
            return Err("OBJ: no vertices".to_owned());
        }
        let mut used = 0;
        let mut out = Mesh {
            name: mesh.name.clone(),
            ..Mesh::default()
        };
        for face in &mesh.faces {
            let mut corners = Vec::with_capacity(face.vertices.len());
            for (k, &v) in face.vertices.iter().enumerate() {
                let position = usize::try_from(v)
                    .ok()
                    .and_then(|v| self.vertices.get(v))
                    .ok_or("OBJ: vertex index out of range")?;
                corners.push(*position);
                let inner = face.kind == Kind::Line && k > 0 && k + 1 < face.vertices.len();
                used += 1 + usize::from(inner);
                if used > slots {
                    return Err("OBJ: bad vertex index".to_owned());
                }
            }
            let mut push = |points: &[Vec3f]| {
                let first = out.vertices.len();
                out.vertices.extend_from_slice(points);
                out.faces.push((first..first + points.len()).collect());
            };
            match face.kind {
                Kind::Polygon => push(&corners),
                Kind::Line => corners.windows(2).for_each(&mut push),
                Kind::Point => corners.chunks(1).for_each(&mut push),
            }
        }
        Ok(out)
    }
}

/// Reads an OBJ file from its bytes into one node per object.
pub(super) fn read(data: &[u8]) -> Result<Vec<Node>, String> {
    if data.len() < MIN_SIZE {
        return Err("OBJ-file is too small.".to_owned());
    }
    let mut model = Model::default();
    let mut in_cstype = false;
    let mut buffer = Vec::new();
    for (n, line) in data_lines(data).iter().enumerate() {
        // Every line is parsed from one reused buffer of the file size, so past the line end
        // lie the zeros or the tail of an earlier, longer line.
        buffer.resize(data.len().min(LINE_BUFFER_SIZE).max(line.len()), 0);
        buffer[..line.len()].copy_from_slice(line);
        let line = if n == 0 && line.starts_with(&[0xef, 0xbb, 0xbf]) {
            &buffer[3..]
        } else {
            &buffer[..]
        };
        // Free-form curve and surface blocks are skipped up to their `end`.
        if in_cstype {
            if at(line, 0) == b'e' {
                in_cstype = word_at(line, 0) != b"end";
            }
            continue;
        }
        if at(line, 0) == b'c' {
            in_cstype = word_at(line, 0) == b"cstype";
            continue;
        }
        model.line(line)?;
    }
    if model.objects.is_empty() {
        // Vertices without faces form a point cloud, which the post-processing removes.
        return if model.vertices.is_empty() {
            Ok(Vec::new())
        } else if (1..model.vertices.len()).contains(&model.normal_count) {
            Err("OBJ: vertex normal index out of range".to_owned())
        } else {
            Err("No meshes remaining".to_owned())
        };
    }
    model
        .objects
        .iter()
        .map(|object| {
            object
                .meshes
                .iter()
                .map(|&m| &model.meshes[m])
                .filter(|m| !m.faces.is_empty())
                .map(|m| model.topology(m))
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_str(s: &str) -> Result<Vec<Node>, String> {
        read(s.as_bytes())
    }

    fn face_sizes(nodes: &[Node]) -> Vec<Vec<Vec<usize>>> {
        nodes
            .iter()
            .map(|n| {
                n.iter()
                    .map(|m| m.faces.iter().map(Vec::len).collect())
                    .collect()
            })
            .collect()
    }

    #[test]
    fn corners_get_their_own_vertices() {
        let nodes = read_str("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3 4\nf -4 -3 -1\n")
            .unwrap_or_default();
        assert_eq!(nodes.len(), 1);
        let m = &nodes[0][0];
        assert_eq!(m.vertices.len(), 7);
        assert_eq!(m.vertices[6], [0.0, 0.0, 1.0]);
        assert_eq!(m.faces, [vec![0, 1, 2, 3], vec![4, 5, 6]]);
    }

    #[test]
    fn objects_groups_and_materials_split_meshes() {
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl a\nf 1 2 3\nusemtl b\nf 1 2 3\n\
                    o x\nf 1 2 3\ng y\nf 1 2 3\nl 1 2 3\no x\np 1 2\n";
        let nodes = read_str(text).unwrap_or_default();
        // defaultobject: meshes a and b; x: one mesh; y: one mesh with the face, the two
        // line segments and the points, since reopening x keeps y's mesh current.
        assert_eq!(
            face_sizes(&nodes),
            [
                vec![vec![3], vec![3]],
                vec![vec![3]],
                vec![vec![3, 2, 2, 1, 1]]
            ]
        );
    }

    #[test]
    fn keeps_the_reference_quirks() {
        let text = "v .5 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n f 9 9 9\nf 1 2 3\r\nv 0 0 0 2\n";
        let nodes = read_str(text).unwrap_or_default();
        assert_eq!(
            nodes[0][0].vertices,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        );
        let slashes = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nf 1/1/1 2//1 3/1\n";
        assert_eq!(
            face_sizes(&read_str(slashes).unwrap_or_default()),
            [vec![vec![3]]]
        );
        let continued = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 \\\n3\n";
        assert_eq!(
            face_sizes(&read_str(continued).unwrap_or_default()),
            [vec![vec![3]]]
        );
    }

    #[test]
    fn a_continuation_keeps_the_next_byte_even_a_line_end() {
        // The empty line after the backslash joins the face, which then ends at its `\n`;
        // the out-of-range face after it is swallowed.
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3 \\\n\nf 1 2 9\n";
        assert_eq!(
            face_sizes(&read_str(text).unwrap_or_default()),
            [vec![vec![3]]]
        );
    }

    #[test]
    fn vertex_slots_and_normals_fail_like_the_reference() {
        let err = |s: &str| read_str(s).err().unwrap_or_default();
        // A one-vertex line takes a slot it did not count.
        assert_eq!(
            err("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\nl 1\n"),
            "OBJ: bad vertex index"
        );
        // A mesh without slots fails before its indices are checked.
        assert_eq!(err("v 0 0 0\nv 1 0 0\nl 9\n"), "OBJ: no vertices");
        // A point cloud needs a normal per vertex once it has any.
        assert_eq!(
            err("v 0 0 0\nv 1 0 0\nvn 0 0 1\n"),
            "OBJ: vertex normal index out of range"
        );
    }

    #[test]
    fn an_unsupported_face_token_reads_on_in_an_earlier_line() {
        // With normals but no texture coordinates, `3/1/1` has a third slot. The face goes
        // on past its line end in the tail of the comment, `9 4`: it steps over `9` and
        // reads `4`.
        let text = "vn 0 0 1\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n#2345678901  9 4\nf 1 2 3/1/1\n";
        assert_eq!(
            face_sizes(&read_str(text).unwrap_or_default()),
            [vec![vec![4]]]
        );
    }

    #[test]
    fn reports_errors_like_the_reference() {
        let err = |s: &str| read_str(s).err().unwrap_or_default();
        assert_eq!(err("v 0 0 0"), "OBJ-file is too small.");
        assert_eq!(
            err("v 0 0 0\nv 1 0 0\nf 0 1 2\n"),
            "OBJ: Invalid face index."
        );
        assert_eq!(
            err("v 0 0 0\nv 1 0 0\nf 1 2 3\n"),
            "OBJ: vertex index out of range"
        );
        assert_eq!(err("v 0 0 0\nv 1 0 0\nv 0 1 0\n"), "No meshes remaining");
        assert_eq!(
            err("v 0 0 0 0\nv 1 0 0\n"),
            "OBJ: Invalid component in homogeneous vector (Division by zero)"
        );
        assert_eq!(
            err("v 0 0 0\nvt 1 2 3 4\n"),
            "OBJ: Invalid number of components"
        );
        assert_eq!(read_str("# only a comment\n"), Ok(Vec::new()));
    }
}
