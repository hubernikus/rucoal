//! STL reader, binary and ASCII.
//!
//! Port of assimp's `STLLoader.cpp`: every facet gets its own three vertices; joining them
//! is left to the post-processing. An ASCII file may hold several solids, each its own mesh.
//!
//! Copyright (c) 2006-2026, assimp team; BSD-3-Clause, see `THIRD_PARTY_NOTICES` at the repository root.

use super::fast_atof::{at, fast_atoreal_move};
use super::post_process::{Mesh, Node, Vec3f};

/// Longest solid name.
const MAX_NAME_LEN: usize = 1024;

fn is_line_end(c: u8) -> bool {
    matches!(c, b'\r' | b'\n' | 0 | 0x0c)
}

fn is_space_or_newline(c: u8) -> bool {
    c == b' ' || c == b'\t' || is_line_end(c)
}

/// Skips blanks; true if a character other than a line end follows before `end`.
fn skip_spaces(s: &[u8], pos: &mut usize, end: usize) -> bool {
    while *pos < end && matches!(at(s, *pos), b' ' | b'\t') {
        *pos += 1;
    }
    *pos < end && !is_line_end(at(s, *pos))
}

/// Skips blanks and line breaks; true if a character other than NUL follows before `end`.
fn skip_spaces_and_line_end(s: &[u8], pos: &mut usize, end: usize) -> bool {
    while *pos < end && matches!(at(s, *pos), b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
    *pos < end && at(s, *pos) != 0
}

fn starts_with(s: &[u8], pos: usize, word: &[u8]) -> bool {
    s.get(pos..pos + word.len()) == Some(word)
}

/// True if `size` matches the size a binary file with the facet count in its header has.
fn is_binary(s: &[u8], size: usize) -> bool {
    if size < 84 {
        return false;
    }
    let count = s
        .get(80..84)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u32::from_le_bytes);
    usize::try_from(count.wrapping_mul(50).wrapping_add(84)) == Ok(size)
}

/// True if the `size` bytes at `start` are not binary and begin with `solid`.
fn is_ascii(s: &[u8], start: usize, size: usize) -> bool {
    if is_binary(s.get(start..).unwrap_or_default(), size) {
        return false;
    }
    let end = start + size;
    let mut pos = start;
    if !skip_spaces(s, &mut pos, end) || pos + 5 >= end {
        return false;
    }
    starts_with(s, pos, b"solid")
}

/// Reads an STL file from its bytes; `path` names it in errors.
pub(super) fn read(path: &str, mut data: Vec<u8>) -> Result<Vec<Node>, String> {
    let size = data.len();
    if size == 0 {
        return Err("File is empty".to_owned());
    }
    if size < 8 {
        return Err("File is too small".to_owned());
    }
    if data.starts_with(&[0xef, 0xbb, 0xbf]) {
        data.drain(..3);
    }
    data.push(0);
    if is_binary(&data, size) {
        read_binary(&data, size)
    } else if is_ascii(&data, 0, size) {
        read_ascii(&data, size)
    } else {
        Err(format!(
            "Failed to determine STL storage representation for {path}."
        ))
    }
}

fn vec3_at(s: &[u8], offset: usize) -> Vec3f {
    let f = |k: usize| {
        s.get(offset + 4 * k..offset + 4 * k + 4)
            .and_then(|b| b.try_into().ok())
            .map_or(0.0, f32::from_le_bytes)
    };
    [f(0), f(1), f(2)]
}

/// Reads a binary file: an 80 byte header, the facet count, and 50 bytes per facet.
fn read_binary(s: &[u8], size: usize) -> Result<Vec<Node>, String> {
    let count = s
        .get(80..84)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u32::from_le_bytes) as usize;
    if size < 84 + count * 50 {
        return Err("STL: file is too small to hold all facets".to_owned());
    }
    if count == 0 {
        return Err("STL: file is empty. There are no facets defined".to_owned());
    }
    let vertices = (0..count * 3)
        .map(|k| vec3_at(s, 84 + (k / 3) * 50 + 12 + (k % 3) * 12))
        .collect();
    let faces = (0..count)
        .map(|f| vec![3 * f, 3 * f + 1, 3 * f + 2])
        .collect();
    Ok(vec![vec![Mesh {
        name: String::new(),
        vertices,
        faces,
    }]])
}

/// Reads three numbers separated by blanks.
fn read_vec3(s: &[u8], pos: &mut usize, end: usize) -> Result<Vec3f, String> {
    let x = fast_atoreal_move(s, pos)?;
    skip_spaces(s, pos, end);
    let y = fast_atoreal_move(s, pos)?;
    skip_spaces(s, pos, end);
    let z = fast_atoreal_move(s, pos)?;
    Ok([x, y, z])
}

/// Reads the solids of an ASCII file; `end` is the file size.
fn read_ascii(s: &[u8], end: usize) -> Result<Vec<Node>, String> {
    let mut nodes = Vec::new();
    let mut pos = 0;
    while is_ascii(s, pos, end.saturating_sub(pos)) {
        skip_spaces(s, &mut pos, end);
        pos += 5;
        skip_spaces(s, &mut pos, end);
        let name_start = pos;
        while !is_space_or_newline(at(s, pos)) {
            pos += 1;
        }
        if pos - name_start >= MAX_NAME_LEN {
            return Err("STL: Node name too long".to_owned());
        }
        let name = String::from_utf8_lossy(&s[name_start..pos]).into_owned();

        let mut vertices = Vec::new();
        let mut normal_count = 0;
        let mut facet_vertices = 3;
        while skip_spaces_and_line_end(s, &mut pos, end) {
            if starts_with(s, pos, b"facet")
                && is_space_or_newline(at(s, pos + 5))
                && at(s, pos + 5) != 0
            {
                facet_vertices = 0;
                pos += 6;
                skip_spaces(s, &mut pos, end);
                if starts_with(s, pos, b"normal") {
                    if at(s, pos + 6) == 0 {
                        return Err("STL: unexpected EOF while parsing facet".to_owned());
                    }
                    pos += 7;
                    skip_spaces(s, &mut pos, end);
                    read_vec3(s, &mut pos, end)?;
                    normal_count += 3;
                }
            } else if starts_with(s, pos, b"vertex") && is_space_or_newline(at(s, pos + 6)) {
                // Vertices past the third of a facet are skipped.
                if facet_vertices >= 3 {
                    pos += 1;
                } else {
                    if at(s, pos + 6) == 0 {
                        return Err("STL: unexpected EOF while parsing facet".to_owned());
                    }
                    pos += 7;
                    skip_spaces(s, &mut pos, end);
                    vertices.push(read_vec3(s, &mut pos, end)?);
                    facet_vertices += 1;
                }
            } else if starts_with(s, pos, b"endsolid") {
                pos += 1;
                while !is_line_end(at(s, pos)) {
                    pos += 1;
                }
                skip_spaces_and_line_end(s, &mut pos, end);
                break;
            } else {
                pos += 1;
                while !is_space_or_newline(at(s, pos)) {
                    pos += 1;
                }
            }
        }
        if vertices.len() % 3 != 0 {
            return Err("STL: Invalid number of vertices".to_owned());
        }
        if normal_count != vertices.len() {
            return Err("Normal buffer size does not match position buffer size".to_owned());
        }
        let faces = (0..vertices.len() / 3)
            .map(|f| vec![3 * f, 3 * f + 1, 3 * f + 2])
            .collect();
        nodes.push(vec![Mesh {
            name,
            vertices,
            faces,
        }]);
    }
    Ok(nodes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binary(tris: &[[Vec3f; 3]], header: &[u8]) -> Vec<u8> {
        let mut b = header.to_vec();
        b.resize(80, 0);
        b.extend(u32::try_from(tris.len()).unwrap_or(0).to_le_bytes());
        for t in tris {
            b.extend([0_u8; 12]);
            for v in t {
                for c in v {
                    b.extend(c.to_le_bytes());
                }
            }
            b.extend([0_u8; 2]);
        }
        b
    }

    const TRI: [Vec3f; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.5]];

    #[test]
    fn reads_binary_even_with_a_solid_header() {
        let nodes = read("t.stl", binary(&[TRI, TRI], b"solid binary")).unwrap_or_default();
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0][0].vertices, [TRI, TRI].concat());
        assert_eq!(nodes[0][0].faces, [[0, 1, 2], [3, 4, 5]]);
    }

    #[test]
    fn reads_ascii_solids() {
        let text = "solid a\nfacet normal 0 0 1\n outer loop\n  vertex 0 0 0\n  vertex 1 0 0\n  \
                    vertex 0 1 0.5\n  vertex 9 9 9\n endloop\nendfacet\nendsolid a\n\
                    solid\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n\
                    vertex 0 1 0.5\nendloop\nendfacet\n";
        let nodes = read("t.stl", text.into()).unwrap_or_default();
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0][0].name, "a");
        assert_eq!(nodes[0][0].vertices, TRI);
        assert_eq!(nodes[1][0].vertices, TRI);
    }

    #[test]
    fn reports_errors_like_the_reference() {
        let err = |data: &[u8]| read("x.stl", data.to_vec()).err().unwrap_or_default();
        assert_eq!(err(b""), "File is empty");
        assert_eq!(err(b"solid"), "File is too small");
        assert_eq!(
            err(b"facet normal 0 0 1\n"),
            "Failed to determine STL storage representation for x.stl."
        );
        assert_eq!(
            err(&binary(&[], b"")),
            "STL: file is empty. There are no facets defined"
        );
        assert_eq!(
            err(b"solid a\nfacet\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\n"),
            "Normal buffer size does not match position buffer size"
        );
        assert!(err(b"solid a\nfacet normal 0 0 1\nvertex 0 x 0\n").starts_with("Cannot parse"));
    }
}
