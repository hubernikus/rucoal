"""Write mesh_loader_ref.rs: tiny STL and OBJ files and the meshes coal loads from them.

Run in the dev container from the repository root:
python crates/rucoal/tests/data/gen_mesh_loader.py > crates/rucoal/tests/data/mesh_loader_ref.rs
"""

import itertools
import math
import struct
import tempfile
from pathlib import Path

import coal  # ty: ignore[import-not-found] -- cmeel installs coal via a .pth path ty does not follow
import numpy as np

CUBE_V = [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
CUBE_T = [
    [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
]  # fmt: skip


def binary_stl(tris: list[list[list[float]]], header: bytes = b"") -> bytes:
    """Binary STL: header, facet count, and per facet a zero normal, three corners, 2 bytes."""
    out = header.ljust(80, b"\0") + struct.pack("<I", len(tris))
    for t in tris:
        out += struct.pack("<12f", 0, 0, 0, *itertools.chain(*t)) + b"\0\0"
    return out


def ascii_solid(name: str, tris: list[list[list[float]]]) -> str:
    """One ASCII STL solid."""
    facets = "".join(
        "facet normal 0 0 1\n outer loop\n"
        + "".join(f"  vertex {x!r} {y!r} {z!r}\n" for x, y, z in t)
        + " endloop\nendfacet\n"
        for t in tris
    )
    return f"solid {name}\n{facets}endsolid {name}\n"


def torus_obj(n: int, k: int) -> str:
    """Torus of n x k quads, written as triangles; more than 12 vertices, so reordered."""
    lines = []
    for i, j in itertools.product(range(n), range(k)):
        u, w = 2 * math.pi * i / n, 2 * math.pi * j / k
        r = 0.35 + 0.1 * math.cos(w)
        lines.append(f"v {r * math.cos(u):.6f} {r * math.sin(u):.6f} {0.1 * math.sin(w):.6f}")
    for i, j in itertools.product(range(n), range(k)):
        a, b = i * k + j + 1, (i + 1) % n * k + j + 1
        c, d = (i + 1) % n * k + (j + 1) % k + 1, i * k + (j + 1) % k + 1
        lines += [f"f {a} {b} {c}", f"f {a} {c} {d}"]
    return "\n".join(lines) + "\n"


CUBE_TRIS = [[CUBE_V[i] for i in t] for t in CUBE_T]
STAR = " ".join(
    f"{(1 + k % 2) * math.cos(k * math.pi / 5):.4f} {(1 + k % 2) * math.sin(k * math.pi / 5):.4f} 0"
    for k in range(10)
)

# (file name, content, scale)
CASES: list[tuple[str, bytes | str, tuple[float, float, float]]] = [
    ("cube_binary.stl", binary_stl(CUBE_TRIS, b"solid but binary"), (0.001, 0.002, -0.003)),
    (
        "cube_two_solids.stl",
        ascii_solid("a", CUBE_TRIS[:6]) + ascii_solid("b", CUBE_TRIS[6:]),
        (1, 1, 1),
    ),
    ("torus.obj", torus_obj(6, 4), (1, 1, 1)),
    (
        "polygons.obj",
        (
            "# concave quad, pentagon, star\nv 0 0 0\nv 2 0 0\nv 0.5 0.5 0\nv 0 2 0\nf 1 2 3 4\n"
            "v 0 0 1\nv 1 0 1\nv 1.3 1 1\nv 0.5 1.6 1\nv -0.3 1 1\nf -5 -4 -3 -2 -1\n"
            "v " + STAR.replace(" 0 ", " 0\nv ") + "\nf 10 11 12 13 14 15 16 17 18 19\n"
        ),
        (1, 1, 1),
    ),
    (
        "materials.obj",
        (
            "o part\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nusemtl red\nf 1 2 3\n"
            "usemtl blue\nf 1 2 4\no other\nf 2 3 4\n"
        ),
        (1, 1, 1),
    ),
    (
        "corner_forms.obj",
        (
            "v 0 0 0\r\nv 1 0 0\r\nv 0 1 0\r\nv 1 1 0\r\nvt 0 0\r\nvn 0 0 1\r\n"
            "f 1/1/1 2/1/1 3/1/1\r\nf 2//1 4//1 \\\r\n 3//1\r\nf 1 1 2\r\nl 1 2\r\np 3\r\n"
        ),
        (2, 2, 2),
    ),
    (
        "rounding.obj",
        (
            "v -95378450242351957e-18 -4.37632297e-08 0.1234567890123456789\n"
            "v 1,5 -0 +3.\nv inf 0 0\nf 1 2 3\n"
        ),
        (1, 1, 1),
    ),
    ("continued_empty_line.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3 \\\n\nf 1 2 9\n", (1, 1, 1)),
    ("one_vertex_line.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\nl 1\n", (1, 1, 1)),
    ("one_vertex_line_only.obj", "v 0 0 0\nv 1 0 0\nl 9\n", (1, 1, 1)),
    ("short_normals.obj", "v 0 0 0\nv 1 0 0\nvn 0 0 1\n", (1, 1, 1)),
    (
        "stale_line_buffer.obj",
        "vn 0 0 1\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n#2345678901  9 4\nf 1 2 3/1/1\n",
        (1, 1, 1),
    ),
    ("points.obj", "v 0 0 0\nv 1 0 0\np 1\np 2\n", (1, 1, 1)),
    ("comments.obj", "# nothing here\n# but comments\n", (1, 1, 1)),
    ("bad_number.stl", "solid a\nfacet normal 0 0 1\nouter loop\nvertex 0 x 0\n", (1, 1, 1)),
    ("bad_index.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n", (1, 1, 1)),
]


def bits(a: np.ndarray) -> str:
    """Rust literal of a float array's bit patterns, exact for NaN and -0."""
    return ", ".join(f"[{', '.join(hex(b) for b in row)}]" for row in a.view(np.uint64).tolist())


PRINTABLE_ASCII = range(32, 127)


def rust_bytes(data: bytes) -> str:
    """Rust byte string literal."""
    esc = "".join(
        chr(c)
        if c in PRINTABLE_ASCII and c not in b'"\\'
        else {10: "\\n", 13: "\\r"}.get(c, f"\\x{c:02x}")
        for c in data
    )
    return f'b"{esc}"'


def main() -> None:
    """Print one reference entry per case."""
    lines = [
        "// Generated by gen_mesh_loader.py from coal " + coal.__version__ + "; do not edit.",
        "// (file name, content, scale, Ok((vertex bits, triangles)) or Err(message with {dir}))",
        (
            "type MeshRef = (&'static str, &'static [u8], [f64; 3], Result<(&'static [[u64; 3]], "
            "&'static [[usize; 3]]), &'static str>);"
        ),
        '#[expect(clippy::unreadable_literal, reason = "bit patterns as Python prints them")]',
        "const MESH_LOADER_REF: &[MeshRef] = &[",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for name, content, scale in CASES:
            data = content.encode() if isinstance(content, str) else content
            path = Path(tmp) / name
            path.write_bytes(data)
            try:
                m = coal.MeshLoader().load(str(path), np.array(scale, dtype=float))
                v = np.asarray(m.vertices(), dtype=np.float64).reshape(-1, 3)
                t = [[m.tri_indices(i)[k] for k in range(3)] for i in range(m.num_tris)]
                result = f"Ok((&[{bits(v)}], &{t!r}))"
            except ValueError as e:
                msg = str(e).split("message: ", 1)[1].removesuffix("\n").replace(tmp, "{dir}")
                escaped = msg.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
                result = f'Err("{escaped}")'
            lines.append(
                f'    ("{name}", {rust_bytes(data)}, {[float(s) for s in scale]!r}, {result}),'
            )
    lines.append("];")
    print("\n".join(lines))  # noqa: T201 -- the script writes its output to stdout


if __name__ == "__main__":
    main()
