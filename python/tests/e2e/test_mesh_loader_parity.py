"""Meshes loaded from STL and OBJ files match coal's, vertex for vertex, and so do errors."""

import struct
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from _parity import REF

CUBE_V = [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
CUBE_T = [
    [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
]  # fmt: skip


def binary_stl() -> bytes:
    """Return the cube as binary STL."""
    out = b"\0" * 80 + struct.pack("<I", len(CUBE_T))
    for t in CUBE_T:
        out += struct.pack("<12f", 0, 0, 0, *(c for i in t for c in CUBE_V[i])) + b"\0\0"
    return out


def ascii_stl() -> str:
    """Return the cube as ASCII STL, with more digits than a float holds."""
    facets = "".join(
        "facet normal 0 0 1\nouter loop\n"
        + "".join(
            "vertex {} {} {}\n".format(*(f"{c + 0.1234567890123:.13f}" for c in CUBE_V[i]))
            for i in t
        )
        + "endloop\nendfacet\n"
        for t in CUBE_T
    )
    return f"solid cube\n{facets}endsolid cube\n"


def random_obj(seed: int) -> str:
    """Random polygons over shared vertices; more than 12 vertices, so triangles are reordered."""
    rng = np.random.default_rng(seed)
    lines = [f"v {x!r} {y!r} {z!r}" for x, y, z in rng.normal(size=(30, 3)).tolist()]
    for _ in range(40):
        n = int(rng.choice([3, 3, 4, 5, 7]))
        lines.append("f " + " ".join(str(i + 1) for i in rng.permutation(30)[:n]))
    return "\n".join(lines) + "\n"


FILES: dict[str, bytes | str] = {
    "cube_binary.stl": binary_stl(),
    "cube_ascii.stl": ascii_stl(),
    "random_1.obj": random_obj(1),
    "random_2.obj": random_obj(2),
    # Two meshes of one object: coal indexes both from the object's first vertex.
    "two_materials.obj": (
        "o a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nusemtl r\nf 1 2 3\nusemtl b\nf 1 2 4\n"
    ),
}
ERRORS: dict[str, bytes | str] = {
    "points.obj": "v 0 0 0\nv 1 0 0\np 1\np 2\n",
    "bad_index.obj": "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n",
    "bad_number.stl": "solid a\nfacet normal 0 0 1\nouter loop\nvertex 0 x 0\n",
}


def write(tmp_path: Path, name: str, content: bytes | str) -> str:
    """Path of a new file holding content."""
    path = tmp_path / name
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    return str(path)


@pytest.mark.parametrize("scale", [(1.0, 1.0, 1.0), (0.001, 2.0, -3.0)])
@pytest.mark.parametrize("name", list(FILES))
def test_load(
    impl: ModuleType, tmp_path: Path, name: str, scale: tuple[float, float, float]
) -> None:
    """Same vertices bit for bit and same triangles in the same order."""
    path = write(tmp_path, name, FILES[name])
    for cls in ("MeshLoader", "CachedMeshLoader"):
        ref = getattr(REF, cls)().load(path, np.array(scale))
        got = getattr(impl, cls)().load(path, np.array(scale))
        assert np.array_equal(np.asarray(got.vertices()), np.asarray(ref.vertices()))
        tris = [
            [m.tri_indices(i)[k] for k in range(3)] for m in (ref, got) for i in range(m.num_tris)
        ]
        assert tris[: ref.num_tris] == tris[ref.num_tris :]
        assert got.num_tris == ref.num_tris


@pytest.mark.parametrize("name", list(ERRORS))
def test_load_errors(impl: ModuleType, tmp_path: Path, name: str) -> None:
    """Files coal rejects fail with coal's message."""
    path = write(tmp_path, name, ERRORS[name])
    with pytest.raises(ValueError, match="Could not load resource") as ref:
        REF.MeshLoader().load(path)
    with pytest.raises(ValueError, match="Could not load resource") as got:
        impl.MeshLoader().load(path)
    assert str(got.value).strip() in str(ref.value)
