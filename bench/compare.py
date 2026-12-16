"""Time the same queries through the Python APIs of rucoal and the reference implementation.

The scenes mirror crates/rucoal/benches/queries.rs case by case. Each case runs both
implementations interleaved, alternating which goes first, after a warmup, and reports the
median time per call, the interquartile spread and the ratio rucoal / reference.
With --native, a column adds the Rust bench's median for the same case.
"""

import argparse
import gc
import importlib.metadata
import math
import platform
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import coal  # ty: ignore[import-not-found] -- cmeel installs the reference module via a .pth path ty does not follow
import numpy as np

import rucoal

type Obj = Any
type Case = Callable[[ModuleType], Callable[[], object]]

OVERLAP_M = 0.4
APART_M = 1.2
BLOCK_S = 0.02

OCTAHEDRON = [[0.3, 0, 0], [-0.3, 0, 0], [0, 0.25, 0], [0, -0.25, 0], [0, 0, 0.4], [0, 0, -0.35]]
OCTAHEDRON_TRIS = [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5]]
OCTAHEDRON_TRIS += [[0, 3, 5]]


def convex(m: ModuleType) -> Obj:
    """Octahedron as a convex polytope."""
    points = getattr(m, "StdVec_Vec3s", list)()
    tris = getattr(m, "StdVec_Triangle", list)()
    for p in OCTAHEDRON:
        points.append(np.array(p, dtype=float))
    for a, b, c in OCTAHEDRON_TRIS:
        tris.append(m.Triangle(a, b, c))
    return m.Convex(points, tris)


SHAPES: dict[str, Callable[[ModuleType], Obj]] = {
    "sphere": lambda m: m.Sphere(0.4),
    "box": lambda m: m.Box(0.6, 0.4, 0.8),
    "capsule": lambda m: m.Capsule(0.25, 0.7),
    "cylinder": lambda m: m.Cylinder(0.3, 0.6),
    "cone": lambda m: m.Cone(0.35, 0.7),
    "ellipsoid": lambda m: m.Ellipsoid(0.3, 0.45, 0.2),
    "convex": convex,
}
SHAPE_PAIRS = [(n, n) for n in SHAPES] + [
    ("box", "capsule"),
    ("box", "cone"),
    ("cylinder", "cone"),
    ("convex", "ellipsoid"),
]


def rot(axis: list[float], angle: float) -> np.ndarray:
    """Rotation by angle about axis."""
    k = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    c = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + c * math.sin(angle) + c @ c * (1 - math.cos(angle))


def tf(m: ModuleType, r: np.ndarray, t: np.ndarray | list[float]) -> Obj:
    """Transform3s of module m."""
    return m.Transform3s(np.asarray(r, dtype=float), np.asarray(t, dtype=float))


def poses(m: ModuleType, d: float) -> tuple[Obj, Obj]:
    """Poses of the two operands, the second d metres away from the first."""
    direction = np.array([1.0, 0.3, 0.2]) / np.linalg.norm([1.0, 0.3, 0.2])
    return tf(m, rot([-1, 1, 0.5], 0.4), np.zeros(3)), tf(m, rot([1, 2, 3], 0.7), d * direction)


def collide_req(m: ModuleType, max_contacts: int = 1) -> Obj:
    """Collision request computing contacts."""
    return m.CollisionRequest(m.CollisionRequestFlag.CONTACT, max_contacts)


def collide_case(
    g1: Callable[[ModuleType], Obj], g2: Callable[[ModuleType], Obj], max_contacts: int = 1
) -> Case:
    """Collision of g1 and g2 at overlapping poses."""

    def build(m: ModuleType) -> Callable[[], object]:
        a, b = g1(m), g2(m)
        t1, t2 = poses(m, OVERLAP_M)
        return lambda: m.collide(a, t1, b, t2, collide_req(m, max_contacts), m.CollisionResult())

    return build


def distance_case(g1: Callable[[ModuleType], Obj], g2: Callable[[ModuleType], Obj]) -> Case:
    """Distance of g1 and g2 at separated poses."""

    def build(m: ModuleType) -> Callable[[], object]:
        a, b = g1(m), g2(m)
        t1, t2 = poses(m, APART_M)
        return lambda: m.distance(a, t1, b, t2, m.DistanceRequest(), m.DistanceResult())

    return build


def torus(rings: int = 48, sides: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Torus around z: rings x sides quads split into triangles."""
    major, minor = 0.35, 0.1
    u, w = np.meshgrid(
        np.arange(rings) * 2 * np.pi / rings, np.arange(sides) * 2 * np.pi / sides, indexing="ij"
    )
    ring = major + minor * np.cos(w)
    verts = np.stack([ring * np.cos(u), ring * np.sin(u), minor * np.sin(w)], -1).reshape(-1, 3)
    tris = []
    for i in range(rings):
        for j in range(sides):
            a, b = i * sides + j, ((i + 1) % rings) * sides + j
            c, d = ((i + 1) % rings) * sides + (j + 1) % sides, i * sides + (j + 1) % sides
            tris += [[a, b, c], [a, c, d]]
    return verts, np.array(tris)


TORUS = torus()


def bvh(m: ModuleType, bv: str) -> Obj:
    """Torus BVH model with volumes bv."""
    verts, tris = TORUS
    model = getattr(m, f"BVHModel{bv}")()
    model.beginModel(len(tris), len(verts))
    model.addVertices(verts)
    model.addTriangles(tris)
    model.endModel()
    return model


def hfield(m: ModuleType, bv: str) -> Obj:
    """Height field 2 m x 2 m over a 64 x 64 wavy grid."""
    i, j = np.meshgrid(np.arange(64.0), np.arange(64.0), indexing="ij")
    heights = 0.1 + 0.05 * np.sin(0.3 * i) * np.cos(0.2 * j)
    return getattr(m, f"HeightField{bv}")(2.0, 2.0, heights, 0.0)


def hfield_case(bv: str, shape: str) -> Case:
    """Collision of a shape resting on a height field."""

    def build(m: ModuleType) -> Callable[[], object]:
        field, g = hfield(m, bv), SHAPES[shape](m)
        t1, t2 = tf(m, np.eye(3), np.zeros(3)), tf(m, rot([1, 2, 3], 0.7), [0.1, 0.2, 0.2])
        return lambda: m.collide(field, t1, g, t2, collide_req(m), m.CollisionResult())

    return build


def contact_patch_case(shape: str, height: float) -> Case:
    """Contact patch of a shape resting 1 cm deep on the box top."""

    def build(m: ModuleType) -> Callable[[], object]:
        g1, g2 = SHAPES["box"](m), SHAPES[shape](m)
        t1, t2 = tf(m, np.eye(3), np.zeros(3)), tf(m, rot([0, 0, 1], 0.3), [0.05, 0.02, height])
        cres = m.CollisionResult()
        m.collide(g1, t1, g2, t2, collide_req(m), cres)
        req = m.ContactPatchRequest(1, 12, 1e-3)
        return lambda: m.computeContactPatch(g1, t1, g2, t2, cres, req, m.ContactPatchResult(req))

    return build


def balls(m: ModuleType, n: int = 1000) -> list[Obj]:
    """N spheres spread over a 4 m cube by low-discrepancy sequences."""
    objects = []
    for i in range(n):
        c = [(i * a) % 1 * 4 - 2 for a in (0.7548776662, 0.5698402910, 0.4142135624)]
        r = 0.05 + 0.1 * ((i * 0.6180339887) % 1)
        objects.append(m.CollisionObject(m.Sphere(r), tf(m, np.eye(3), c)))
    return objects


def manager(m: ModuleType, objects: list[Obj]) -> Obj:
    """Dynamic AABB tree holding the objects."""
    mgr = m.DynamicAABBTreeCollisionManager()
    for obj in objects:
        mgr.registerObject(obj)
    mgr.setup()
    return mgr


def broadphase_case(kind: str) -> Case:
    """Dynamic AABB tree over 1000 spheres."""

    def build(m: ModuleType) -> Callable[[], object]:
        objects = balls(m)
        mgr, collect = manager(m, objects), m.CollisionCallBackCollect(100_000)
        probe = m.CollisionObject(m.Sphere(0.5), tf(m, np.eye(3), np.zeros(3)))
        return {
            "collide": lambda: mgr.collide(collect),
            "collide_object": lambda: mgr.collide(probe, collect),
            "update": mgr.update,
            "setup": lambda: manager(m, objects),
        }[kind]

    return build


def bvh_build_case(bv: str) -> Case:
    """Build of the torus BVH."""
    return lambda m: lambda: bvh(m, bv)


def noop_collide(m: ModuleType) -> Callable[[], object]:
    """Collision call that returns at once: the binding cost of a sphere-sphere query."""
    a, b = SHAPES["sphere"](m), SHAPES["sphere"](m)
    t1, t2 = poses(m, OVERLAP_M)

    def run() -> object:
        req = collide_req(m)
        req.security_margin = -math.inf
        return m.collide(a, t1, b, t2, req, m.CollisionResult())

    return run


def cases() -> dict[str, Case]:
    """Every case by the name the Rust bench prints."""
    out: dict[str, Case] = {
        "overhead/empty_lambda": lambda _m: lambda: None,
        "overhead/getNodeType": lambda m: m.Sphere(0.4).getNodeType,
        "overhead/collide_noop": noop_collide,
    }
    for n1, n2 in SHAPE_PAIRS:
        out[f"shape/collide/{n1}-{n2}"] = collide_case(SHAPES[n1], SHAPES[n2])
        out[f"shape/distance/{n1}-{n2}"] = distance_case(SHAPES[n1], SHAPES[n2])
    # The Python APIs have no axis-aligned box mesh; the Rust bench covers it.
    for bv in ["OBBRSS", "OBB"]:
        name = bv.lower()

        def mesh(m: ModuleType, bv: str = bv) -> Obj:
            return bvh(m, bv)

        for shape in ["sphere", "box", "capsule"]:
            out[f"mesh_shape/{name}/collide/torus-{shape}"] = collide_case(mesh, SHAPES[shape])
            if bv == "OBBRSS":
                out[f"mesh_shape/{name}/distance/torus-{shape}"] = distance_case(
                    mesh, SHAPES[shape]
                )
        for max_contacts in [1, 1000]:
            out[f"mesh_mesh/{name}/collide{max_contacts}/torus-torus"] = collide_case(
                mesh, mesh, max_contacts
            )
    out["mesh_mesh/obbrss/distance/torus-torus"] = distance_case(
        lambda m: bvh(m, "OBBRSS"), lambda m: bvh(m, "OBBRSS")
    )
    out["bvh_build/obbrss/torus"] = bvh_build_case("OBBRSS")
    out["bvh_build/obb/torus"] = bvh_build_case("OBB")
    for bv in ["OBBRSS", "AABB"]:
        for shape in ["sphere", "box", "convex"]:
            out[f"hfield/{bv.lower()}/collide/{shape}"] = hfield_case(bv, shape)
    out["contact_patch/box-box"] = contact_patch_case("box", 0.79)
    out["contact_patch/box-cylinder"] = contact_patch_case("cylinder", 0.69)
    for kind in ["collide", "collide_object", "update", "setup"]:
        out[f"broadphase/{kind}/1000"] = broadphase_case(kind)
    return out


def per_call_ns(fn: Callable[[], object], n: int) -> float:
    """Mean time of n calls in nanoseconds."""
    start = time.perf_counter_ns()
    for _ in range(n):
        fn()
    return (time.perf_counter_ns() - start) / n


def calls_per_block(fn: Callable[[], object]) -> int:
    """Return the number of calls filling one timing block; the doubling also warms up."""
    n = 1
    while per_call_ns(fn, n) * n < BLOCK_S * 1e9:
        n *= 2
    return n


def quartiles(xs: list[float]) -> tuple[float, float, float]:
    """Median, 25th and 75th percentile."""
    q1, q2, q3 = statistics.quantiles(xs, n=4, method="inclusive")
    return q2, q1, q3


def fmt_ns(ns: float) -> str:
    """Time with a unit fitting its size."""
    for unit, scale in [("s", 1e9), ("ms", 1e6), ("us", 1e3)]:
        if ns >= scale:
            return f"{ns / scale:.3g} {unit}"
    return f"{ns:.3g} ns"


def spread(q: tuple[float, float, float]) -> str:
    """Interquartile range relative to the median."""
    return f"{100 * (q[2] - q[1]) / q[0]:.1f}%"


def read_native(path: Path) -> dict[str, float]:
    """Median per case from the Rust bench output."""
    rows = (line.split("\t") for line in path.read_text().splitlines() if "\t" in line)
    return {row[0]: float(row[1]) for row in rows}


def main() -> None:
    """Run the cases and print a Markdown table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filter", nargs="?", default="", help="substring of case names")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--native", type=Path, help="output of the Rust bench")
    args = parser.parse_args()
    native = read_native(args.native) if args.native else {}
    # As timeit does: a collection landing in one side's block would skew that sample.
    gc.disable()
    out = sys.stdout
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if "model name" in line
        ),
        platform.machine(),
    )
    versions = {pkg: importlib.metadata.version(pkg) for pkg in ["coal", "rucoal"]}
    out.write(f"CPU: {cpu}; Python {platform.python_version()}; {versions}\n\n")
    out.write("| case | reference | rucoal | rucoal / ref | spread ref / rucoal | Rust |\n")
    out.write("|---|---:|---:|---:|---:|---:|\n")
    for name, case in cases().items():
        if args.filter not in name:
            continue
        fns = [case(coal), case(rucoal)]
        ns = [calls_per_block(fn) for fn in fns]
        times: list[list[float]] = [[], []]
        for r in range(args.repeats):
            order = (0, 1) if r % 2 == 0 else (1, 0)
            for k in order:
                times[k].append(per_call_ns(fns[k], ns[k]))
        q_ref, q_got = quartiles(times[0]), quartiles(times[1])
        rust = fmt_ns(native[name]) if name in native else ""
        out.write(
            f"| {name} | {fmt_ns(q_ref[0])} | {fmt_ns(q_got[0])} | {q_got[0] / q_ref[0]:.2f} "
            f"| {spread(q_ref)} / {spread(q_got)} | {rust} |\n"
        )
        out.flush()


if __name__ == "__main__":
    main()
