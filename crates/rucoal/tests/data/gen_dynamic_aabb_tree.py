# ruff: noqa: INP001 -- standalone script, not part of a package
"""Write coal's dynamic AABB tree results on random sphere scenes for the Rust tests.

Run in the dev container: ./dev.sh python crates/rucoal/tests/data/gen_dynamic_aabb_tree.py
Output: crates/rucoal/tests/data/dynamic_aabb_tree_spheres.txt, one record
per line, floats as repr so they parse back exactly:
  scene <n>                      start of a scene of n spheres
  sphere cx cy cz r              sphere i (identity rotation), in order
  aabb minx miny minz maxx maxy maxz    coal's AABB of the last sphere
  pairs i j ...                  self-collision candidate pairs, sorted unordered pairs
  query cx cy cz r ...           query sphere, then the spheres it is a candidate with
  moved <factor> i j ...         pairs after every even sphere's centre scales by factor
  distance <factor> <d>          min distance (default callback) with centres scaled
  chain <n> <d>                  n spheres along x, registered in order: a chain so deep that
                                 setup rebuilds the tree top-down; then sphere records and
                                 the min distance (default callback)
"""

import pathlib

import coal  # ty: ignore[import-not-found] -- cmeel installs coal via a .pth path ty does not follow
import numpy as np

OUT = pathlib.Path(__file__).parent
SCENES = 6
SPHERES = 60
MOVE = 1.5
SPREAD = 10.0
CHAIN = 40


def objects(centers: np.ndarray, radii: np.ndarray) -> list:
    """Return collision objects of spheres at centers, with computed AABBs."""
    objs = []
    for c, r in zip(centers, radii, strict=True):
        obj = coal.CollisionObject(coal.Sphere(r), coal.Transform3s(np.eye(3), c))
        obj.computeAABB()
        objs.append(obj)
    return objs


def manager(objs: list) -> object:
    """Return a dynamic AABB tree manager with objs registered one by one, then set up."""
    m = coal.DynamicAABBTreeCollisionManager()
    for obj in objs:
        m.registerObject(obj)
    m.setup()
    return m


def self_pairs(m: object, objs: list) -> list[int]:
    """Return the flattened candidate pairs (i < j) of a self-collision query."""
    cb = coal.CollisionCallBackCollect(len(objs) ** 2)
    m.collide(cb)
    n = len(objs)
    return [
        k
        for i in range(n)
        for j in range(i + 1, n)
        if cb.exist(objs[i], objs[j]) or cb.exist(objs[j], objs[i])
        for k in (i, j)
    ]


def fmt(values: list) -> str:
    """Join exact reprs of numbers with spaces."""
    return " ".join(
        repr(float(v)) if isinstance(v, float | np.floating) else str(v) for v in values
    )


def scene(rng: np.random.Generator) -> list[str]:
    """Return the records of one random scene."""
    centers = rng.uniform(-1, 1, (SPHERES, 3))
    radii = rng.uniform(0.05, 0.25, SPHERES)
    objs = objects(centers, radii)
    lines = [f"scene {SPHERES}"]
    for c, r, obj in zip(centers, radii, objs, strict=True):
        aabb = obj.getAABB()
        lines += [f"sphere {fmt([*c, r])}", f"aabb {fmt([*aabb.min_, *aabb.max_])}"]
    m = manager(objs)
    lines.append(f"pairs {fmt(self_pairs(m, objs))}")

    qc, qr = rng.uniform(-1, 1, 3), 0.4
    query = objects(qc[None], np.array([qr]))[0]
    cb = coal.CollisionCallBackCollect(SPHERES)
    m.collide(query, cb)
    hits = [i for i, o in enumerate(objs) if cb.exist(o, query) or cb.exist(query, o)]
    lines.append(f"query {fmt([*qc, qr, *hits])}")

    for obj, c in zip(objs[::2], centers[::2], strict=True):
        obj.setTranslation(c * MOVE)
        obj.computeAABB()
    m.update()
    lines.append(f"moved {fmt([MOVE, *self_pairs(m, objs)])}")

    spread = objects(centers * SPREAD, radii)
    cb = coal.DistanceCallBackDefault()
    manager(spread).distance(cb)
    lines.append(f"distance {fmt([SPREAD, cb.data.result.min_distance])}")
    return lines


def chain(rng: np.random.Generator) -> list[str]:
    """Return the records of a chain of spheres along x."""
    centers = np.c_[np.arange(CHAIN) * 3.0, rng.uniform(-1, 1, (CHAIN, 2))]
    radii = rng.uniform(0.2, 1.0, CHAIN)
    cb = coal.DistanceCallBackDefault()
    manager(objects(centers, radii)).distance(cb)
    lines = [f"chain {fmt([CHAIN, cb.data.result.min_distance])}"]
    return lines + [f"sphere {fmt([*c, r])}" for c, r in zip(centers, radii, strict=True)]


def main() -> None:
    """Write the reference file."""
    rng = np.random.default_rng(20261215)
    lines = [line for _ in range(SCENES) for line in scene(rng)]
    lines += chain(rng)
    (OUT / "dynamic_aabb_tree_spheres.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
