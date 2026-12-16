"""Contact patches of every shape pair, face contacts, meshes and large convexes match coal."""

import itertools
from types import ModuleType

import numpy as np
import pytest
from _parity import (
    REF,
    SHAPES,
    UNBOUNDED,
    Obj,
    close,
    collision,
    convex,
    pair_tol,
    point_tol,
    random_rotation,
    same_point_sets,
    scene,
    transform,
    z_axis,
)

Patch = tuple[float, np.ndarray, int, dict[str, list[np.ndarray]]]


def patch_rows(m: ModuleType, result: Obj) -> list[Patch]:
    """Depth, normal, direction and point sets of every patch of a ContactPatchResult."""
    rows = []
    for i in range(result.numContactPatches()):
        p = result.getContactPatch(i)
        n = p.size()
        points = {
            name: [np.asarray(getattr(p, name)(k)) for k in range(n)]
            for name in ["getPoint", "getPointShape1", "getPointShape2"]
        }
        direction = int(p.direction == m.ContactPatchDirection.INVERTED)
        rows.append((p.penetration_depth, np.asarray(p.getNormal()), direction, points))
    return rows


def compare(ref: list[Patch], got: list[Patch], tol: float, what: str) -> None:
    """Assert the same patches up to the order of each polygon's points."""
    assert len(got) == len(ref), what
    for i, (r, g) in enumerate(zip(ref, got, strict=True)):
        close(r[0], g[0], tol, f"{what} patch {i} depth")
        close(r[1], g[1], point_tol(tol), f"{what} patch {i} normal")
        assert g[2] == r[2], f"{what} patch {i} direction"
        for name, points in r[3].items():
            same_point_sets(points, g[3][name], point_tol(tol), f"{what} patch {i} {name}")


def run_patches(  # noqa: PLR0913 -- the query's geometries and poses plus options
    m: ModuleType, g1: Obj, tf1: Obj, g2: Obj, tf2: Obj, *, functor: bool, max_patch: int = 3
) -> list[Patch]:
    """Patches of module m from the contacts of a collision with up to 3 contacts."""
    hit, cres = collision(
        m, g1, tf1, g2, tf2, m.CollisionRequest(m.CollisionRequestFlag.CONTACT, 3)
    )
    assert hit, "patch case must collide"
    preq = m.ContactPatchRequest(max_patch)
    pres = m.ContactPatchResult(preq)
    if functor:
        m.ComputeContactPatch(g1, g2)(tf1, tf2, cres, preq, pres)
    else:
        m.computeContactPatch(g1, tf1, g2, tf2, cres, preq, pres)
    return patch_rows(m, pres)


# Two unbounded shapes never separate, so they have no scene; FACE_CASES covers them.
BOUNDED_PAIRS = [
    (a, b)
    for a, b in itertools.product(SHAPES, repeat=2)
    if not (a in UNBOUNDED and b in UNBOUNDED)
]


@pytest.mark.parametrize("g", BOUNDED_PAIRS, ids="-".join)
@pytest.mark.parametrize("case", ["shallow", "deep"])
def test_shape_pairs(impl: ModuleType, g: tuple[str, str], case: str) -> None:
    """Random poses of every shape pair: mostly single-point patches at coal's contact."""
    sc = scene(*g)
    s = sc.offsets()[case]
    rows = []
    for m in (REF, impl):
        g1, g2 = (SHAPES[n](m) for n in g)
        tf1, tf2 = sc.tfs(m, s)
        rows.append(run_patches(m, g1, tf1, g2, tf2, functor=False))
    compare(*rows, pair_tol(*g, REF.CollisionRequest()), f"{g} {case}")


def rot(axis: int, angle_rad: float) -> np.ndarray:
    """Rotation about coordinate axis 0, 1 or 2."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    i, j = [k for k in range(3) if k != axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


# Large convex: a 40-gon bipyramid, above the vertex count that switches to hill climbing.
RING = 40
BIPYRAMID = np.array(
    [[0.3 * np.cos(a), 0.3 * np.sin(a), 0.0] for a in np.arange(RING) * 2 * np.pi / RING]
    + [[0.0, 0.0, 0.25], [0.0, 0.0, -0.25]]
)
BIPYRAMID_TRIS = np.array(
    [[i, (i + 1) % RING, RING] for i in range(RING)]
    + [[(i + 1) % RING, i, RING + 1] for i in range(RING)]
)
# Outward normal and centroid of the facet (vertex 0, vertex 1, top apex), and a rotation
# taking z onto that normal: a face laid on the facet touches a whole triangle.
FACET = BIPYRAMID[[0, 1, RING]].mean(axis=0)
FACET_NORMAL = np.cross(BIPYRAMID[1] - BIPYRAMID[0], BIPYRAMID[RING] - BIPYRAMID[0])
FACET_NORMAL /= np.linalg.norm(FACET_NORMAL)
FACET_TILT_RAD = np.arccos(FACET_NORMAL[2])
FACET_AZIMUTH_RAD = np.pi / RING
EXTRA = {
    "LargeConvex": lambda m: convex(m, BIPYRAMID, BIPYRAMID_TRIS),
    "Cube": lambda m: m.Box(1.0, 1.0, 1.0),
}


def geometry(m: ModuleType, name: str) -> Obj:
    """Return a shape of SHAPES or EXTRA."""
    return (EXTRA.get(name) or SHAPES[name])(m)


# Flat or straight features in contact: polygons, segments and sampled circles.
FACE_CASES = [
    ("Cube", "Cube", rot(2, 0.7), [0.2, -0.1, 0.99]),
    ("Cube", "Cube", np.eye(3), [0.3, 0.2, 0.995]),
    ("Cube", "Box", rot(2, 0.2), [0.0, 0.0, 0.88]),
    ("Cube", "Capsule", rot(0, np.pi / 2), [0.1, 0.0, 0.74]),
    ("Cube", "Cylinder", rot(0, np.pi / 2), [0.0, 0.05, 0.79]),
    ("Cube", "Cylinder", np.eye(3), [0.6, 0.0, 0.79]),
    ("Cube", "Cone", np.eye(3), [0.0, 0.1, 0.84]),
    ("Cube", "TriangleP", rot(1, 0.02), [0.0, 0.0, 0.54]),
    ("Capsule", "Capsule", rot(1, np.pi / 2) @ rot(2, 0.0), [0.0, 0.0, 0.0]),
    ("Capsule", "Capsule", np.eye(3), [0.49, 0.0, 0.2]),
    ("Cylinder", "Cylinder", np.eye(3), [0.2, 0.1, 0.59]),
    ("Cone", "Halfspace", np.eye(3), [0.0, 0.0, 0.34]),
    ("Halfspace", "Cylinder", rot(0, np.pi / 2), [0.0, 0.0, 0.29]),
    ("Plane", "Cube", rot(2, 0.4), [0.0, 0.0, 0.49]),
    ("Capsule", "Plane", rot(1, np.pi / 2), [0.0, 0.0, 0.24]),
    ("TriangleP", "Halfspace", np.eye(3), [0.0, 0.0, -0.01]),
    ("LargeConvex", "Halfspace", np.eye(3), [0.0, 0.0, -0.24]),
    (
        "LargeConvex",
        "Halfspace",
        rot(2, FACET_AZIMUTH_RAD) @ rot(1, FACET_TILT_RAD + np.pi),
        list(FACET - 0.01 * FACET_NORMAL),
    ),
    ("Halfspace", "LargeConvex", rot(0, np.pi / 2), [0.0, 0.0, 0.29]),
    ("LargeConvex", "Cube", rot(0, np.pi / 2), [0.0, 0.0, 0.74]),
    (
        "LargeConvex",
        "Cube",
        rot(2, FACET_AZIMUTH_RAD) @ rot(1, FACET_TILT_RAD),
        list(FACET + 0.49 * FACET_NORMAL),
    ),
    ("Cube", "LargeConvex", np.eye(3), [0.1, 0.0, 0.74]),
    ("Halfspace", "Plane", np.eye(3), [0.0, 0.0, 0.0]),
    ("Sphere", "Cube", np.eye(3), [0.0, 0.0, 0.89]),
]


@pytest.mark.parametrize("case", range(len(FACE_CASES)))
@pytest.mark.parametrize("functor", [False, True], ids=["function", "ComputeContactPatch"])
def test_face_contacts(impl: ModuleType, case: int, *, functor: bool) -> None:
    """Touching faces and edges: polygons clipped as coal clips them."""
    a, b, rotation, pos = FACE_CASES[case]
    rows = []
    for m in (REF, impl):
        g1, g2 = geometry(m, a), geometry(m, b)
        tf1, tf2 = m.Transform3s(), transform(m, rotation, np.asarray(pos))
        rows.append(run_patches(m, g1, tf1, g2, tf2, functor=functor))
    names = [n if n in SHAPES else "Box" if n == "Cube" else "Convex" for n in (a, b)]
    compare(*rows, pair_tol(*names, REF.CollisionRequest()), f"{a}-{b}")
    assert rows[0][0][3]["getPoint"], "case must produce a patch"


def mesh(m: ModuleType) -> Obj:
    """Square 2 m x 2 m of two triangles in the plane z = 0, as a BVHModelOBBRSS."""
    model = m.BVHModelOBBRSS()
    verts = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])
    model.beginModel(2, 4)
    model.addVertices(verts)
    model.addTriangles(np.array([[0, 1, 2], [0, 2, 3]]))
    model.endModel()
    return model


@pytest.mark.parametrize("order", ["mesh-shape", "shape-mesh"])
@pytest.mark.parametrize("functor", [False, True], ids=["function", "ComputeContactPatch"])
def test_mesh(impl: ModuleType, order: str, *, functor: bool) -> None:
    """Mesh pairs only get the contact point; a shape first is swapped back as coal does."""
    rows = []
    for m in (REF, impl):
        g1, g2 = mesh(m), m.Box(0.5, 0.5, 0.5)
        tf1 = m.Transform3s()
        tf2 = transform(m, random_rotation(np.random.default_rng(3)), np.array([0.1, 0.2, 0.3]))
        if order == "shape-mesh":
            g1, tf1, g2, tf2 = g2, tf2, g1, tf1
        rows.append(run_patches(m, g1, tf1, g2, tf2, functor=functor))
    compare(*rows, point_tol(REF.CollisionRequest().gjk_tolerance), order)


def test_objects_and_limits(impl: ModuleType) -> None:
    """The CollisionObject overload, max_num_patch and results without collision."""
    rows = []
    for m in (REF, impl):
        g1, g2 = m.Box(1.0, 1.0, 1.0), m.Box(1.0, 1.0, 1.0)
        tf2 = transform(m, rot(2, 0.3), np.array([0.1, 0.0, 0.99]))
        _, cres = collision(m, g1, m.Transform3s(), g2, tf2)
        row = []
        for max_patch in [0, 1, 2]:
            preq = m.ContactPatchRequest(max_patch)
            pres = m.ContactPatchResult(preq)
            o1, o2 = m.CollisionObject(g1, m.Transform3s()), m.CollisionObject(g2, tf2)
            m.computeContactPatch(o1, o2, cres, preq, pres)
            row.append(patch_rows(m, pres))
        pres = m.ContactPatchResult()
        m.computeContactPatch(g1, m.Transform3s(), g2, tf2, m.CollisionResult(), preq, pres)
        row.append(patch_rows(m, pres))
        rows.append(row)
    for i, (r, g) in enumerate(zip(*rows, strict=True)):
        compare(r, g, point_tol(1e-12), f"call {i}")


def test_unsupported_pair(impl: ModuleType) -> None:
    """A mesh and a triangle have no contact patch query."""
    for m in (REF, impl):
        tri, model = SHAPES["TriangleP"](m), mesh(m)
        cres = m.CollisionResult()
        cres.addContact(m.Contact())
        preq = m.ContactPatchRequest()
        pres = m.ContactPatchResult(preq)
        with pytest.raises(ValueError, match="not yet supported"):
            m.computeContactPatch(tri, m.Transform3s(), model, m.Transform3s(), cres, preq, pres)
        with pytest.raises(ValueError, match="not yet supported"):
            m.ComputeContactPatch(model, tri)


# Convex with a 3 x 3 grid as its bottom face and an apex above: on a half-space, its
# support set has several points on each row, which the patch's 2D hull sorts by angle
# with ties, so the result depends on the vertex order.
GRID_RING = [(-0.2, -0.2), (0.0, -0.2), (0.2, -0.2), (0.2, 0.0)]
GRID_RING += [(-x, -y) for x, y in GRID_RING]
GRID_ORDERS = [np.random.default_rng(seed).permutation(8).tolist() for seed in range(8)]


def grid_convex(m: ModuleType, order: list[int]) -> Obj:
    """Return the grid convex with its ring vertices in the given order, then centre and apex."""
    points = [(*GRID_RING[i], 0.0) for i in order] + [(0.0, 0.0, 0.0), (0.0, 0.0, 0.3)]
    at = {ring: k for k, ring in enumerate(order)}
    ring = [at[i] for i in range(8)]
    tris = [(8, ring[(i + 1) % 8], ring[i]) for i in range(8)]
    tris += [(ring[i], ring[(i + 1) % 8], 9) for i in range(8)]
    return convex(m, np.array(points), np.array(tris))


@pytest.mark.parametrize("order", range(len(GRID_ORDERS)))
@pytest.mark.parametrize("angle_rad", [0.0, np.pi / 2, 0.3])
def test_grid_face_on_halfspace(impl: ModuleType, order: int, angle_rad: float) -> None:
    """Rows of colinear support points give the same patch as coal, degenerate or not."""
    rows = []
    for m in (REF, impl):
        g1, g2 = grid_convex(m, GRID_ORDERS[order]), m.Halfspace(z_axis(), 0.0)
        tf1 = transform(m, rot(2, angle_rad), np.array([0.0, 0.0, -0.01]))
        rows.append(run_patches(m, g1, tf1, g2, m.Transform3s(), functor=False))
    compare(*rows, pair_tol("Convex", "Halfspace", REF.CollisionRequest()), f"order {order}")


def unsupported_messages(m: ModuleType) -> list[str]:
    """Error messages of a triangle and a mesh in both orders, as function and functor."""
    tri, model = SHAPES["TriangleP"](m), mesh(m)
    cres = m.CollisionResult()
    cres.addContact(m.Contact())
    preq = m.ContactPatchRequest()
    pres = m.ContactPatchResult(preq)
    messages = []
    for g1, g2 in [(tri, model), (model, tri)]:
        with pytest.raises(ValueError, match="not yet supported") as err:
            m.computeContactPatch(g1, m.Transform3s(), g2, m.Transform3s(), cres, preq, pres)
        messages.append(str(err.value))
        with pytest.raises(ValueError, match="not yet supported") as err:
            m.ComputeContactPatch(g1, g2)
        messages.append(str(err.value))
    return messages


def test_unsupported_pair_messages(impl: ModuleType) -> None:
    """The messages name the query and node types as coal's do."""
    for ref, got in zip(unsupported_messages(REF), unsupported_messages(impl), strict=True):
        assert got in ref


HF_HEIGHTS = np.random.default_rng(5).uniform(0.0, 0.2, (5, 6))


@pytest.mark.parametrize("kind", ["HeightFieldOBBRSS", "HeightFieldAABB"])
@pytest.mark.parametrize("order", ["field-shape", "shape-field"])
@pytest.mark.parametrize("functor", [False, True], ids=["function", "ComputeContactPatch"])
def test_height_field(impl: ModuleType, kind: str, order: str, *, functor: bool) -> None:
    """Height field pairs only get the contact points; a shape first is swapped back."""
    rows = []
    for m in (REF, impl):
        g1, g2 = getattr(m, kind)(1.0, 1.2, HF_HEIGHTS, -0.1), m.Box(0.3, 0.2, 0.25)
        tf1 = m.Transform3s()
        tf2 = transform(m, rot(2, 0.4), np.array([0.1, -0.15, 0.2]))
        if order == "shape-field":
            g1, tf1, g2, tf2 = g2, tf2, g1, tf1
        rows.append(run_patches(m, g1, tf1, g2, tf2, functor=functor))
    compare(*rows, point_tol(REF.CollisionRequest().gjk_tolerance), f"{kind} {order}")


def box_collision(m: ModuleType) -> tuple[Obj, Obj]:
    """Return a unit box and the collision result of it with itself."""
    box, tf = m.Box(1.0, 1.0, 1.0), m.Transform3s()
    cres = m.CollisionResult()
    m.collide(box, tf, box, tf, m.CollisionRequest(), cres)
    return box, cres


OVERSIZED = {
    "patch past the maximal size": (RuntimeError, lambda m: m.ContactPatch(2**62)),
    "patch": (MemoryError, lambda m: m.ContactPatch(2**58)),
    "patches past the maximal size": (
        RuntimeError,
        lambda m: m.ContactPatchResult(m.ContactPatchRequest(2**58)),
    ),
    "patches": (MemoryError, lambda m: m.ContactPatchResult(m.ContactPatchRequest(2**52))),
    "samples": (MemoryError, lambda m: m.ContactPatchResult(m.ContactPatchRequest(1, 2**52))),
    "set": (MemoryError, lambda m: m.ContactPatchResult().set(m.ContactPatchRequest(1, 2**52))),
    "function": (
        MemoryError,
        lambda m: m.computeContactPatch(
            box_collision(m)[0],
            m.Transform3s(),
            box_collision(m)[0],
            m.Transform3s(),
            box_collision(m)[1],
            m.ContactPatchRequest(1, 2**52),
            m.ContactPatchResult(),
        ),
    ),
    "functor": (
        MemoryError,
        lambda m: m.ComputeContactPatch(box_collision(m)[0], box_collision(m)[0])(
            m.Transform3s(),
            m.Transform3s(),
            box_collision(m)[1],
            m.ContactPatchRequest(1, 2**52),
            m.ContactPatchResult(),
        ),
    ),
}


@pytest.mark.parametrize("case", OVERSIZED)
def test_oversized_storage_raises(impl: ModuleType, case: str) -> None:
    """Storage too large to allocate raises the reference's exception instead of aborting."""
    error, make = OVERSIZED[case]
    for m in (REF, impl):
        with pytest.raises(error):
            make(m)


def frame_rows(m: ModuleType) -> list[list[float]]:
    """Return a patch's frame after changes through a held reference and assignment."""
    p = m.ContactPatch()
    tf = p.tf
    tf.setTranslation(np.array([0.0, 0.0, 1.0]))
    p.addPoint(np.array([0.5, 0.25, 7.0]))
    rows = [list(p.getPoint(0)), list(p.tf.getTranslation())]
    p.tf = m.Transform3s(np.eye(3), np.array([0.0, 0.0, 2.0]))
    rows.append(list(tf.getTranslation()))
    p.clear()
    rows.append(list(tf.getTranslation()))
    del p
    tf.setTranslation(np.array([0.0, 0.0, 3.0]))
    rows.append(list(tf.getTranslation()))
    return rows


def test_patch_frame_is_a_reference(impl: ModuleType) -> None:
    """`patch.tf` is the patch's frame, not a copy, and outlives the patch."""
    assert frame_rows(impl) == frame_rows(REF)
