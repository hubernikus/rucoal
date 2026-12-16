"""OcTree and makeOctree: structure, thresholds, boxes, loading and queries."""

import math
import struct
from pathlib import Path

import pytest

import rucoal

BT_FILE = Path(__file__).parents[2] / "crates" / "rucoal" / "tests" / "data" / "octree.bt"
CUBE = [
    [0.1 * i - 0.15, 0.1 * j - 0.15, 0.1 * k - 0.15]
    for i in range(4)
    for j in range(4)
    for k in range(4)
]


def test_make_octree_structure() -> None:
    """Points fill the leaves; boxes and bytes list the occupied nodes."""
    tree = rucoal.makeOctree(CUBE, 0.1)
    assert (tree.getTreeDepth(), tree.getResolution()) == (16, 0.1)
    assert tree.size() > len(CUBE)
    boxes = tree.toBoxes()
    assert sum(b[3] == pytest.approx(0.1) for b in boxes) == len(CUBE)
    assert all(b[4] >= b[5] == 0.5 for b in boxes)  # noqa: PLR2004 -- the default threshold
    raw = tree.tobytes()
    assert len(raw) == 24 * len(boxes)
    assert struct.unpack_from("3d", raw) == pytest.approx(boxes[0][:3], abs=1e-6)
    assert tree.getNodeType() == rucoal.NODE_TYPE.GEOM_OCTREE
    assert tree.getObjectType() == rucoal.OBJECT_TYPE.OT_OCTREE
    assert tree.getRootBV().max_[0] == pytest.approx(3276.8)


def test_local_box_and_mass_properties() -> None:
    """The local box covers all nodes; an octree has no volume or inertia."""
    tree = rucoal.makeOctree(CUBE, 0.1)
    tree.computeLocalAABB()
    assert tree.aabb_local.contain([0.15, 0.15, 0.15])
    assert tree.aabb_radius > 0
    assert tree.computeVolume() == 0
    assert tree.computeCOM() == [0.0, 0.0, 0.0]
    assert all(math.isnan(v) for row in tree.computeMomentofInertia() for v in row)
    assert all(math.isnan(v) for row in tree.computeMomentofInertiaRelatedToCOM() for v in row)


def test_thresholds_and_equality() -> None:
    """Thresholds change which nodes count as occupied, and equality."""
    tree = rucoal.makeOctree(CUBE, 0.1)
    assert tree == rucoal.makeOctree(CUBE, 0.1)
    assert tree == tree.clone()
    assert (tree.getOccupancyThres(), tree.getFreeThres(), tree.getDefaultOccupancy()) == (
        0.5,
        0.0,
        0.5,
    )
    other = tree.clone()
    other.setOccupancyThres(0.99)
    other.setFreeThres(0.1)
    other.setCellDefaultOccupancy(0.2)
    assert (other.getOccupancyThres(), other.getFreeThres(), other.getDefaultOccupancy()) == (
        0.99,
        0.1,
        0.2,
    )
    assert other != tree
    assert other.toBoxes() == []
    assert rucoal.OcTree(0.2).size() == 0


def test_load_octree() -> None:
    """The loader reads .bt files and raises on missing ones."""
    tree = rucoal.MeshLoader().loadOctree(BT_FILE)
    assert (tree.size(), tree.getResolution()) == (312, 0.05)
    with pytest.raises(ValueError, match="Cannot load octree"):
        rucoal.MeshLoader().loadOctree("/nonexistent.bt")


def test_queries() -> None:
    """Octrees collide with and measure distances to shapes in both orders."""
    tree = rucoal.makeOctree(CUBE, 0.1)
    sphere = rucoal.Sphere(0.1)
    near, far = rucoal.Transform3s(), rucoal.Transform3s()
    near.setTranslation([0.0, 0.0, 0.25])
    far.setTranslation([0.0, 0.0, 1.0])
    for args in [
        (tree, near, sphere, rucoal.Transform3s()),
        (sphere, near, tree, rucoal.Transform3s()),
    ]:
        res = rucoal.CollisionResult()
        assert rucoal.collide(*args, rucoal.CollisionRequest(), res) > 0
    dres = rucoal.DistanceResult()
    d = rucoal.distance(sphere, far, tree, rucoal.Transform3s(), rucoal.DistanceRequest(), dres)
    assert d == pytest.approx(0.7)
    cres = rucoal.CollisionResult()
    rucoal.collide(
        tree,
        rucoal.Transform3s(),
        rucoal.Box(0.3, 0.3, 0.3),
        rucoal.Transform3s(),
        rucoal.CollisionRequest(),
        cres,
    )
    preq = rucoal.ContactPatchRequest()
    with pytest.raises(ValueError, match="Contact patch function"):
        rucoal.computeContactPatch(
            tree,
            rucoal.Transform3s(),
            rucoal.Box(0.3, 0.3, 0.3),
            rucoal.Transform3s(),
            cres,
            preq,
            rucoal.ContactPatchResult(preq),
        )
