"""HeightFieldAABB and HeightFieldOBBRSS: construction, updates, copies and queries."""

import copy
import pickle

import pytest

import rucoal

HEIGHTS = [[0.1, 0.2, 0.0], [0.3, -0.2, 0.1]]
KINDS = [rucoal.HeightFieldAABB, rucoal.HeightFieldOBBRSS]
HeightField = rucoal.HeightFieldAABB | rucoal.HeightFieldOBBRSS


@pytest.fixture(params=KINDS, ids=["AABB", "OBBRSS"])
def kind(request: pytest.FixtureRequest) -> type[HeightField]:
    """Each height field class."""
    return request.param


def test_construction(kind: type[HeightField]) -> None:
    """Grids span the dimensions, heights are clamped and the max is the raw max."""
    hf = kind(2.0, 1.0, HEIGHTS)
    assert (hf.getXDim(), hf.getYDim()) == (2.0, 1.0)
    assert hf.getXGrid() == [-1.0, 0.0, 1.0]
    assert hf.getYGrid() == [0.5, -0.5]
    assert hf.getHeights() == [[0.1, 0.2, 0.0], [0.3, 0.0, 0.1]]
    assert (hf.getMinHeight(), hf.getMaxHeight()) == (0.0, 0.3)
    assert hf.getObjectType() == rucoal.OBJECT_TYPE.OT_HFIELD
    assert kind(2.0, 1.0, HEIGHTS, -1.0).getHeights()[1][1] == HEIGHTS[1][1]
    empty = kind()
    assert (empty.getXGrid(), empty.getHeights()) == ([], [])


def test_node_types() -> None:
    """Each class has its own node type."""
    assert rucoal.HeightFieldAABB(1.0, 1.0, HEIGHTS).getNodeType() == rucoal.NODE_TYPE.HF_AABB
    assert rucoal.HeightFieldOBBRSS(1.0, 1.0, HEIGHTS).getNodeType() == rucoal.NODE_TYPE.HF_OBBRSS


def test_invalid_arguments(kind: type[HeightField]) -> None:
    """Too small or ragged grids and wrong overloads raise."""
    with pytest.raises(ValueError, match="number of columns is too small"):
        kind(1.0, 1.0, [[0.0], [0.0]])
    with pytest.raises(ValueError, match="number of rows is too small"):
        kind(1.0, 1.0, [[0.0, 0.0]])
    with pytest.raises(ValueError, match="differ in length"):
        kind(1.0, 1.0, [[0.0, 0.0], [0.0]])
    with pytest.raises(TypeError):
        kind(1.0)  # ty: ignore[invalid-argument-type] -- no such overload


def test_update_heights(kind: type[HeightField]) -> None:
    """New heights replace the old ones, clamped; a new size raises."""
    hf = kind(2.0, 1.0, HEIGHTS)
    hf.updateHeights([[0.5, 0.5, 0.5], [0.5, 0.5, -1.0]])
    assert hf.getHeights()[1][2] == 0.0
    assert hf.getMaxHeight() == 0.5  # noqa: PLR2004 -- the largest new height
    with pytest.raises(ValueError, match="does not have the same matrix size"):
        hf.updateHeights([[0.0, 0.0], [0.0, 0.0]])


def test_local_aabb_and_inertia(kind: type[HeightField]) -> None:
    """The local box spans the grid and heights; mass properties are zero."""
    hf = kind(2.0, 1.0, HEIGHTS)
    hf.computeLocalAABB()
    assert hf.aabb_local.min_ == [-1.0, -0.5, 0.0]
    assert hf.aabb_local.max_ == [1.0, 0.5, 0.3]
    assert hf.aabb_center == pytest.approx([0.0, 0.0, 0.15])
    assert hf.computeVolume() == 0.0
    assert hf.computeCOM() == [0.0, 0.0, 0.0]
    assert hf.computeMomentofInertia() == [[0.0] * 3] * 3
    assert hf.computeMomentofInertiaRelatedToCOM() == [[0.0] * 3] * 3


def test_copies_and_pickle(kind: type[HeightField]) -> None:
    """Copies, clones and pickles equal the original, local box included."""
    hf = kind(2.0, 1.0, HEIGHTS)
    hf.computeLocalAABB()
    copied = (
        rucoal.HeightFieldAABB(hf)
        if isinstance(hf, rucoal.HeightFieldAABB)
        else rucoal.HeightFieldOBBRSS(hf)
    )
    pickled = pickle.loads(pickle.dumps(hf))  # noqa: S301 -- data pickled here
    for other in [copied, hf.clone(), copy.deepcopy(hf), pickled]:
        assert type(other) is kind
        assert other == hf
        assert other.aabb_local.max_ == hf.aabb_local.max_
    assert kind(2.0, 1.0, [[0.0, 0.0], [0.0, 0.0]]) != hf


def test_collide_and_distance(kind: type[HeightField]) -> None:
    """A sphere touching the field collides in both orders; distance raises."""
    hf, sphere = kind(2.0, 1.0, HEIGHTS), rucoal.Sphere(0.2)
    near, far, tf = (
        rucoal.Transform3s([0.0, 0.0, 0.3]),
        rucoal.Transform3s([0.0, 0.0, 2.0]),
        rucoal.Transform3s(),
    )
    req = rucoal.CollisionRequest(rucoal.CollisionRequestFlag.CONTACT, 10)
    for a, ta, b, tb in [(hf, tf, sphere, near), (sphere, near, hf, tf)]:
        assert rucoal.collide(a, ta, b, tb, req, rucoal.CollisionResult()) > 0
    assert rucoal.collide(hf, tf, sphere, far, req, rucoal.CollisionResult()) == 0
    obj = rucoal.CollisionObject(hf, tf)
    assert obj.getAABB().max_[2] == pytest.approx(0.3)
    with pytest.raises(ValueError, match="height field and a shape is not implemented"):
        rucoal.distance(hf, tf, sphere, near, rucoal.DistanceRequest(), rucoal.DistanceResult())


def test_default_raises_in_queries(kind: type[HeightField]) -> None:
    """A default height field has no cells: queries raise ValueError, updates keep it empty."""
    hf, sphere, tf = kind(), rucoal.Sphere(1.0), rucoal.Transform3s()
    hf.updateHeights([])
    assert hf.getHeights() == []
    with pytest.raises(ValueError, match="no cells"):
        rucoal.collide(hf, tf, sphere, tf, rucoal.CollisionRequest(), rucoal.CollisionResult())
    with pytest.raises(ValueError, match="no cells"):
        rucoal.ComputeCollision(sphere, hf)
