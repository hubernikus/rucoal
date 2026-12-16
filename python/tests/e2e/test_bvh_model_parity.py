"""BVH model copies, comparisons and shared convex representations behave as in coal."""

import pickle
from types import ModuleType

import numpy as np
import pytest
from _parity import REF, Obj, close

TETRA_V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
TETRA_T = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
BV_TYPES = ["BVHModelOBBRSS", "BVHModelOBB"]


def tetra(m: ModuleType, bv: str) -> Obj:
    """Built tetrahedron of module m."""
    model = getattr(m, bv)()
    model.beginModel(len(TETRA_T), len(TETRA_V))
    model.addVertices(TETRA_V)
    model.addTriangles(TETRA_T)
    model.endModel()
    return model


def copies(m: ModuleType, bv: str, model: Obj) -> list[Obj]:
    """Copy-constructed, cloned and unpickled copies of model."""
    back = pickle.loads(pickle.dumps(model))  # noqa: S301 -- data pickled here
    return [getattr(m, bv)(model), model.clone(), back]


@pytest.mark.parametrize("bv", BV_TYPES)
def test_copies_drop_the_convex_representation(impl: ModuleType, bv: str) -> None:
    """Copies, clones and unpickled models have no convex representation, as in coal."""
    for m in (REF, impl):
        model = tetra(m, bv)
        model.buildConvexRepresentation(False)  # noqa: FBT003 -- coal takes the flag only by position
        assert model.convex is not None
        assert [c.convex for c in copies(m, bv, model)] == [None] * 3


@pytest.mark.parametrize("bv", BV_TYPES)
def test_equality_compares_the_local_aabb(impl: ModuleType, bv: str) -> None:
    """Models are equal only with equal local AABBs, as in coal."""
    results = []
    for m in (REF, impl):
        model = tetra(m, bv)
        copy = getattr(m, bv)(model)
        model.computeLocalAABB()
        results.append((model == copy, [c == model for c in copies(m, bv, model)]))
    assert results[1] == results[0]
    assert results[0] == (False, [True] * 3)


@pytest.mark.parametrize("share", [False, True])
def test_shared_convex_follows_replaced_vertices(impl: ModuleType, *, share: bool) -> None:
    """A convex sharing the model's memory sees replaced vertices; a copied one does not."""
    points = []
    for m in (REF, impl):
        model = tetra(m, "BVHModelOBBRSS")
        model.buildConvexRepresentation(share)
        model.beginReplaceModel()
        for p in 2.0 * TETRA_V:
            model.replaceVertex(p)
        model.endReplaceModel(True, True)  # noqa: FBT003 -- as above
        points.append(np.asarray(model.convex.points()))
    close(points[0], points[1], 0.0, "convex points")
    close(points[0], 2.0 * TETRA_V if share else TETRA_V, 0.0, "coal convex points")


def test_begin_model_counts_are_32_bit(impl: ModuleType) -> None:
    """Counts past 32 bits raise OverflowError, as the unsigned int arguments do."""
    for m in (REF, impl):
        with pytest.raises(OverflowError):
            m.BVHModelOBBRSS().beginModel(2**32, 0)
