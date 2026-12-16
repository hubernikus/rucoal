"""ContactPatch, its request and result, and the contact patch queries."""

import pytest

import rucoal

NUM_CONTACTS = 4
SQUARE_CORNERS = 4


def test_patch_points_and_frame() -> None:
    """Points are stored in the patch frame and read back per shape along the normal."""
    p = rucoal.ContactPatch()
    assert p.size() == 0
    assert p.direction == rucoal.ContactPatchDirection.DEFAULT == rucoal.DEFAULT
    assert int(rucoal.INVERTED) == 1
    with pytest.raises(RuntimeError, match="empty"):
        p.getPoint(0)
    p.penetration_depth = -0.2
    p.tf = rucoal.Transform3s([0.0, 0.0, 1.0])
    p.addPoint([0.5, 0.25, 7.0])
    assert p.size() == 1
    assert p.getNormal() == [0.0, 0.0, 1.0]
    assert p.getPoint(0) == [0.5, 0.25, 1.0]
    assert p.getPointShape1(0) == [0.5, 0.25, 1.1]
    assert p.getPointShape2(0) == [0.5, 0.25, 0.9]
    q = rucoal.ContactPatch()
    q.tf, q.penetration_depth = p.tf, p.penetration_depth
    q.addPoint([0.5, 0.25 + 1e-9, 1.0])
    assert q != p
    assert q.isSame(p, 1e-6)
    p.direction = rucoal.INVERTED
    assert not q.isSame(p, 1e-6)
    p.clear()
    assert p.size() == 0
    assert p.tf.getTranslation() == [0.0, 0.0, 0.0]


def test_request_clamps() -> None:
    """Defaults, the CollisionRequest overload and the clamped setters."""
    r = rucoal.ContactPatchRequest()
    assert (r.max_num_patch, r.getNumSamplesCurvedShapes(), r.getPatchTolerance()) == (1, 12, 1e-3)
    assert (
        rucoal.ContactPatchRequest(
            rucoal.CollisionRequest(rucoal.CONTACT, NUM_CONTACTS)
        ).max_num_patch
        == NUM_CONTACTS
    )
    r.setNumSamplesCurvedShapes(1)
    r.setPatchTolerance(-1.0)
    assert (r.getNumSamplesCurvedShapes(), r.getPatchTolerance()) == (3, 1e-12)
    assert rucoal.ContactPatchRequest(2, 1, -1.0) == rucoal.ContactPatchRequest(2, 3, 1e-12)


def test_result() -> None:
    """Patches are handed out up to the request's capacity."""
    req = rucoal.ContactPatchRequest(2)
    res = rucoal.ContactPatchResult(req)
    assert res.check(req)
    assert res.numContactPatches() == 0
    with pytest.raises(ValueError, match="zero"):
        res.getContactPatch(0)
    assert res.getUnusedContactPatch().size() == 0
    assert res.numContactPatches() == 1
    res.clear()
    assert res.numContactPatches() == 0
    res.set(rucoal.ContactPatchRequest(5))
    assert res.check(rucoal.ContactPatchRequest(5))


def test_box_on_box() -> None:
    """A box resting on a box: the overlap square, from the function and the functor."""
    b = rucoal.Box(1.0, 1.0, 1.0)
    tf1, tf2 = rucoal.Transform3s(), rucoal.Transform3s([0.5, 0.5, 0.99])
    cres = rucoal.CollisionResult()
    assert rucoal.collide(b, tf1, b, tf2, rucoal.CollisionRequest(rucoal.CONTACT, 1), cres)
    req = rucoal.ContactPatchRequest()
    results = [rucoal.ContactPatchResult(req) for _ in range(3)]
    rucoal.computeContactPatch(b, tf1, b, tf2, cres, req, results[0])
    o1, o2 = rucoal.CollisionObject(b, tf1), rucoal.CollisionObject(b, tf2)
    rucoal.computeContactPatch(o1, o2, cres, req, results[1])
    rucoal.ComputeContactPatch(b, b)(tf1, tf2, cres, req, results[2])
    assert results[0] == results[1] == results[2]
    p = results[0].getContactPatch(0)
    assert p.size() == SQUARE_CORNERS
    corners = sorted(tuple(round(c, 6) for c in p.getPoint(i)[:2]) for i in range(SQUARE_CORNERS))
    assert corners == [(0.0, 0.0), (0.0, 0.5), (0.5, 0.0), (0.5, 0.5)]


def test_errors() -> None:
    """Wrong argument counts and unsupported pairs."""
    with pytest.raises(TypeError):
        rucoal.computeContactPatch(rucoal.Box(1.0, 1.0, 1.0))  # ty: ignore[no-matching-overload] -- the error under test
    mesh = rucoal.BVHModelOBBRSS()
    mesh.beginModel(1, 3)
    mesh.addVertices([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mesh.addTriangles([[0, 1, 2]])
    mesh.endModel()
    with pytest.raises(ValueError, match="not yet supported"):
        rucoal.ComputeContactPatch(mesh, rucoal.TriangleP([0, 0, 0], [1, 0, 0], [0, 1, 0]))
