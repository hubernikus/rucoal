"""collide/distance dispatch, CollisionObject and the CollisionGeometry attributes."""

import sys

import pytest

import rucoal

TETRA_V = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
TETRA_T = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]


def tetra() -> rucoal.BVHModelOBBRSS:
    """Return a built OBBRSS tetrahedron."""
    m = rucoal.BVHModelOBBRSS()
    m.beginModel(len(TETRA_T), len(TETRA_V))
    m.addVertices(TETRA_V)
    m.addTriangles(TETRA_T)
    m.endModel()
    return m


def at(x: float) -> rucoal.Transform3s:
    """Return a translation along x."""
    return rucoal.Transform3s([x, 0.0, 0.0])


def test_geometry_attributes() -> None:
    """Defaults, cost thresholds and the local box of a shape."""
    box = rucoal.Box(2.0, 4.0, 6.0)
    assert box.aabb_radius == -1
    assert (box.cost_density, box.threshold_occupied, box.threshold_free) == (1, 1, 0)
    assert box.isOccupied()
    assert not box.isFree()
    assert not box.isUncertain()
    box.cost_density = 0.5
    assert box.isUncertain()
    box.computeLocalAABB()
    assert (box.aabb_local.min_, box.aabb_local.max_) == ([-1, -2, -3], [1, 2, 3])
    assert box.aabb_center == [0, 0, 0]
    assert box.aabb_radius == pytest.approx(14**0.5)
    sphere = rucoal.Sphere(0.5)
    sphere.setSweptSphereRadius(0.25)
    sphere.computeLocalAABB()
    assert sphere.aabb_local.max_ == [0.75, 0.75, 0.75]
    assert sphere.aabb_radius == sphere.radius


def test_object_box_follows_compute_aabb() -> None:
    """The box getAABB returns follows computeAABB."""
    obj = rucoal.CollisionObject(rucoal.Sphere(1.0), at(2.0))
    box = obj.getAABB()
    assert (box.min_, box.max_) == ([1, -1, -1], [3, 1, 1])
    obj.setTranslation([0.0, 0.0, 0.0])
    assert box.min_ == [1, -1, -1]
    obj.computeAABB()
    assert box.min_ == [-1, -1, -1]
    assert obj.isIdentityTransform()
    assert obj.getNodeType() == rucoal.NODE_TYPE.GEOM_SPHERE
    assert obj.getObjectType() == rucoal.OBJECT_TYPE.OT_GEOM


def test_object_constructors_and_geometry() -> None:
    """Pose overloads, the local box flag and swapping the geometry."""
    sphere = rucoal.Sphere(1.0)
    obj = rucoal.CollisionObject(sphere, False)  # noqa: FBT003 -- the Python API takes the flag only by position
    assert obj.getAABB().min_[0] > obj.getAABB().max_[0]
    assert obj.collisionGeometry() is sphere
    obj = rucoal.CollisionObject(sphere, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 3])
    assert obj.getTransform() == rucoal.Transform3s([0.0, 0.0, 3.0])
    mesh = tetra()
    obj.setCollisionGeometry(mesh)
    assert obj.getNodeType() == rucoal.NODE_TYPE.BV_OBBRSS
    assert obj.getAABB().max_ == [1, 1, 4]


def test_queries_on_objects_and_geometries() -> None:
    """Both overloads, shape-first mesh pairs and the prepared queries agree."""
    mesh, sphere = tetra(), rucoal.Sphere(0.5)
    o1, o2 = rucoal.CollisionObject(sphere, at(-1.0)), rucoal.CollisionObject(mesh)
    d = rucoal.distance(o1, o2, rucoal.DistanceRequest(), res := rucoal.DistanceResult())
    assert d == pytest.approx(0.5)
    assert res.getNearestPoint1() == pytest.approx([-0.5, 0, 0])
    assert res.getNearestPoint2() == pytest.approx([0, 0, 0])
    prepared = rucoal.ComputeDistance(sphere, mesh)
    res = rucoal.DistanceResult()
    assert prepared(at(-1.0), rucoal.Transform3s(), rucoal.DistanceRequest(), res) == d
    req, res = rucoal.CollisionRequest(), rucoal.CollisionResult()
    assert rucoal.collide(sphere, at(-0.25), mesh, rucoal.Transform3s(), req, res) == 1
    assert rucoal.ComputeCollision(sphere, mesh)(at(-0.25), rucoal.Transform3s(), req, res) == 1


def test_errors() -> None:
    """Unsupported pairs and no contacts raise ValueError, swept spheres on meshes RuntimeError."""
    box, triangle = rucoal.Box(1.0, 1.0, 1.0), rucoal.TriangleP([0, 0, 0], [1, 0, 0], [0, 1, 0])
    tf = rucoal.Transform3s()
    with pytest.raises(ValueError, match="GEOM_TRIANGLE and node type GEOM_BOX is not yet"):
        rucoal.distance(triangle, tf, box, tf, rucoal.DistanceRequest(), rucoal.DistanceResult())
    with pytest.raises(ValueError, match="not yet supported"):
        rucoal.ComputeCollision(tetra(), triangle)
    req = rucoal.CollisionRequest()
    req.num_max_contacts = 0
    with pytest.raises(ValueError, match="Invalid number of max contacts"):
        rucoal.collide(box, tf, box, tf, req, rucoal.CollisionResult())
    box.setSweptSphereRadius(0.1)
    with pytest.raises(RuntimeError, match="Swept-sphere radius not yet supported"):
        rucoal.collide(tetra(), tf, box, tf, rucoal.CollisionRequest(), rucoal.CollisionResult())


def test_bounding_volume_guess_needs_local_boxes() -> None:
    """The bounding-volume guess before computeLocalAABB raises RuntimeError."""
    req = rucoal.DistanceRequest()
    req.gjk_initial_guess = rucoal.GJKInitialGuess.BoundingVolumeGuess
    e, c = rucoal.Ellipsoid(0.3, 0.4, 0.5), rucoal.Cylinder(0.3, 0.6)
    with pytest.raises(RuntimeError, match="computeLocalAABB must have been called"):
        rucoal.distance(e, rucoal.Transform3s(), c, at(2.0), req, rucoal.DistanceResult())
    e.computeLocalAABB()
    c.computeLocalAABB()
    d = rucoal.distance(e, rucoal.Transform3s(), c, at(2.0), req, rucoal.DistanceResult())
    assert d == pytest.approx(1.4)


def test_contacts_keep_their_geometries() -> None:
    """Contact.o1 is the queried geometry itself, alive while a contact or result holds it."""
    box, sphere = rucoal.Box(1.0, 1.0, 1.0), rucoal.Sphere(0.5)
    res = rucoal.CollisionResult()
    rucoal.collide(
        box, rucoal.Transform3s(), sphere, rucoal.Transform3s(), rucoal.CollisionRequest(), res
    )
    c = res.getContact(0)
    assert c.o1 is box
    assert c.o2 is sphere
    del box, sphere
    assert res.getContact(0).o1 == rucoal.Box(1.0, 1.0, 1.0)
    res.clear()
    assert c.o2 == rucoal.Sphere(0.5)
    res.addContact(c)
    assert res.getContact(0).o2 is c.o2


def test_broadphase_contacts_keep_their_geometries() -> None:
    """Each broadphase contact gives back its pair, and init releases the geometries."""
    spheres = [rucoal.Sphere(0.4 + 0.01 * i) for i in range(6)]
    manager = rucoal.DynamicAABBTreeCollisionManager()
    for i, s in enumerate(spheres):
        manager.registerObject(rucoal.CollisionObject(s, at(0.7 * i)))
    manager.setup()
    callback = rucoal.CollisionCallBackDefault()
    callback.data.request.num_max_contacts = 100
    manager.collide(callback)
    contacts = callback.data.result.getContacts()
    ids = [id(s) for s in spheres]
    pairs = sorted(sorted((ids.index(id(c.o1)), ids.index(id(c.o2)))) for c in contacts)
    assert pairs == [[i, i + 1] for i in range(5)]
    del contacts
    held = sys.getrefcount(spheres[0])
    callback.init()
    released = sys.getrefcount(spheres[0])
    assert callback.data.result.numContacts() == 0
    assert released == held - 1


def test_contact_from_geometries() -> None:
    """A contact built on geometries gives them back and keeps them alive."""
    box, sphere = rucoal.Box(1.0, 1.0, 1.0), rucoal.Sphere(0.5)
    c = rucoal.Contact(box, sphere, 1, 2, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 0.5)
    assert c.o1 is box
    assert c.o2 is sphere
    assert c.nearest_points == [[0.0, 0.0, 0.75], [0.0, 0.0, 1.25]]
    assert rucoal.Contact(None, sphere, 1, 2).o1 is None
    res = rucoal.CollisionResult()
    res.addContact(c)
    del box, sphere, c
    assert res.getContact(0).o1 == rucoal.Box(1.0, 1.0, 1.0)
    obj = rucoal.CollisionObject(rucoal.Sphere(1.0))
    with pytest.raises(TypeError):
        rucoal.Contact(obj, None, 1, 2)  # ty: ignore[invalid-argument-type] -- the error under test
    with pytest.raises(TypeError):
        rucoal.Contact(None, None, 1)  # ty: ignore[no-matching-overload] -- the error under test


def test_abstract_constructor_error_is_a_type_error() -> None:
    """Abstract classes raise an error that is both RuntimeError and TypeError."""
    for cls in (rucoal.CollisionGeometry, rucoal.ShapeBase, rucoal.CollisionCallBackBase):
        with pytest.raises(RuntimeError) as error:
            cls()
        assert isinstance(error.value, TypeError)


def test_transform_mutation_and_aliasing() -> None:
    """Changes to a transform reach every holder of it; copies and objects stay put."""
    s1, s2 = rucoal.Sphere(0.5), rucoal.Sphere(0.5)
    tf1, tf2 = rucoal.Transform3s(), at(2.0)
    copy, alias = rucoal.Transform3s(tf2), tf2
    obj = rucoal.CollisionObject(s2, tf2)
    req, res = rucoal.CollisionRequest(), rucoal.CollisionResult()
    query = rucoal.ComputeCollision(s1, s2)
    assert not query(tf1, tf2, req, res)
    alias.setTranslation([0.5, 0.0, 0.0])
    assert tf2.getTranslation() == [0.5, 0.0, 0.0]
    assert copy.getTranslation() == [2.0, 0.0, 0.0]
    assert list(obj.getTranslation()) == [2.0, 0.0, 0.0]
    res.clear()
    assert query(tf1, tf2, req, res)
    res.clear()
    assert rucoal.collide(s1, tf1, s2, tf2, req, res)
    assert tf2 != copy
    copy.setTranslation([0.5, 0.0, 0.0])
    assert tf2 == copy
    assert tf2.inverseInPlace() is tf2
    assert alias.getTranslation() == [-0.5, 0.0, 0.0]
    tf2 *= tf2
    assert alias.getTranslation() == [-1.0, 0.0, 0.0]
    patch = rucoal.ContactPatch()
    frame = patch.tf
    frame.setRotation([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    assert patch.getNormal() == [0.0, -1.0, 0.0]
    patch.tf = copy
    assert patch.tf is frame
    assert frame == copy
