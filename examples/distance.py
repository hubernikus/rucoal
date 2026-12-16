"""Distance, nearest points and collision between primitive shapes."""

import numpy as np

import rucoal


def rotation_xz(rx: float, rz: float) -> list[list[float]]:
    """Rotation about x by `rx`, then about z by `rz`, in radians."""
    cx, sx, cz, sz = np.cos(rx), np.sin(rx), np.cos(rz), np.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return (rot_z @ rot_x).tolist()


cube = rucoal.Box(1.0, 1.0, 1.0)
capsule = rucoal.Capsule(0.2, 0.8)
ellipsoid = rucoal.Ellipsoid(0.3, 0.2, 0.4)
at_origin = rucoal.Transform3s()
tilted = rucoal.Transform3s(rotation_xz(0.4, 0.3), [1.2, 0.3, 0.0])

# Separated: distance, nearest points and the normal from the first to the second.
request = rucoal.DistanceRequest()
result = rucoal.DistanceResult()
d = rucoal.distance(cube, at_origin, capsule, tilted, request, result)
print(f"box-capsule distance {d:.4f} m")
print(
    "  nearest points",
    np.round(result.getNearestPoint1(), 3),
    np.round(result.getNearestPoint2(), 3),
)

# Penetrating: with signed distance enabled, the distance is minus the depth.
# A result keeps the smallest distance it has seen, so each query gets a fresh one.
overlapping = rucoal.Transform3s([0.6, 0.0, 0.0])
request.enable_signed_distance = True
result = rucoal.DistanceResult()
d = rucoal.distance(cube, at_origin, ellipsoid, overlapping, request, result)
print(f"box-ellipsoid signed distance {d:.4f} m, normal {np.round(result.normal, 3)}")

# Collision with contacts: point, normal and penetration depth.
request = rucoal.CollisionRequest(rucoal.CONTACT, 1)
result = rucoal.CollisionResult()
rucoal.collide(cube, at_origin, ellipsoid, overlapping, request, result)
for c in result.getContacts():
    print(f"contact at {np.round(c.pos, 3)}, depth {c.penetration_depth:.4f} m")
