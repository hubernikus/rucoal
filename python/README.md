<!-- Generated from the root README.md by `make readmes`; do not edit. -->

# rucoal

RUst COllision Avoidance Library (RUCOAL):
collision detection and distance computation.

Status: pre-release (0.x).
The API may still change between minor versions.

Documentation: <https://hubernikus.github.io/rucoal/>

Source code, building from source and issue tracker: <https://github.com/hubernikus/rucoal>

![Distance and penetration between a box and a capsule](https://github.com/hubernikus/rucoal/releases/latest/download/distance-pypi.gif)
![Contacts between a torus mesh and a terrain mesh](https://github.com/hubernikus/rucoal/releases/latest/download/mesh_contacts-pypi.gif)

## Overview

All lengths are in metres.

### Geometries

- Primitive shapes:
  box, sphere, ellipsoid, capsule, cone, cylinder, triangle, plane and halfspace.
- Convex polytopes from points and faces,
  with vertex neighbours for hill-climbing support queries.
- Triangle meshes and point clouds as bounding volume hierarchies (BVH),
  loaded from STL or OBJ files or built from vertices and triangles.
- Height fields:
  a regular grid of elevations with a BVH over its cells.
- Occupancy octrees,
  read from and written to the `.bt` binary format;
  each occupied leaf is a box.

### Bounding volumes

AABB, OBB, RSS (rectangle swept sphere), kIOS (spheres intersected with an OBB),
OBBRSS, and k-DOPs with 16, 18 or 24 slab directions.
BVH trees split nodes at the mean or median of the primitive centres,
or at the centre of the node's volume.

### Queries

- `collide` reports whether two geometries intersect,
  with up to `num_max_contacts` contacts (point, normal, penetration depth)
  and, on request, a lower bound on the distance.
- `distance` returns the minimum distance, the nearest points and the normal,
  and a signed distance when the geometries penetrate.
- Contact patch computation turns a collision into planar contact patches.
- Shape pairs with a closed-form solution use it:
  sphere with sphere, box, capsule, cylinder or triangle;
  capsule with capsule;
  triangle with triangle;
  every shape with a plane or halfspace.
- Every other convex pair runs GJK on the Minkowski difference.
  Variants: plain, Polyak or Nesterov acceleration.
  Convergence criteria: default, duality gap or hybrid, each relative or absolute.
  The initial guess is a fixed direction, a cached result or the bounding volume centres.
  When GJK finds the shapes intersecting, EPA computes the penetration depth and normal.
- BVH, height field and octree queries traverse both trees,
  prune pairs of disjoint bounding volumes,
  and run the shape query on the leaves.

### Broad phase

`DynamicAABBTreeCollisionManager` keeps many collision objects in a dynamic AABB tree
and runs collision or distance callbacks only on pairs whose boxes are close,
within one manager or between two.

### Serialization

In Python, transforms, shapes, AABBs, BVH models and height fields pickle.

## Usage

### Python

Wheels on PyPI need Python 3.12 or newer.

```sh
pip install rucoal
```

```python
import rucoal

sphere = rucoal.Sphere(0.5)
cube = rucoal.Box(1.0, 1.0, 1.0)
at_origin = rucoal.Transform3s()

far = rucoal.Transform3s()
far.setTranslation([2.0, 0.0, 0.0])
result = rucoal.DistanceResult()
print(rucoal.distance(sphere, at_origin, cube, far, rucoal.DistanceRequest(), result))
# 1.0

near = rucoal.Transform3s()
near.setTranslation([0.8, 0.0, 0.0])
result = rucoal.CollisionResult()
rucoal.collide(sphere, at_origin, cube, near, rucoal.CollisionRequest(), result)
print(result.isCollision(), round(result.getContact(0).penetration_depth, 9))
# True -0.2
```

## License

BSD-3-Clause, see [LICENSE](https://github.com/hubernikus/rucoal/blob/main/LICENSE).
Third-party notices are in [THIRD_PARTY_NOTICES](https://github.com/hubernikus/rucoal/blob/main/THIRD_PARTY_NOTICES).
Algorithms are derived from the C++ library [coal](https://github.com/coal-library/coal) (BSD-3-Clause).
