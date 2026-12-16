# rucoal

RUst COllision Avoidance Library (RUCOAL):
collision detection and distance computation.

Status: pre-release (0.x).
The API may still change between minor versions.

Documentation: <https://hubernikus.github.io/rucoal/>

<!-- repo-only -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/hubernikus/rucoal/releases/latest/download/distance-github-dark.gif">
  <img alt="Distance and penetration between a box and a capsule" src="https://github.com/hubernikus/rucoal/releases/latest/download/distance-light.gif">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/hubernikus/rucoal/releases/latest/download/mesh_contacts-github-dark.gif">
  <img alt="Contacts between a torus mesh and a terrain mesh" src="https://github.com/hubernikus/rucoal/releases/latest/download/mesh_contacts-light.gif">
</picture>
<!-- /repo-only -->
<!-- rust-only
Source code, building from source and issue tracker: <https://github.com/hubernikus/rucoal>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/hubernikus/rucoal/releases/latest/download/distance-crates-dark.gif">
  <img alt="Distance and penetration between a box and a capsule" src="https://github.com/hubernikus/rucoal/releases/latest/download/distance-light.gif">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/hubernikus/rucoal/releases/latest/download/mesh_contacts-crates-dark.gif">
  <img alt="Contacts between a torus mesh and a terrain mesh" src="https://github.com/hubernikus/rucoal/releases/latest/download/mesh_contacts-light.gif">
</picture>
/rust-only -->
<!-- python-only
Source code, building from source and issue tracker: <https://github.com/hubernikus/rucoal>

![Distance and penetration between a box and a capsule](https://github.com/hubernikus/rucoal/releases/latest/download/distance-pypi.gif)
![Contacts between a torus mesh and a terrain mesh](https://github.com/hubernikus/rucoal/releases/latest/download/mesh_contacts-pypi.gif)
/python-only -->

<!-- --8<-- [start:overview] -->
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

<!-- rust-only -->
With the `serde` feature, transforms, shapes, BVH models, height fields,
bounding volumes other than k-DOPs, requests and results
derive `Serialize` and `Deserialize`.
<!-- /rust-only -->

<!-- python-only -->
In Python, transforms, shapes, AABBs, BVH models and height fields pickle.
<!-- /python-only -->

## Usage

<!-- rust-only -->
### Rust

```sh
cargo add rucoal
cargo add rucoal --features serde  # optional: serde support
```

```rust
use rucoal::collision::{
    CollisionRequest, CollisionResult, DistanceRequest, DistanceResult, collide, distance,
};
use rucoal::math::{Transform3s, Vec3s};
use rucoal::shape::{Box, Sphere};

let sphere = Sphere::new(0.5);
let cube = Box::new(1.0, 1.0, 1.0);
let at_origin = Transform3s::identity();

// Centres 2 m apart: 1 m gap.
let far = Transform3s::from_translation(Vec3s::new(2.0, 0.0, 0.0));
let mut request = DistanceRequest::default();
let mut result = DistanceResult::default();
let d = distance(&sphere, &at_origin, &cube, &far, &mut request, &mut result).unwrap();
assert!((d - 1.0).abs() < 1e-9);

// Centres 0.8 m apart: 0.2 m overlap.
let near = Transform3s::from_translation(Vec3s::new(0.8, 0.0, 0.0));
let mut request = CollisionRequest::default();
let mut result = CollisionResult::default();
collide(&sphere, &at_origin, &cube, &near, &mut request, &mut result).unwrap();
assert!(result.is_collision());
let depth = result.contacts()[0].penetration_depth;
assert!((depth + 0.2).abs() < 1e-9);
```
<!-- /rust-only -->

<!-- python-only -->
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
<!-- /python-only -->

<!-- --8<-- [end:overview] -->
<!-- repo-only -->
### From source

Development runs in a Docker container built from `Dockerfile`:

```sh
./dev.sh                # shell in the container
./dev.sh make ci        # lint and test, Rust and Python
PYTHON=0 ./dev.sh make test  # Rust only
./dev.sh make media     # render and check the docs animations
./dev.sh make docs      # build the docs site into site/
RUCOAL_PORT=8000 ./dev.sh make docs-serve  # live docs preview on localhost:8000
```

In a `./dev.sh` shell, `make build` builds the crates
and installs the Python package in editable mode;
the container is removed on exit.
Without Docker, with Rust 1.100 or newer,
`cargo build -p rucoal` builds the Rust crate
and `pip install .` builds and installs the Python package.

## Benchmarks

`./dev.sh make bench` times the queries in Rust (`crates/rucoal/benches/queries.rs`)
and through the Python bindings (`bench/compare.py`).
<!-- /repo-only -->

## License

BSD-3-Clause, see [LICENSE](https://github.com/hubernikus/rucoal/blob/main/LICENSE).
Third-party notices are in [THIRD_PARTY_NOTICES](https://github.com/hubernikus/rucoal/blob/main/THIRD_PARTY_NOTICES).
Algorithms are derived from the C++ library [coal](https://github.com/coal-library/coal) (BSD-3-Clause).
