# Porting plan

Port of coal 3.0.3 (the release pinned for the end-to-end tests).
Sizes are non-blank C++ lines in coal.

## Principles
- Port faithfully, file by file; keep coal's algorithms, tolerances and branch order.
- Every ported function names its coal source file in its doc comment.
- Scalar is `f64` only (coal's `CoalScalar` is `double`).
- `Transform3s` stays a rotation matrix plus translation, like coal, so results match bit for bit where possible.
- Python bindings mirror coal's Python API names (`Sphere`, `Transform3s`, `DistanceRequest`, `distance`, ...).
  The end-to-end tests then run the same calls against `coal` and `rucoal` and compare.
- One feature = Rust port + Rust tests + binding + stub + end-to-end parity test, in one pull request.
- Parity tolerance: analytic code 1e-12 m; GJK/EPA within the request tolerance coal uses.
  Witness points and normals of GJK/EPA results get the square root of that tolerance.
  1e-12 m is about 50 times the largest change of coal's analytic results under ulp-level input noise.

## Dependency graph

```
M0 foundation ──┬── A  narrowphase: support → Minkowski → GJK → EPA → GJKSolver
                ├── B  analytic shape pairs (27 files, independent)
                ├── C  bounding volumes (AABB, OBB, RSS, OBBRSS, kIOS, kDOP, independent)
                ├── E  triangle intersection (intersect.cpp)
                ├── F  shape utilities (computeBV, volume, inertia)
                ├── G  convex hull construction (Qhull replacement)
                ├── H  mesh loading (STL, OBJ)
                └── S  serialization (serde)
C ───────────── D  BVH model: fitter, splitter, build
C + objects ─── K  broadphase: dynamic AABB tree
A + B + C + D + E ── T  traversal: BVH-BVH, BVH-shape, shape-shape
T ───────────── X  dispatch: collide(), distance(), ComputeCollision/ComputeDistance
A + X ───────── P  contact patches
T + X ───────── Q  height fields, then octree
```

## Milestones and tracks

### M0 Foundation (sequential, first)
Blocks everything; one person, about 1 week.
- Module layout in `crates/rucoal/src/`: `math`, `shape`, `bv`, `bvh`, `narrowphase`, `traversal`, `collision`.
  Later tracks then only add files, so parallel branches rarely conflict.
- `math`: `Transform3s`, coal's tools (`data_types.h`, `math/transform.h`, `internal/tools.h`).
- `shape`: all shape structs from `geometric_shapes.h` (data only, no algorithms).
- `collision`: `CollisionRequest/Result`, `DistanceRequest/Result`, `Contact` (`collision_data.h`, ~1.6k).
- Bindings for these types, and the parity test pattern switched to coal's API names.

### M1 Convex primitives (parallel tracks A, B, C, E, F)
Goal: distance and collision between any two primitive or convex shapes, matching coal.

| Track | coal source | Size | Parallel within track |
|---|---|---|---|
| A narrowphase | `narrowphase/support_functions`, `minkowski_difference`, `gjk.cpp`, `narrowphase.h` | ~4k | no: one owner, in order |
| B analytic pairs | `src/distance/*.cpp`, `narrowphase/details.h` | ~2k | yes: each of the 27 pairs separately |
| C bounding volumes | `src/BV/*`, `include/coal/BV/*` | ~3k | yes: each BV type separately |
| E triangle intersection | `intersect.cpp`, `internal/intersect.hxx` | ~0.7k | small, one owner |
| F shape utilities | `shape/geometric_shapes_utility.cpp` | ~1.1k | yes: per shape |

Track A is the critical path and the riskiest numerically.
Port GJK and EPA with coal's variants (Polyak, Nesterov) and convergence criteria from the start; parity tests include near-touching and deep penetration cases.

### M2 Meshes (tracks D, G, H, then T)
Goal: mesh-mesh and mesh-shape distance and collision with OBBRSS, as robots use for URDF meshes.
- D BVH model (`src/BVH/*`, ~2.4k): needs AABB and OBB/RSS from C.
- G convex hull (`shape/convex.hxx`, Qhull): parallel; compare hulls as vertex sets, not by order.
- H mesh loading (`mesh_loader`, assimp → `stl_io`/`tobj` crates): parallel.
- T traversal (`internal/traversal_node_*`, `traversal_recurse.cpp`, ~4k): after A, B, C, D, E.

### M3 Objects and dispatch (tracks X, K, S)
Goal: coal's public `collide()` / `distance()` on `CollisionObject`s.
- X dispatch (`collision_func_matrix`, `distance_func_matrix`, `collision.cpp`, `distance.cpp`, ~1.5k): Rust generics and `match` replace the function matrices.
- K broadphase: start with the dynamic AABB tree only (`broadphase_dynamic_AABB_tree*`); needs only AABB and `CollisionObject`, so it can start during M1.
- S serialization: serde derives, any time after M0.

### M4 Extras (tracks P, Q)
- P contact patches (`contact_patch*`, ~1.4k): after A and X.
- Q height fields (~1.1k with traversal), then octree (needs an octomap replacement; decide then).
- Other broadphase variants only on demand.

## Parallel work in practice
- One worktree per track: `git -C ~/Code/rucoal worktree add <track> -b <type>/<track>`.
- Every worktree builds and tests in its own `./dev.sh` container (separate `target/`).
- Merge M0 before starting any track; merge tracks in the order of the graph.
- Most parallel at the start of M1: A (1 owner) + B (up to 27 pairs) + C (6 BV types) + E + F + H + G + S + K.
- Benchmarks against coal (criterion in Rust, the same cases timed in coal's Python API) start once A lands.

## Rough effort (one experienced developer per track)

| Milestone | Effort | Wall time with parallel tracks |
|---|---|---|
| M0 | 1 week | 1 week |
| M1 | 6-8 weeks total | 3-4 weeks (A is the critical path) |
| M2 | 5-7 weeks total | 3 weeks |
| M3 | 3-4 weeks total | 2 weeks |
| M4 | 4-6 weeks total | 3 weeks |
