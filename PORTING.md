# Porting plan

The reference implementation is coal 3.0.3, the release pinned for the end-to-end parity tests.
Sizes are non-blank C++ lines in the reference.

## Principles
- Port faithfully, file by file; keep the reference's algorithms, tolerances and branch order.
- Ported code does not name the reference or its source files in comments or doc comments; the parity tests verify it against the reference.
- The upstream copyright lines in `THIRD_PARTY_NOTICES` are mandatory.
- Scalar is `f64` only.
- `Transform3s` stays a rotation matrix plus translation, so results match bit for bit where possible.
- Python bindings mirror the reference's Python API names (`Sphere`, `Transform3s`, `DistanceRequest`, `distance`, ...).
  The end-to-end tests then run the same calls against both packages and compare.
- One feature = Rust port + Rust tests + binding + stub + end-to-end parity test, in one pull request.
- Parity tolerance: analytic code 1e-12 m; GJK/EPA within the request tolerance.
  Witness points and normals of GJK/EPA results get the square root of that tolerance.
  1e-12 m is about 50 times the largest change of the reference's analytic results under ulp-level input noise.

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
- `math`: `Transform3s` and tools (`data_types.h`, `math/transform.h`, `internal/tools.h`).
- `shape`: all shape structs from `geometric_shapes.h` (data only, no algorithms).
- `collision`: `CollisionRequest/Result`, `DistanceRequest/Result`, `Contact` (`collision_data.h`, ~1.6k).
- Bindings for these types, and the parity test pattern switched to the reference API names.

### M1 Convex primitives (parallel tracks A, B, C, E, F)
Goal: distance and collision between any two primitive or convex shapes, matching the reference.

| Track | Reference source | Size | Parallel within track |
|---|---|---|---|
| A narrowphase | `narrowphase/support_functions`, `minkowski_difference`, `gjk.cpp`, `narrowphase.h` | ~4k | no: one owner, in order |
| B analytic pairs | `src/distance/*.cpp`, `narrowphase/details.h` | ~2k | yes: each of the 27 pairs separately |
| C bounding volumes | `src/BV/*`, `include/coal/BV/*` | ~3k | yes: each BV type separately |
| E triangle intersection | `intersect.cpp`, `internal/intersect.hxx` | ~0.7k | small, one owner |
| F shape utilities | `shape/geometric_shapes_utility.cpp` | ~1.1k | yes: per shape |

Track A is the critical path and the riskiest numerically.
Port GJK and EPA with all variants (Polyak, Nesterov) and convergence criteria from the start; parity tests include near-touching and deep penetration cases.

### M2 Meshes (tracks D, G, H, then T)
Goal: mesh-mesh and mesh-shape distance and collision with OBBRSS, as robots use for URDF meshes.
- D BVH model (`src/BVH/*`, ~2.4k): needs AABB and OBB/RSS from C.
- G convex hull (`shape/convex.hxx`, Qhull): parallel; compare hulls as vertex sets, not by order.
- H mesh loading (`mesh_loader`, assimp → `stl_io`/`tobj` crates): parallel.
- T traversal (`internal/traversal_node_*`, `traversal_recurse.cpp`, ~4k): after A, B, C, D, E.

### M3 Objects and dispatch (tracks X, K, S)
Goal: public `collide()` / `distance()` on `CollisionObject`s.
- X dispatch (`collision_func_matrix`, `distance_func_matrix`, `collision.cpp`, `distance.cpp`, ~1.5k): Rust generics and `match` replace the function matrices.
- K broadphase: start with the dynamic AABB tree only (`broadphase_dynamic_AABB_tree*`); needs only AABB and `CollisionObject`, so it can start during M1.
- S serialization: serde derives, any time after M0.

### M4 Extras (tracks P, Q)
- P contact patches (`contact_patch*`, ~1.4k): after A and X.
- Q height fields (~1.1k with traversal), then octree (needs an octomap replacement; decide then).
- Other broadphase variants only on demand.

## Where to add code
Layout set up in M0, so tracks add or fill files and rarely touch shared ones.

### Rust (`crates/rucoal/src/`)
- One Rust file per reference file, snake_case: `include/coal/X/Y.h` + `src/X/Y.cpp` -> `<module>/y.rs`.
- Modules: `math`, `shape`, `bv`, `bvh`, `narrowphase`, `traversal`, `collision`, `broadphase`, `mesh_loader`.
- Every file of the M1 tracks already exists with only a doc comment and is declared in its `mod.rs`.
  Fill it; do not edit `mod.rs` or `lib.rs`, so the M1 branches do not conflict.
  - A: `narrowphase/{support_functions,minkowski_difference,gjk,gjk_solver}.rs`.
    `gjk_solver.rs` is `narrowphase.h` (clippy rejects `narrowphase::narrowphase`).
  - B: `narrowphase/distance/<pair>.rs`, one per `src/distance/<pair>.cpp` (26 files).
    Put the pair's functions from `src/narrowphase/details.h` in the same file.
  - C: `bv/{aabb,obb,rss,obbrss,kios,kdop}.rs`.
  - E: `narrowphase/intersect.rs`.
  - F: `shape/geometric_shapes_utility.rs`, as `impl` blocks on the shape structs.
    This includes the inline methods of `geometric_shapes.h` not ported in M0:
    volume, inertia, COM, inflation, `Halfspace`/`Plane` `signedDistance` and `distance`.
  - G: `shape/convex.rs`; it fills `ConvexBase` and may reshape its fields.
  - H: `mesh_loader/`; K: `broadphase/`. Each owns its `mod.rs` and adds files there.
- Later tracks add their files plus one `pub mod` line, after the tracks before them have merged:
  - D: `bvh/`; T: `traversal/`.
  - X: `collision/collide.rs` (`collision.cpp`; clippy rejects `collision::collision`), `collision/distance.rs`, and `CollisionGeometry`/`CollisionObject` in `collision/collision_object.rs`.
  - P: `collision/contact_patch.rs`.
- S adds serde derives to existing structs; it is the one M1 track that edits M0 files.
- New dependencies go into `Cargo.toml` and `Cargo.lock`, which conflict between branches; rebase and let cargo regenerate the lock file.
- Inheritance becomes composition: `shape.base` (`ShapeBase`), `request.query` (`QueryRequest`), `result.query` (`QueryResult`).
- Generic code over shapes uses the `Shape` trait (`base()`, `node_type()`).
- Shapes hold only their own data and `ShapeBase`.
  The `CollisionGeometry` fields (`aabb_local`, `aabb_center`, `aabb_radius`, ...) belong to X's `CollisionGeometry`, as do the `o1`/`o2` pointers of `Contact` and `DistanceResult`.
- Errors where the reference throws `std::invalid_argument` return `rucoal::Error::InvalidArgument` with the same message.

### Python bindings (`crates/rucoal-py/src/`)
- One file per area, each with a `register` function called from `lib.rs`:
  `math.rs`, `shape.rs`, `collision.rs` (M0), and empty ones for later tracks:
  `gjk.rs` (A: `gjk.cc`), `bv.rs` (C: `AABB`), `mesh_loader.rs` (H), `broadphase.rs` (K), `bvh.rs` (D: `BVHModel`).
  Fill your area's file and remove its `#[expect(clippy::unnecessary_wraps)]`; `lib.rs` needs no edit.
- New class: add it to the file and one `m.add_class::<...>()?;` line in its `register`, before the final `Ok(())`.
- Another new area: add `<area>.rs`, `mod <area>;` and one `<area>::register(m)?` line in `lib.rs`.
- Classes follow the reference Python hierarchy: shapes extend `ShapeBase`, which extends `CollisionGeometry`.
  G's `ConvexBase`/`Convex` extend `ShapeBase` (via `shape_init`); D's `BVHModel` and Q's height fields and octree extend `CollisionGeometry`.
  X takes any geometry as `&Bound<PyCollisionGeometry>` and casts to the concrete classes.
- F adds methods every shape has (`computeVolume`, ...) to `shape_class!`, and methods of one shape to its `shape_class!` call.
- Helpers: `py_enum!` mirrors a rucoal enum; `shape_class!` defines a shape class with the `ShapeBase` methods and its copy constructor;
  `query_request_class!`/`query_result_class!` add the `QueryRequest`/`QueryResult` attributes;
  `copy_arg` and `no_overload` implement the overloaded constructors (`#[pyo3(signature = (*args))]`).
- Vectors cross as lists (`math::vec3`, `math::list3`); the reference returns numpy arrays, so tests compare with `np.asarray`.
  Exception: `CollisionObject.getTranslation`/`getRotation` return numpy arrays, since callers do arithmetic on them.
  numpy is therefore a runtime dependency.
- `python/rucoal/__init__.py` star-imports the native module: no edit needed.
- `python/rucoal/_rucoal.pyi` has one section per binding file, headed by a dashed comment naming the file.
  Add each signature to the section of the file that defines the binding.
  camelCase names are allowed in the stub by per-file ruff ignores.
- Binding quirks are kept for API compatibility, not fixed:
  `DistanceRequest(enable_nearest_points, rel_err, abs_err)` passes `rel_err` to `enable_signed_distance` (as a bool) and `abs_err` to `rel_err`.
- Parity tests: `python/tests/e2e/test_<feature>_parity.py`.
  The reference needs numpy arrays for Eigen arguments; rucoal also accepts lists.

## Parallel work in practice
- One worktree per track: `git -C ~/Code/rucoal worktree add <track> -b <type>/<track>`.
- Every worktree builds and tests in its own `./dev.sh` container (separate `target/`).
- Merge M0 before starting any track; merge tracks in the order of the graph.
- Most parallel at the start of M1: A (1 owner) + B (up to 27 pairs) + C (6 BV types) + E + F + H + G + S + K.
- Benchmarks against the reference (criterion in Rust, the same cases timed in its Python API) start once A lands.

## Rough effort (one experienced developer per track)

| Milestone | Effort | Wall time with parallel tracks |
|---|---|---|
| M0 | 1 week | 1 week |
| M1 | 6-8 weeks total | 3-4 weeks (A is the critical path) |
| M2 | 5-7 weeks total | 3 weeks |
| M3 | 3-4 weeks total | 2 weeks |
| M4 | 4-6 weeks total | 3 weeks |

## Releasing
`.github/workflows/release.yaml` builds abi3 wheels (manylinux and musllinux x86_64/aarch64, macOS x86_64/arm64, Windows x86_64/arm64), the sdist and the crate.
A `v*` tag publishes to PyPI and crates.io and creates a GitHub release with SHA256SUMS and build provenance.
`workflow_dispatch` and pull requests touching packaging files build everything and publish nothing.
1. Bump `version` in `[workspace.package]` of `Cargo.toml` and run `cargo update -w` so `Cargo.lock` follows.
2. Merge that to `main`.
3. Tag the merge commit: `git tag -a vX.Y.Z -m vX.Y.Z`.
4. Push the tag: `git push origin vX.Y.Z`.

Nothing is built or published if the tag differs from the workspace version.
If one registry fails after the other published, use "Re-run failed jobs".
"Re-run all jobs" fails, since both registries reject an existing version.

One-time setup:
- GitHub: create the environment `release` (Settings, Environments).
  Limit its deployments to tags matching `v*`, so no branch can publish.
  It has no required reviewer, so a pushed `v*` tag publishes right away.
- PyPI: on project `rucoal`, Publishing, add a GitHub trusted publisher: owner `hubernikus`, repository `rucoal`, workflow `release.yaml`, environment `release`.
- crates.io: on crate `rucoal`, Settings, Trusted Publishing, add GitHub: owner `hubernikus`, repository `rucoal`, workflow `release.yaml`, environment `release`.
- No tokens are stored; both registries accept the short-lived OIDC credentials of that job.
