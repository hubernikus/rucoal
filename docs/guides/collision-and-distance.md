# Collision and distance

![Distance and penetration between a box and a capsule](../media/distance-light.gif#only-light)
![Distance and penetration between a box and a capsule](../media/distance-docs-dark.gif#only-dark)

Two queries work on any supported pair of geometries, each placed by a transform:

- `collide` tells whether they intersect.
  With contacts enabled it reports up to `num_max_contacts` contacts,
  each with a point, a normal and a penetration depth (negative inside).
- `distance` returns the minimum distance, the nearest points and the normal.
  With `enable_signed_distance` it also measures penetration:
  the distance is then minus the depth.

Which to use:

| Question | Query |
| --- | --- |
| Do they touch? | `collide` with the default request; it stops at the first contact |
| Where and how deep? | `collide` with contacts, or `distance` with signed distance |
| How far apart, and where are the closest points? | `distance` |
| Safety margin | `collide` with `security_margin`, cheaper than `distance` |

Shape pairs with a closed-form solution use it, such as sphere-sphere or anything with a plane.
Every other convex pair runs GJK on the Minkowski difference,
and EPA once GJK finds them intersecting.

=== "Python"

    ```python
    --8<-- "examples/distance.py"
    ```

=== "Rust"

    ```rust
    --8<-- "crates/rucoal/examples/distance.rs"
    ```

Prepared queries (`ComputeCollision`, `ComputeDistance`) fix the pair once
and skip the dispatch on repeated calls with new transforms.
`compute_contact_patch` (`computeContactPatch` in Python) turns a collision result
into planar contact patches.
