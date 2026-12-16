# Broad phase

![Broad phase over moving spheres](../media/broadphase-light.gif#only-light)
![Broad phase over moving spheres](../media/broadphase-docs-dark.gif#only-dark)

With many objects, testing every pair is quadratic.
`DynamicAABBTreeCollisionManager` keeps the objects' world boxes in a dynamic tree
and calls a callback only for pairs whose boxes overlap (collision)
or are closer than the best distance so far (distance).

The usual loop:

1. Register the objects and call `setup`.
2. Each step, move the objects, recompute their boxes and call `update`.
3. Call `collide` or `distance` with a callback.

Default callbacks run the narrow phase on each pair and accumulate the result;
`CollisionCallBackCollect` only collects the candidate pairs.
A manager also queries one object, or the objects of a second manager, against its own.

=== "Python"

    ```python
    --8<-- "examples/broadphase.py"
    ```

=== "Rust"

    In Rust the manager stores handles of your own type implementing `BroadPhaseObject`,
    which gives the world box of an object.

    ```rust
    --8<-- "crates/rucoal/examples/broadphase.rs"
    ```
