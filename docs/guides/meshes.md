# Meshes and BVHs

![Contacts between a torus mesh and a terrain mesh](../media/mesh_contacts-light.gif#only-light)
![Contacts between a torus mesh and a terrain mesh](../media/mesh_contacts-docs-dark.gif#only-dark)

Triangle meshes and point clouds are bounding volume hierarchies (BVH).
Build one from vertices and triangles,
or load an STL or OBJ file with `MeshLoader`.
The bounding volume type sets the speed of the traversal:
OBBRSS is a good default for both collision and distance.
AABB, OBB, RSS, kIOS and k-DOPs (16, 18, 24) are also available;
k-DOPs and kIOS support collision only.

A query between two meshes traverses both trees,
skips pairs of disjoint bounding volumes
and tests the triangle pairs at the leaves.
Each contact names the triangles involved (`b1`, `b2`).

=== "Python"

    ```python
    --8<-- "examples/mesh_collision.py"
    ```

=== "Rust"

    ```rust
    --8<-- "crates/rucoal/examples/mesh_collision.rs"
    ```

To move vertices without rebuilding the tree,
replace them between `beginReplaceModel` and `endReplaceModel`,
which refits the bounding volumes.
`buildConvexHull` computes the convex hull of a mesh,
which then queries as a convex shape.
