# Height fields and octrees

![An ellipsoid colliding with a height field](../media/heightfield-light.gif#only-light)
![An ellipsoid colliding with a height field](../media/heightfield-docs-dark.gif#only-dark)

A height field is a regular grid of elevations over a rectangle,
with a BVH (AABB or OBBRSS) over its cells.
Row 0 of the height matrix is the side at maximum y.
Heights below the minimum height are clamped to it,
and `updateHeights` replaces the heights of the same grid in place.
Height fields collide with every shape but triangles;
distance queries are not available.

An octree stores occupancy cells of a fixed resolution.
Make one from a point cloud with `makeOctree`,
or read the `.bt` binary format with `MeshLoader.loadOctree`.
Each occupied leaf is a box;
octrees collide with and measure distances to shapes, meshes and other octrees.

```python
--8<-- "examples/heightfield_octree.py"
```
