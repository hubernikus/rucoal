"""Queries against a height field and an occupancy octree."""

import numpy as np

import rucoal

# Height field: 2 m x 2 m, heights on a 21 x 21 grid; row 0 is at y = +1 m.
x, y = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(1, -1, 21))
heights = 0.1 * np.sin(3 * x) * np.cos(3 * y)
terrain = rucoal.HeightFieldOBBRSS(2.0, 2.0, heights.tolist())

# Height fields support collision queries with shapes.
ball = rucoal.Sphere(0.1)
low = rucoal.Transform3s([0.2, 0.3, 0.05])
result = rucoal.CollisionResult()
n = rucoal.collide(
    terrain, rucoal.Transform3s(), ball, low, rucoal.CollisionRequest(rucoal.CONTACT, 4), result
)
for c in result.getContacts():
    print(f"ball on terrain: depth {c.penetration_depth:.3f} m at {np.round(c.pos, 3)}")

# Octree: occupied cells of 5 cm around a point cloud of a 0.4 m cube.
rng = np.random.default_rng(0)
cloud = rng.uniform(-0.2, 0.2, (2000, 3))
tree = rucoal.makeOctree(cloud.tolist(), 0.05)
print(f"octree: depth {tree.getTreeDepth()}, {len(tree.toBoxes())} occupied boxes")

result = rucoal.CollisionResult()
touching = rucoal.Transform3s([0.25, 0.0, 0.0])
n = rucoal.collide(tree, rucoal.Transform3s(), ball, touching, rucoal.CollisionRequest(), result)
print(f"ball at x = 0.25 m: {n} contact(s)")

# Octrees also support distance queries.
far = rucoal.Transform3s([0.6, 0.0, 0.0])
d = rucoal.distance(
    tree, rucoal.Transform3s(), ball, far, rucoal.DistanceRequest(), rucoal.DistanceResult()
)
print(f"ball at x = 0.6 m: {d:.3f} m away")
