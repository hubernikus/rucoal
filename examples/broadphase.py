"""Broad phase over moving spheres.

A dynamic AABB tree reports the pairs whose boxes overlap, and the narrow phase checks only those.
"""

import numpy as np

import rucoal

# Six spheres on a circle, all heading for the centre.
angles = np.arange(6) * 2 * np.pi / 6
starts = 2.0 * np.column_stack([np.cos(angles), np.sin(angles), np.zeros(6)])
velocities = -0.2 * starts
bodies = [rucoal.CollisionObject(rucoal.Sphere(0.25), rucoal.Transform3s(p)) for p in starts]

manager = rucoal.DynamicAABBTreeCollisionManager()
manager.registerObjects(bodies)
manager.setup()

for step in range(5):
    for body, v in zip(bodies, velocities, strict=True):
        body.setTranslation(body.getTranslation() + v)
        body.computeAABB()
    manager.update()

    candidates = rucoal.CollisionCallBackCollect(len(bodies) ** 2)
    manager.collide(candidates)
    colliding = 0
    for a, b in candidates.getCollisionPairs():
        result = rucoal.CollisionResult()
        colliding += rucoal.collide(a, b, rucoal.CollisionRequest(), result) > 0
    print(f"step {step}: {candidates.numCollisionPairs()} candidate pairs, {colliding} colliding")
