"""Collision between two triangle meshes with bounding volume hierarchies."""

import numpy as np

import rucoal


def mesh(vertices: np.ndarray, triangles: np.ndarray) -> rucoal.BVHModelOBBRSS:
    """Mesh of `vertices` and `triangles`, with its hierarchy built."""
    m = rucoal.BVHModelOBBRSS()
    m.beginModel(len(triangles), len(vertices))
    m.addSubModel(vertices, triangles)
    m.endModel()
    return m


def grid(n: int, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Square grid of `n` x `n` cells, `size` metres wide, in the plane z = 0."""
    x, y = np.meshgrid(
        np.linspace(-size / 2, size / 2, n + 1),
        np.linspace(-size / 2, size / 2, n + 1),
        indexing="ij",
    )
    vertices = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    i, j = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    corner = i * (n + 1) + j
    triangles = np.concatenate(
        [
            np.column_stack([corner, corner + n + 1, corner + n + 2]),
            np.column_stack([corner, corner + n + 2, corner + 1]),
        ]
    )
    return vertices, triangles


def cube(edge: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a closed cube of edge `edge`, centred at the origin."""
    vertices = np.array([[(i >> k) & 1 for k in range(3)] for i in range(8)], float) - 0.5
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    triangles = np.array([t for a, b, c, d in faces for t in ((a, b, c), (a, c, d))])
    return vertices * edge, triangles


ground = mesh(*grid(10, 2.0))
block = mesh(*cube(0.5))
print(f"ground: {ground.num_tris} triangles, block: {block.num_tris} triangles")

# The block sinks 1 cm into the ground.
ground_tf = rucoal.Transform3s()
block_tf = rucoal.Transform3s([0.1, 0.05, 0.24])
request = rucoal.CollisionRequest(rucoal.CONTACT, 4)
result = rucoal.CollisionResult()
n = rucoal.collide(ground, ground_tf, block, block_tf, request, result)
print(f"{n} contacts")
for c in result.getContacts():
    print(
        f"  triangles {c.b1} and {c.b2}: depth {c.penetration_depth:.4f} m at {np.round(c.pos, 3)}"
    )
