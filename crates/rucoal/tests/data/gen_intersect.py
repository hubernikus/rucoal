"""Generate reference triangle distances with coal for crates/rucoal/tests/intersect.rs.

coal's Python API does not expose TriangleDistance. coal.distance between two single-triangle
BVHModelOBBRSS reaches it: the leaf test is TriangleDistance::sqrTriDistance with the relative
rotation and translation of the second model.

Each line of tri_distance.txt holds S (9 values), T (9), the rotation R (9, row major) and
translation t (3) applied to T, coal's distance and its nearest points on S and on the
transformed T (3 + 3), all in metres.

Run in the dev container: python crates/rucoal/tests/data/gen_intersect.py
"""

from pathlib import Path

import coal  # ty: ignore[import-not-found] -- cmeel installs coal via a .pth path ty does not follow
import numpy as np

CASES = 200
# Special cases, T untransformed: coplanar (apart, overlapping, sharing an edge), parallel planes,
# touching at a vertex, edge-edge, crossing, and degenerate (collinear or coincident vertices).
SPECIAL = [
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[2, 0, 0], [3, 0, 0], [2, 1, 0]]),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0.2, 0.2, 0], [1.2, 0.2, 0], [0.2, 1.2, 0]]),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 1, 0], [1, 1, 0]]),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 0.5], [1, 0, 0.5], [0, 1, 0.5]]),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0.5, 0.5, 1], [1.5, 0.5, 1], [0.5, 1.5, 1]]),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0.25, 0.25, 0.3], [0.3, 0.2, 1], [0.2, 0.3, 1]]),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 0], [-1, 0, 0], [0, 0, -1]]),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0.5, -1, 1], [0.5, 1, 1], [0.5, 0, 2]]),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0.2, 0.2, -1], [0.2, 0.2, 1], [1, 1, 0]]),
    ([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 0], [1, 1, 1], [2, 1, 0]]),
    ([[0, 0, 0], [0, 0, 0], [0, 0, 0]], [[1, 1, 1], [2, 1, 1], [1, 2, 1]]),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0.3, 0.3, 2], [0.3, 0.3, 2], [0.3, 0.3, 2]]),
]
OUT = Path(__file__).with_name("tri_distance.txt")


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Rotation matrix from a uniformly random unit quaternion."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return coal.Quaternion(*q).toRotationMatrix()


def mesh(vertices: np.ndarray) -> coal.BVHModelOBBRSS:
    """BVH model of the single triangle with the given vertex rows."""
    model = coal.BVHModelOBBRSS()
    model.beginModel(1, 3)
    model.addTriangle(*vertices)
    model.endModel()
    return model


def main() -> None:
    """Write the special cases and CASES random triangle pairs."""
    rng = np.random.default_rng(20261215)
    request = coal.DistanceRequest()
    lines = []
    cases = [(np.array(s, float), np.array(t, float), np.eye(3), np.zeros(3)) for s, t in SPECIAL]
    for i in range(CASES):
        # Every other pair is pushed close together so that many overlap.
        spread_m = 1.5 if i % 2 else 0.2
        cases.append(
            (
                rng.uniform(-1.0, 1.0, size=(3, 3)),
                rng.uniform(-1.0, 1.0, size=(3, 3)),
                random_rotation(rng),
                rng.uniform(-spread_m, spread_m, size=3),
            )
        )
    for s, t, rot, trans in cases:
        result = coal.DistanceResult()
        coal.distance(
            mesh(s),
            coal.Transform3s(),
            mesh(t),
            coal.Transform3s(rot, trans),
            request,
            result,
        )
        values = [
            *s.ravel(),
            *t.ravel(),
            *rot.ravel(),
            *trans,
            result.min_distance,
            *result.getNearestPoint1(),
            *result.getNearestPoint2(),
        ]
        lines.append(" ".join(repr(float(v)) for v in values))
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
