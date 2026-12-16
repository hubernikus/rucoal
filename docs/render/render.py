"""Render the documentation animations as GIFs, then check them.

Usage: python docs/render/render.py OUT_DIR

Each scene is rendered once per page background it is shown on, `<scene>-<page>.gif`,
so its corners match that page's background exactly.
Every scene is deterministic: fixed seeds, camera, frame count and frame rate.
Each GIF is rendered twice and must come out byte for byte the same.
Every scene loops seamlessly: frame `FRAMES`, one period on, must equal frame 0.
"""

import io
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

import rucoal

WIDTH_PX, HEIGHT_PX, DPI = 560, 360, 80
FPS = 20
FRAMES = 60
GIF_COLORS = 64
MAX_GIF_BYTES = 5 * 1024 * 1024
BORDER_PX = 3
MIN_FRAME_STD = 2.0
LIGHT = np.array([0.4, -0.5, 0.75]) / np.linalg.norm([0.4, -0.5, 0.75])
ROOT = Path(__file__).resolve().parents[2]
RELEASE_MEDIA = "https://github.com/hubernikus/rucoal/releases/latest/download/"

type Mesh = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Theme:
    """Page background and the drawing colours that keep their contrast on it."""

    bg: str
    ink: str = "#1f2328"
    blue: str = "#3b7dd8"
    orange: str = "#e8833a"
    grey: str = "#9aa4ad"
    red: str = "#d43f3a"
    green: str = "#2a9d5b"


def dark(bg: str) -> Theme:
    """Theme for a dark page background: light ink, brighter marks."""
    return Theme(bg, "#e6edf3", "#5a9cf0", "#f0954e", "#a3adb7", "#f2665f", "#3fbf72")


# Background of the area each page shows the animations on; pages with the same colour share
# `light`. Sources: GitHub Primer --bgColor-default; crates.io --surface of the readme card;
# PyPI body background (no dark mode, and its sanitizer drops <source>); MkDocs Material
# --md-default-bg-color of the slate scheme, hsl(225deg 15% 14%).
PAGES = {
    "light": Theme("#ffffff"),
    "github-dark": dark("#0d1117"),
    "crates-dark": dark("#141413"),
    "pypi": Theme("#fdfdfd"),
    "docs-dark": dark("#1e2129"),
}
README_PAGES = tuple(PAGES)
DOCS_PAGES = ("light", "docs-dark")


@dataclass(frozen=True)
class Scene:
    """Animation: a name, a function drawing frame `i` onto a figure, and its pages."""

    name: str
    draw: Callable[[Figure, int, Theme], None]
    pages: tuple[str, ...]


# ---------------------------------------------------------------- geometry for drawing


def grid_mesh(points: np.ndarray) -> Mesh:
    """Triangles of a (rows, cols, 3) grid of points."""
    rows, cols, _ = points.shape
    i, j = (a.ravel() for a in np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij"))
    c = i * cols + j
    tris = np.concatenate(
        [np.column_stack([c, c + cols, c + cols + 1]), np.column_stack([c, c + cols + 1, c + 1])]
    )
    return points.reshape(-1, 3), tris


def unit_sphere(n: int = 18) -> np.ndarray:
    """(n, 2n, 3) grid of points on the unit sphere."""
    theta, phi = np.meshgrid(
        np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n), indexing="ij"
    )
    return np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1
    )


def ellipsoid_mesh(radii: tuple[float, float, float]) -> Mesh:
    """Triangle mesh of an ellipsoid with half axes `radii`."""
    return grid_mesh(unit_sphere() * np.array(radii))


def capsule_mesh(radius: float, length: float) -> Mesh:
    """Triangle mesh of a capsule along z: a cylinder of `length` with hemispherical caps."""
    s = unit_sphere() * radius
    s[..., 2] += np.sign(s[..., 2]) * length / 2
    return grid_mesh(s)


def box_mesh(sides: tuple[float, float, float]) -> Mesh:
    """Triangle mesh of a box with side lengths `sides`, centred at the origin."""
    v = (np.array([[(i >> k) & 1 for k in range(3)] for i in range(8)], float) - 0.5) * sides
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return v, np.array([t for a, b, c, d in faces for t in ((a, b, c), (a, c, d))])


def torus_mesh(major: float, minor: float, n: int = 28) -> Mesh:
    """Triangle mesh of a torus around z, closed in both directions."""
    u, v = np.meshgrid(
        np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, 2 * np.pi, n // 2 + 1), indexing="ij"
    )
    ring = major + minor * np.cos(v)
    pts = np.stack([ring * np.cos(u), ring * np.sin(u), minor * np.sin(v)], axis=-1)
    return grid_mesh(pts)


def rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    """Rotation about x, then y, then z, in radians."""
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return snap(rot_z @ rot_y @ rot_x)


def snap(x: np.ndarray) -> np.ndarray:
    """`x` rounded so float noise in the motion vanishes and frame `FRAMES` equals frame 0."""
    return np.round(x, 9)


def bvh(mesh: Mesh) -> rucoal.BVHModelOBBRSS:
    """BVH of `mesh`."""
    m = rucoal.BVHModelOBBRSS()
    m.beginModel(len(mesh[1]), len(mesh[0]))
    m.addSubModel(mesh[0], mesh[1])
    m.endModel()
    return m


# ---------------------------------------------------------------- drawing


def axes3d(
    fig: Figure, half_extent: float, center: tuple[float, float, float], azim: float
) -> Axes3D:
    """Bare 3D axes over the whole figure, equal scale, fixed elevation."""
    ax = fig.add_axes((0, 0, 1, 1), projection="3d")
    assert isinstance(ax, Axes3D)  # noqa: S101 -- narrows the type for the checker
    ax.set_axis_off()
    # 3D axes still paint their background square with axes hidden.
    ax.set_facecolor(fig.get_facecolor())
    ax.computed_zorder = False
    for set_lim, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center, strict=True):
        set_lim(c - half_extent, c + half_extent)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.view_init(elev=24, azim=float(snap(np.array(azim))))
    return ax


def shaded(meshes: list[tuple[Mesh, np.ndarray, np.ndarray, str, float]]) -> Poly3DCollection:
    """Shade every (mesh, rotation, translation, colour, alpha) into one depth-sorted collection."""
    polys, colors = [], []
    for (v, t), rot, pos, color, alpha in meshes:
        world = v @ rot.T + pos
        tri = world[t]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        lit = 0.45 + 0.55 * np.abs(n @ LIGHT)
        rgb = np.array(mpl.colors.to_rgb(color))
        colors.extend(
            np.column_stack([np.clip(lit[:, None] * rgb, 0, 1), np.full(len(tri), alpha)])
        )
        polys.extend(tri)
    return Poly3DCollection(polys, facecolors=colors, edgecolors=colors, linewidths=0.3, zorder=1)


def label(fig: Figure, theme: Theme, title: str, line: str, color: str | None = None) -> None:
    """Title and one status line in the top left corner."""
    fig.text(0.03, 0.93, title, fontsize=13, weight="bold", color=theme.ink)
    fig.text(0.03, 0.86, line, fontsize=11, family="monospace", color=color or theme.ink)


def phase(i: int) -> float:
    """Frame `i` as an angle that closes the loop after `FRAMES` frames."""
    return 2 * np.pi * i / FRAMES


# ---------------------------------------------------------------- scenes

BOX_SIDES = (0.8, 0.8, 0.8)
CAPSULE = (0.18, 0.7)
BOX = rucoal.Box(*BOX_SIDES)
CAPSULE_SHAPE = rucoal.Capsule(*CAPSULE)


def draw_distance(fig: Figure, i: int, theme: Theme) -> None:
    """Swing a capsule through a turning box: nearest points, or penetration when they overlap."""
    t = phase(i)
    box_rot = rotation(0.3, 0.2, t)
    cap_rot = rotation(np.pi / 2 + 0.4 * np.sin(t), 0.3, 0.8)
    cap_pos = snap(np.array([1.05 * np.cos(t), 0.0, 0.25 * np.sin(2 * t)]))
    request = rucoal.DistanceRequest()
    request.enable_signed_distance = True
    result = rucoal.DistanceResult()
    d = rucoal.distance(
        BOX,
        rucoal.Transform3s(box_rot, [0, 0, 0]),
        CAPSULE_SHAPE,
        rucoal.Transform3s(cap_rot, cap_pos),
        request,
        result,
    )
    ax = axes3d(fig, 1.0, (0, 0, 0), azim=-60)
    ax.add_collection3d(
        shaded(
            [
                (box_mesh(BOX_SIDES), box_rot, np.zeros(3), theme.blue, 0.55),
                (capsule_mesh(*CAPSULE), cap_rot, cap_pos, theme.orange, 0.9),
            ]
        )
    )
    p1, p2 = np.array(result.getNearestPoint1()), np.array(result.getNearestPoint2())
    color = theme.green if d > 0 else theme.red
    ax.plot(*np.column_stack([p1, p2]), color=color, lw=2.5, zorder=3)
    ax.scatter(*np.column_stack([p1, p2]), color=color, s=28, depthshade=False, zorder=4)
    status = f"distance    {d:6.3f} m" if d > 0 else f"penetration {-d:6.3f} m"
    label(fig, theme, "GJK / EPA distance", status, color)


TERRAIN_N = 24
TERRAIN_SIZE = 3.0


def terrain_heights(n: int, size: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wavy terrain sampled on an (n + 1) x (n + 1) grid."""
    x, y = np.meshgrid(
        np.linspace(-size / 2, size / 2, n + 1),
        np.linspace(-size / 2, size / 2, n + 1),
        indexing="ij",
    )
    return x, y, 0.12 * np.sin(2.2 * x) * np.cos(1.7 * y)


_tx, _ty, _tz = terrain_heights(TERRAIN_N, TERRAIN_SIZE)
TERRAIN = grid_mesh(np.stack([_tx, _ty, _tz], axis=-1))
TERRAIN_BVH = bvh(TERRAIN)
TORUS = torus_mesh(0.42, 0.13)
TORUS_BVH = bvh(TORUS)
MAX_CONTACTS = 200


def draw_mesh_contacts(fig: Figure, i: int, theme: Theme) -> None:
    """Glide a torus mesh over a terrain mesh: every triangle pair contact as a point."""
    t = phase(i)
    rot = rotation(0.5 * np.sin(t), 0.35 * np.cos(t), t)
    pos = snap(np.array([0.8 * np.cos(t), 0.6 * np.sin(t), 0.2 + 0.1 * np.sin(3 * t)]))
    request = rucoal.CollisionRequest(rucoal.CONTACT, MAX_CONTACTS)
    result = rucoal.CollisionResult()
    n = rucoal.collide(
        TERRAIN_BVH, rucoal.Transform3s(), TORUS_BVH, rucoal.Transform3s(rot, pos), request, result
    )
    ax = axes3d(fig, 1.05, (0, 0, 0.1), azim=-50 + 20 * np.sin(t))
    ax.add_collection3d(
        shaded(
            [
                (TERRAIN, np.eye(3), np.zeros(3), theme.grey, 1.0),
                (TORUS, rot, pos, theme.blue, 0.6),
            ]
        )
    )
    if n:
        pts = np.array([c.pos for c in result.getContacts()])
        ax.scatter(*pts.T, color=theme.red, s=14, depthshade=False, zorder=4)
    label(
        fig,
        theme,
        "BVH mesh collision",
        f"{n:3d} contacts  ({len(TERRAIN[1])} x {len(TORUS[1])} triangles)",
        theme.red if n else None,
    )


BODIES = 28
ARENA = (4.0, 2.6)
RADIUS_RANGE = (0.05, 0.14)


_rng = np.random.default_rng(7)
RADII = _rng.uniform(*RADIUS_RANGE, BODIES)
# Each sphere swings about its centre, one or two full swings per axis and loop.
SWING = _rng.uniform(0.15, 0.5, (BODIES, 2))
SWINGS = _rng.integers(1, 3, (BODIES, 2))
SWING_PHASE = _rng.uniform(0, 2 * np.pi, (BODIES, 2))
CENTERS = _rng.uniform(RADII[:, None] + SWING, np.array(ARENA) - RADII[:, None] - SWING)


def draw_broadphase(fig: Figure, i: int, theme: Theme) -> None:
    """Spheres move in a plane; the dynamic AABB tree reports overlapping boxes, GJK confirms."""
    pos, radii = snap(CENTERS + SWING * np.sin(SWINGS * phase(i) + SWING_PHASE)), RADII
    objects = [
        rucoal.CollisionObject(rucoal.Sphere(r), rucoal.Transform3s([x, y, 0.0]))
        for (x, y), r in zip(pos, radii, strict=True)
    ]
    manager = rucoal.DynamicAABBTreeCollisionManager()
    manager.registerObjects(objects)
    manager.setup()
    candidates = rucoal.CollisionCallBackCollect(BODIES * BODIES)
    manager.collide(candidates)
    index = {id(o): k for k, o in enumerate(objects)}
    boxed, hit, pairs_hit = set(), set(), 0
    for a, b in candidates.getCollisionPairs():
        pair = {index[id(a)], index[id(b)]}
        boxed |= pair
        if rucoal.collide(a, b, rucoal.CollisionRequest(), rucoal.CollisionResult()):
            hit |= pair
            pairs_hit += 1
    ax = fig.add_axes((0.02, 0.02, 0.96, 0.78))
    ax.set_xlim(-0.05, ARENA[0] + 0.05)
    ax.set_ylim(-0.05, ARENA[1] + 0.05)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), *ARENA, fill=False, ec=theme.grey, lw=1))
    rects = [Rectangle((x - r, y - r), 2 * r, 2 * r) for (x, y), r in zip(pos, radii, strict=True)]
    rect_colors = [theme.orange if k in boxed else theme.grey for k in range(BODIES)]
    ax.add_collection(
        PatchCollection(rects, facecolor="none", edgecolor=rect_colors, lw=1, ls="--")
    )
    circles = [Circle((x, y), r) for (x, y), r in zip(pos, radii, strict=True)]
    circle_colors = [theme.red if k in hit else theme.blue for k in range(BODIES)]
    ax.add_collection(
        PatchCollection(circles, facecolor=circle_colors, edgecolor="none", alpha=0.85)
    )
    label(
        fig,
        theme,
        "Dynamic AABB tree broad phase",
        f"{candidates.numCollisionPairs():2d} box pairs of {BODIES * (BODIES - 1) // 2}, "
        f"{pairs_hit:2d} colliding",
        theme.orange,
    )


HF_N = 30
HF_SIZE = 3.0
_hx, _hy = (
    np.linspace(-HF_SIZE / 2, HF_SIZE / 2, HF_N + 1),
    np.linspace(HF_SIZE / 2, -HF_SIZE / 2, HF_N + 1),
)
_HX, _HY = np.meshgrid(_hx, _hy)
HF_HEIGHTS = (
    0.25 + 0.18 * np.sin(1.8 * _HX + 0.5) * np.cos(2.1 * _HY) + 0.08 * np.cos(3.3 * _HX * _HY)
)
HEIGHT_FIELD = rucoal.HeightFieldOBBRSS(HF_SIZE, HF_SIZE, HF_HEIGHTS.tolist())
HF_MESH = grid_mesh(np.stack([_HX, _HY, HF_HEIGHTS], axis=-1))
ELLIPSOID = (0.28, 0.2, 0.16)
ELLIPSOID_SHAPE = rucoal.Ellipsoid(*ELLIPSOID)


def draw_heightfield(fig: Figure, i: int, theme: Theme) -> None:
    """Skim an ellipsoid over a height field: contact points and depth where it dips in."""
    t = phase(i)
    rot = rotation(0.0, 0.3 * np.sin(t), t + np.pi / 2)
    pos = snap(np.array([0.85 * np.cos(t), 0.85 * np.sin(t), 0.45 + 0.15 * np.sin(2 * t)]))
    request = rucoal.CollisionRequest(rucoal.CONTACT, MAX_CONTACTS)
    result = rucoal.CollisionResult()
    n = rucoal.collide(
        HEIGHT_FIELD,
        rucoal.Transform3s(),
        ELLIPSOID_SHAPE,
        rucoal.Transform3s(rot, pos),
        request,
        result,
    )
    ax = axes3d(fig, 1.15, (0, 0, 0.4), azim=-60)
    ax.add_collection3d(
        shaded(
            [
                (HF_MESH, np.eye(3), np.zeros(3), theme.grey, 1.0),
                (ellipsoid_mesh(ELLIPSOID), rot, pos, theme.orange, 0.75),
            ]
        )
    )
    if n:
        contacts = result.getContacts()
        pts = np.array([c.pos for c in contacts])
        ax.scatter(*pts.T, color=theme.red, s=14, depthshade=False, zorder=4)
        depth = max(-c.penetration_depth for c in contacts)
        status = f"{n:2d} contacts, depth {depth:5.3f} m"
    else:
        status = "no contact"
    label(fig, theme, "Height field collision", status, theme.red if n else None)


SCENES = [
    Scene("distance", draw_distance, README_PAGES),
    Scene("mesh_contacts", draw_mesh_contacts, README_PAGES),
    Scene("broadphase", draw_broadphase, DOCS_PAGES),
    Scene("heightfield", draw_heightfield, DOCS_PAGES),
]


# ---------------------------------------------------------------- output and checks


def frames(scene: Scene, theme: Theme) -> list[np.ndarray]:
    """RGB frames 0 to `FRAMES` of `scene`: one period and the frame that closes the loop."""
    out = []
    for i in range(FRAMES + 1):
        fig = plt.figure(figsize=(WIDTH_PX / DPI, HEIGHT_PX / DPI), dpi=DPI, facecolor=theme.bg)
        scene.draw(fig, i, theme)
        fig.canvas.draw()
        out.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())  # ty: ignore[unresolved-attribute] -- Agg canvas
        plt.close(fig)
    return out


def rgb8(color: str) -> tuple[int, int, int]:
    """8-bit RGB of a hex colour."""
    r, g, b = (round(255 * c) for c in mpl.colors.to_rgb(color))
    return r, g, b


def gif_bytes(rgb: list[np.ndarray], bg: str) -> bytes:
    """Looping GIF of `rgb` with one adaptive palette per frame and `bg` kept exact."""
    images = []
    for f in rgb:
        im = Image.fromarray(f).quantize(
            GIF_COLORS, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        )
        # The quantizer averages the background with nearby shades; pin it to the page colour.
        palette = im.getpalette() or []
        corner = im.getpixel((0, 0))
        assert isinstance(corner, int)  # noqa: S101 -- palette image pixels are indices
        palette[3 * corner : 3 * corner + 3] = rgb8(bg)
        im.putpalette(palette)
        images.append(im)
    buf = io.BytesIO()
    images[0].save(
        buf,
        "GIF",
        save_all=True,
        append_images=images[1:],
        duration=1000 // FPS,
        loop=0,
        disposal=1,
    )
    return buf.getvalue()


def check_gif(path: Path, bg: str) -> list[str]:
    """Problems of the GIF at `path`: size, frames, loop, blank frames, border off `bg`."""
    problems = []
    if path.stat().st_size > MAX_GIF_BYTES:
        problems.append(f"{path.name}: {path.stat().st_size} bytes > {MAX_GIF_BYTES}")
    with Image.open(path) as im:
        if (im.n_frames, im.size) != (FRAMES, (WIDTH_PX, HEIGHT_PX)):
            problems.append(
                f"{path.name}: {im.n_frames} frames of {im.size}, "
                f"want {FRAMES} of {(WIDTH_PX, HEIGHT_PX)}"
            )
        if im.info.get("loop") != 0:
            problems.append(f"{path.name}: loop count {im.info.get('loop')}, want 0 (forever)")
        for k in range(im.n_frames):
            im.seek(k)
            f = np.asarray(im.convert("RGB"), float)
            if f.std() < MIN_FRAME_STD:
                problems.append(f"{path.name}: frame {k} is blank")
            border = np.concatenate(
                [
                    f[:BORDER_PX].reshape(-1, 3),
                    f[-BORDER_PX:].reshape(-1, 3),
                    f[:, :BORDER_PX].reshape(-1, 3),
                    f[:, -BORDER_PX:].reshape(-1, 3),
                ]
            )
            if (border != rgb8(bg)).any():
                problems.append(f"{path.name}: frame {k} draws on the border or misses {bg}")
    return problems


def referenced_media() -> set[str]:
    """GIF names the READMEs and docs pages show, from the release or from docs/media."""
    pages = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]
    pattern = re.compile(rf"(?:{re.escape(RELEASE_MEDIA)}|media/)([\w-]+\.gif)")
    return {m for p in pages for m in pattern.findall(p.read_text(encoding="utf-8"))}


def main(out: Path) -> int:
    """Render every scene on each of its pages into `out`; return 1 if a check fails."""
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    rendered = set()
    for scene in SCENES:
        for page in scene.pages:
            theme = PAGES[page]
            name = f"{scene.name}-{page}.gif"
            rgb = frames(scene, theme)
            if not np.array_equal(rgb[FRAMES], rgb[0]):
                problems.append(f"{name}: frame {FRAMES} differs from frame 0, the loop jumps")
            gif = gif_bytes(rgb[:FRAMES], theme.bg)
            if gif_bytes(frames(scene, theme)[:FRAMES], theme.bg) != gif:
                problems.append(f"{name}: two renders differ")
            path = out / name
            path.write_bytes(gif)
            rendered.add(name)
            problems += check_gif(path, theme.bg)
            print(f"{path}: {len(gif) / 1e6:.2f} MB")
    referenced = referenced_media()
    problems += [f"{n}: shown on a page but not rendered" for n in sorted(referenced - rendered)]
    problems += [f"{n}: rendered but shown on no page" for n in sorted(rendered - referenced)]
    for p in problems:
        print(f"error: {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:  # noqa: PLR2004 -- program name and one argument
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
