"""Visual hull meshes generated from the hull formula (no files to download, no Isaac needed to build them).

    path = wigley_usd(HULL)        # writes ~/.cache/usv_lab/wigley_<dims>.usda once, returns its path

The mesh is the drawn shape only. Physics is unchanged: forces come from usv_core's buoyancy columns for the same
formula, and mass and inertia are set from HullGeometry, so swapping the box for this mesh changes no number.

Shape: below the waterline the classic Wigley hull, y = (B/2)(1 - (2x/L)^2)(1 - (z/T)^2) for -T <= z <= 0; above it
the waterline section carried straight up to a flat deck at z = F (freeboard), or, if the hull has a bow_freeboard, to
a deck rising toward the stem (the line of HullCfg.bow_rise). A hull of shape "planing" is drawn as its V bottom, chines,
upright sides and cut-off stern (`planing_mesh`, on HullCfg's own lines). Coordinates are about the body origin, which is the
centre of mass the env uses (HullCfg.com), x forward, y port, z up, in metres.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

CACHE = Path(os.environ.get("USV_LAB_CACHE", "~/.cache/usv_lab")).expanduser()


def wigley_mesh(length: float, beam: float, draft: float, freeboard: float, com=(0.0, 0.0, 0.0),
                stations: int = 41, depth_rows: int = 8, bow_freeboard: float | None = None):
    """(points [(x, y, z)], quads [(i, j, k, l)]) for a closed hull surface (deck included)."""
    L, B, T, F = length, beam, draft, freeboard
    rise = 0.0 if bow_freeboard is None else bow_freeboard - F
    zs = [F, 0.0] + [-T * k / depth_rows for k in range(1, depth_rows + 1)]          # deck edge, waterline, ..., keel
    points, rings = [], []
    for i in range(stations):
        x = -L / 2 + L * i / (stations - 1)
        along = 1.0 - (2 * x / L) ** 2
        zs[0] = F + rise * (2 * max(x, 0.0) / L) ** 2               # deck edge of this station
        half = [(B / 2) * along * ((1.0 - (z / T) ** 2) if z < 0 else 1.0) for z in zs]
        ring = []
        for z, y in zip(zs, half):                                  # port side, deck edge down to the keel
            ring.append(len(points))
            points.append((x - com[0], y - com[1], z - com[2]))
        for z, y in list(zip(zs, half))[-2::-1]:                     # starboard side, back up to the deck edge
            ring.append(len(points))
            points.append((x - com[0], -y - com[1], z - com[2]))
        rings.append(ring)
    quads = []
    m = len(rings[0])
    for a, b in zip(rings, rings[1:]):
        for k in range(m):                                           # the edge k -> k+1 wraps across the deck
            quads.append((a[k], a[(k + 1) % m], b[(k + 1) % m], b[k]))
    return points, quads


def planing_mesh(hull, stations: int = 61):
    """The same for a usv_core HullCfg of shape "planing": per station deck edge, chine, keel, chine, deck edge."""
    points, quads = [], []
    L, T, tan = hull.length, hull.draft, math.tan(math.radians(hull.deadrise))
    for i in range(stations):
        x = L / 2 - L * (1 - i / (stations - 1)) ** 2                       # closer together in the rounded bow
        half, keel, deck = hull.chine(x) / 2, hull.keel_rise(x) - T, hull.freeboard + hull.bow_rise(x)
        for y, z in ((half, deck), (half, keel + half * tan), (0.0, keel), (-half, keel + half * tan), (-half, deck)):
            points.append((x - hull.com[0], y - hull.com[1], z - hull.com[2]))
    ring = lambda i: range(5 * i, 5 * i + 5)
    for a, b in zip(map(ring, range(stations - 1)), map(ring, range(1, stations))):
        quads += [(a[k], a[(k + 1) % 5], b[(k + 1) % 5], b[k]) for k in range(5)]        # the last one is the deck
    s = ring(0)
    quads += [(s[4], s[3], s[1], s[0]), (s[3], s[2], s[2], s[1])]                         # the stern
    return points, quads


def mesh_volume(points, quads) -> float:
    """Volume enclosed by a closed quad surface (divergence theorem, triangles fanned from each quad's first vertex)."""
    v = 0.0
    for q in quads:
        for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
            (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = (points[i] for i in t)
            v += (x1 * (y2 * z3 - z2 * y3) - y1 * (x2 * z3 - z2 * x3) + z1 * (x2 * y3 - y2 * x3)) / 6.0
    return abs(v)


def wigley_usd(hull, name: str | None = None) -> str:
    """Write the hull of a usv_core HullCfg as a USD mesh (once; cached by its dimensions) and return the path."""
    L, B, T, F, bow = hull.length, hull.beam, hull.draft, hull.freeboard, hull.bow_freeboard
    sheer = "" if bow is None else f"_bow{bow:g}"
    planing = getattr(hull, "shape", "wigley") == "planing"
    if planing:
        nose = B if hull.bow_length is None else hull.bow_length
        sheer += f"_v{hull.deadrise:g}_nose{nose:g}_comx{hull.com[0]:g}".replace("-", "m")
    name = name or f"{'planing' if planing else 'wigley_v2'}_{L:g}x{B:g}x{T:g}x{F:g}_com{hull.com[2]:g}{sheer}".replace(".", "p")
    path = CACHE / f"{name}.usda"
    if path.exists():
        return str(path)
    points, quads = planing_mesh(hull) if planing else wigley_mesh(L, B, T, F, hull.com, bow_freeboard=bow)
    CACHE.mkdir(parents=True, exist_ok=True)
    pts = ", ".join(f"({x:.5f}, {y:.5f}, {z:.5f})" for x, y, z in points)
    idx = ", ".join(str(i) for q in quads for i in q)
    text = f'''#usda 1.0
(
    defaultPrim = "Hull"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "Hull" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    def Mesh "mesh"
    {{
        uniform bool doubleSided = 1
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [{", ".join("4" for _ in quads)}]
        int[] faceVertexIndices = [{idx}]
        point3f[] points = [{pts}]
        float3[] extent = [({-L / 2 - hull.com[0]:.5f}, {-B / 2:.5f}, {-T - hull.com[2]:.5f}), ({L / 2 - hull.com[0]:.5f}, {B / 2:.5f}, {(F if bow is None else bow) - hull.com[2]:.5f})]
    }}
}}
'''
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)                       # atomic: two processes starting at once never read half a file
    return str(path)
