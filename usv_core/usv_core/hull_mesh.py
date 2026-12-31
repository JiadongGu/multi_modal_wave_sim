"""A hull from a 3D model: read it, turn it, find how deep it floats, and cut it into the buoyancy columns of hull.py.

    model = Model.load("boat.obj", unit="mm", ahead="y", up="z")     # OBJ, STL; USD where pxr is installed (Isaac's Python)
    hull = float_hull(model, mass=900.0).hull                        # a HullCfg: HullGeometry(hull) and all that follows work

The frame of a Model: x ahead of the middle of its length, y left of the middle of its breadth, z over its lowest point [m].
The frame of the hull is that of hull.py: x ahead of the middle of the water line, z over the still water; `hull.origin` is its zero
in the frame of the Model.

Straight lines go up through the model at some 100,000 places. On each,
  bottom   the first surface met from below
  top      where the solid that reaches into the water ends: the deck. A roof or an arch over it keeps no water out; a closed body
           that stands on it (a case, a house) does. Where nothing reaches the water (a bridge between two hulls, a deck wider than
           the hull): the end of the first solid
  hollow   a cockpit or an open boat counts as full up to the height where water would run in over its edge
All between bottom and top counts, so the water between a pod and the hull over it does too. The lines are gathered by the cells of a
grid, a cell in up to three columns: through the water line, over it, under it. So weight, draft and water plane are those of the model
whatever the grid; the righting is a little weak, as the breadth within a cell is lost (`Floating.lost`).

A model need not be closed: only what is seen from below and from above counts. `Model.faults` says what is wrong and what to do.
Needs numpy only.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .hull import HullCfg
from .windage import WindageCfg

UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "inch": 0.0254, "foot": 0.3048}
PHYSICS = "RigidBodyAPI", "CollisionAPI", "ArticulationRootAPI", "MassAPI", "Joint"        # in a USD file
FINE = 512, 256                              # lines along and across
HOLE = 0.01                                  # more of the plan than this missing from the bottom: refused


class ModelError(ValueError):
    """problems: one sentence each, with what to do."""

    def __init__(self, *problems: str) -> None:
        self.problems = list(problems)
        super().__init__("\n".join(problems))


# ---- files

def read(path) -> tuple[np.ndarray, dict]:
    """(triangles [M, 3, 3] as they stand in the file, what the file says of itself: unit [m], colour [M, 3])."""
    path = Path(path)
    if not path.exists():
        raise ModelError(f"there is no file {path}.")
    kind, says = path.suffix.lower(), {}
    if kind == ".obj":
        tri, says = _obj(path)
    elif kind == ".stl":
        tri = _stl(path)
    elif kind in (".usd", ".usda", ".usdc", ".usdz"):
        tri, says = _usd(path)
    else:
        raise ModelError(f"{path.name}: OBJ, STL and USD can be read. Save the model as one of these.")
    if not len(tri):
        raise ModelError(f"{path.name}: there is no surface in this file.")
    if not np.isfinite(tri).all():
        raise ModelError(f"{path.name}: some corners are not numbers. Save the model again.")
    return tri, says


def _obj(path) -> tuple[np.ndarray, dict]:
    v, f, paints, now, paint = [], [], {}, (0.55, 0.57, 0.6), []
    try:
        for line in path.read_text(errors="replace").replace("\\\n", " ").splitlines():
            w = line.split()
            if w and w[0] == "v":
                v.append([float(c) for c in w[1:4]])
            elif w and w[0] == "f":
                k = [int(c.split("/")[0]) for c in w[1:]]
                k = [i - 1 if i > 0 else len(v) + i for i in k]
                f += [(k[0], b, c) for b, c in zip(k[1:], k[2:])]
                paint += [now] * (len(k) - 2)
            elif w and w[0] == "mtllib" and (path.parent / " ".join(w[1:])).exists():
                name = None
                for m in map(str.split, (path.parent / " ".join(w[1:])).read_text(errors="replace").splitlines()):
                    if m and m[0] == "newmtl":
                        name = " ".join(m[1:])
                    elif m and m[0] == "Kd":
                        paints[name] = tuple(map(float, m[1:4]))
            elif w and w[0] == "usemtl":
                now = paints.get(" ".join(w[1:]), (0.55, 0.57, 0.6))
        return np.array(v, float).reshape(-1, 3)[np.array(f, int).reshape(-1, 3)], {"colour": np.array(paint)}
    except (ValueError, IndexError) as e:
        raise ModelError(f"{path.name}: this OBJ file cannot be read ({e}). Save the model again.") from None


def _stl(path) -> np.ndarray:
    raw = path.read_bytes()
    count = int.from_bytes(raw[80:84], "little") if len(raw) >= 84 else -1
    if len(raw) == 84 + 50 * count:
        return np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count, 84)["v"].astype(float)
    rows = [w[1:4] for w in map(str.split, raw.decode(errors="replace").splitlines()) if w[:1] == ["vertex"]]
    try:
        return np.array(rows, float).reshape(-1, 3, 3)
    except ValueError:
        raise ModelError(f"{path.name}: this STL file is damaged or cut short. Save the model again.") from None


def _usd(path) -> tuple[np.ndarray, dict]:
    """In a process of its own: the package pxr must not be loaded before Isaac has started, or Isaac finds two of them and stops."""
    with tempfile.TemporaryDirectory() as tmp:
        out, home = Path(tmp) / "model.npz", str(Path(__file__).resolve().parents[1])
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [home, os.environ.get("PYTHONPATH")]))}
        run = subprocess.run([sys.executable, "-c", "import sys; from usv_core.hull_mesh import _usd_here; _usd_here(*sys.argv[1:])",
                              str(path), str(out)], env=env, capture_output=True, text=True)
        if run.returncode or not out.exists():
            why = " ".join((run.stderr or run.stdout).split())[-160:]
            if "No module named 'pxr'" in why:
                raise ModelError(f"{path.name}: USD can only be read where the package pxr is, as in Isaac's Python. Use that, or save the "
                                 "model as OBJ or STL.")
            raise ModelError(f"{path.name}: this USD file cannot be read ({why}).")
        with np.load(out) as f:
            return f["tri"], {"unit": float(f["unit"]), "plain": bool(f["plain"])}


def _usd_here(path: str, out: str) -> None:
    """What `_usd` runs: triangles and unit; plain: all under the default prim and nothing in it for a physics engine."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(path)
    root, places, tris = stage.GetDefaultPrim(), UsdGeom.XformCache(), [np.zeros((0, 3, 3))]
    plain = bool(root) and root.GetParent() == stage.GetPseudoRoot()
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        plain &= not any(w in s for s in (*map(str, prim.GetAppliedSchemas()), str(prim.GetTypeName())) for w in PHYSICS)
        if not prim.IsA(UsdGeom.Mesh):
            continue
        plain &= bool(root) and prim.GetPath().HasPrefix(root.GetPath())
        mesh, drawn = UsdGeom.Mesh(prim), UsdGeom.Imageable(prim)
        if drawn.ComputeVisibility() == "invisible" or drawn.ComputePurpose() in ("guide", "proxy"):
            continue
        p, n, k = (np.array(a.Get()) for a in (mesh.GetPointsAttr(), mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr()))
        if p.ndim != 2 or not n.size:
            continue
        p = (np.c_[p, np.ones(len(p))] @ np.array(places.GetLocalToWorldTransform(prim)))[:, :3]
        first = np.repeat(np.cumsum(n) - n, n - 2)                                           # each face as a fan about its first corner
        step = np.arange(len(first)) - np.repeat(np.cumsum(n - 2) - (n - 2), n - 2) + 1
        t = p[np.stack([k[first], k[first + step], k[first + step + 1]], 1)]
        tris.append(t[:, ::-1] if mesh.GetOrientationAttr().Get() == "leftHanded" else t)
    np.savez(out, tri=np.concatenate(tris), unit=UsdGeom.GetStageMetersPerUnit(stage), plain=plain)


# ---- lines through triangles

def _lines(tri: np.ndarray, low, step, count) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lines along z at low + (k + 1/2) step, k < count, through triangles: (line, height, faces up), sorted by line and height. Of two
    triangles that share an edge, exactly one has a line on it: the edge is worked out the same way for both."""
    p, count = (tri[..., :2] - low) / step - 0.5, np.array(count)
    a, b = np.clip(np.ceil(p.min(1)).astype(int), 0, count), np.clip(np.floor(p.max(1)).astype(int) + 1, 0, count)
    n, size = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), np.maximum(b - a, 0)
    pairs = size[:, 0] * size[:, 1] * (n[:, 2] != 0)
    order, out = np.flatnonzero(pairs), []
    for part in np.split(order, np.flatnonzero(np.diff(np.cumsum(pairs[order]) // 2_000_000)) + 1) if len(order) else []:
        own = np.repeat(np.arange(len(part)), pairs[part])
        k = np.arange(len(own)) - np.repeat(np.cumsum(pairs[part]) - pairs[part], pairs[part])
        m = part[own]
        i, j = a[m, 0] + k // size[m, 1], a[m, 1] + k % size[m, 1]
        inside = np.zeros(len(m), bool)
        for c, d in ((0, 1), (1, 2), (2, 0)):
            q, r = p[part, c], p[part, d]
            swap = ((q[:, 0] > r[:, 0]) | ((q[:, 0] == r[:, 0]) & (q[:, 1] > r[:, 1])))[:, None]
            q, r = np.where(swap, r, q), np.where(swap, q, r)
            with np.errstate(divide="ignore", invalid="ignore"):
                slope = (r[:, 0] - q[:, 0]) / (r[:, 1] - q[:, 1])
                inside ^= ((q[own, 1] > j) != (r[own, 1] > j)) & (i < q[own, 0] + (j - q[own, 1]) * slope[own])
        m, i, j = m[inside], i[inside], j[inside]
        c, t = tri[m, 0], tri[m, :, 2]
        z = c[:, 2] - (n[m, 0] * (low[0] + (i + 0.5) * step[0] - c[:, 0]) + n[m, 1] * (low[1] + (j + 0.5) * step[1] - c[:, 1])) / n[m, 2]
        out.append((i * count[1] + j, np.clip(z, t.min(1), t.max(1)), n[m, 2] > 0))
    if not out:
        return np.zeros(0, int), np.zeros(0), np.zeros(0, bool)
    line, z, up = (np.concatenate(v) for v in zip(*out))
    order = np.lexsort((up, z, line))                                    # at one height: a solid that begins before one that ends
    return line[order], z[order], up[order]


def _full(ground: np.ndarray) -> np.ndarray:
    """Heights [X, Y] with every hollow filled to where it runs over; -inf is open water."""
    level = np.where(np.isfinite(ground), np.inf, -np.inf)
    for edge in (level[0], level[-1], level[:, 0], level[:, -1]):
        edge[:] = -np.inf
    level = np.maximum(level, ground)
    while True:
        before = level.copy()
        for g, h in ((ground, level), (ground[::-1], level[::-1]), (ground.T, level.T), (ground.T[::-1], level.T[::-1])):
            for k in range(1, len(h)):                                   # water runs on from row to row, in all four directions
                h[k] = np.maximum(g[k], np.minimum(h[k], h[k - 1]))
        if (level == before).all():
            return level


# ---- the model

@dataclass
class Model:
    """Triangles [M, 3, 3] in the frame of the module text: file @ turn + shift. says: what the file says of itself."""

    tri: np.ndarray
    name: str = "model"
    says: dict = field(default_factory=dict)
    turn: np.ndarray = field(default_factory=lambda: np.eye(3))
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @staticmethod
    def load(path, unit: str = "m", ahead: str = "x", up: str = "z") -> "Model":
        tri, says = read(path)
        if ahead[-1] == up[-1]:
            raise ModelError(f"ahead ({ahead}) and up ({up}) are the same axis of the model.")
        x, z = (np.eye(3)["xyz".index(a[-1])] * (-1 if a[0] == "-" else 1) for a in (ahead, up))
        return Model.of(tri, Path(path).name, says, UNITS[unit] * np.stack([x, np.cross(z, x), z], 1))

    @staticmethod
    def of(tri, name: str = "model", says: dict | None = None, turn=None) -> "Model":
        turn = np.eye(3) if turn is None else turn
        tri = np.asarray(tri, float) @ turn
        flat = tri.reshape(-1, 3)
        shift = -np.r_[(flat.min(0) + flat.max(0))[:2] / 2, flat[:, 2].min()]
        return Model(tri + shift, name, says or {}, turn, shift)

    @property
    def size(self) -> np.ndarray:
        """Length, breadth and height over all [m]."""
        return np.ptp(self.tri.reshape(-1, 3), axis=0)

    @property
    def step(self) -> np.ndarray:
        """Distance between the lines, along and across [m]."""
        return self.size[:2] / FINE

    def _cut(self) -> tuple[np.ndarray, np.ndarray]:
        """Every line's crossings, [lines, most on a line]: height (inf: none) and whether the face looks up. Once."""
        if not hasattr(self, "_table"):
            line, z, up = _lines(self.tri, -self.size[:2] / 2, self.step, FINE)
            first = np.r_[True, line[1:] != line[:-1]][:len(line)]
            if len(line) and up[first].mean() > 0.9 and up[np.r_[first[1:], True]].mean() < 0.1:       # the whole model is inside out
                line, z, up = (v[np.lexsort((~up, z, line))] for v in (line, z, ~up))
            begin = np.maximum.accumulate(np.where(first, np.arange(len(line)), 0)) if len(line) else line
            rank = np.arange(len(line)) - begin
            shape = FINE[0] * FINE[1], int(rank.max(initial=0)) + 1
            Z, U = np.full(shape, np.inf), np.zeros(shape, bool)
            Z[line, rank], U[line, rank] = z, up
            if len(line) and up[first].mean() > 0.1 and self.open_edges() == 0:              # faces look any way: in and out take turns
                U = np.isfinite(Z) & (np.arange(shape[1]) % 2 == 1)
            U[:, 0] &= ~U[:, 1:].any(1)                                                      # a part inside out, seen from below
            self._table = Z, U
        return self._table

    def _walls(self) -> np.ndarray:
        """[X, Y] height of the steep faces that stand there, -inf where none: lines straight up miss them."""
        n = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        t = self.tri[abs(n[:, 2]) < 0.5 * np.linalg.norm(n, axis=1)]
        a, b = t.reshape(-1, 3), np.roll(t, -1, 1).reshape(-1, 3)
        many = np.ceil(2 * (abs(b - a)[:, :2] / self.step).max(1)).astype(int) + 1
        own = np.repeat(np.arange(len(a)), many)
        s = (np.arange(len(own)) - np.repeat(np.cumsum(many) - many, many)) / np.maximum(many - 1, 1)[own]
        q = a[own] + s[:, None] * (b - a)[own]
        i, j = np.clip(((q[:, :2] + self.size[:2] / 2) / self.step).astype(int), 0, np.array(FINE) - 1).T
        out = np.full(FINE, -np.inf)
        np.maximum.at(out, (i, j), q[:, 2])
        return out

    def solid(self, level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(bottom, top, top without the hollows filled) [X, Y] with the water at this height; nan where there is no boat."""
        Z, U = self._cut()
        depth = np.zeros(len(Z), int)                                    # inside how many bodies
        begin, end, deck = (np.full(len(Z), np.nan) for _ in range(3))   # deck: the first face up over the water, for a body that never ends
        for z, up in zip(Z.T, U.T):
            on = np.isfinite(z)
            opens, closes = on & ~up & (depth == 0), on & up & (depth == 1)
            begin, deck = np.where(opens, z, begin), np.where(opens, np.nan, deck)
            deck = np.where(on & up & (depth > 0) & np.isnan(deck) & (z > level), z, deck)
            end = np.where(closes & (np.isnan(end) | (begin < level)), z, end)
            depth = np.maximum(depth + on * np.where(up, -1, 1), 0)
        never = (depth > 0) & (np.isnan(end) | (begin < level))
        end = np.where(never, np.where(np.isnan(deck), begin, deck), end)
        bottom = np.where(np.isfinite(Z[:, 0]), Z[:, 0], np.nan)
        raw = np.where(np.isnan(end), bottom, np.maximum(end, bottom)).reshape(FINE)
        ground, bottom = np.where(np.isfinite(raw), raw, -np.inf), bottom.reshape(FINE)
        if (raw == bottom).sum() > 0.05 * np.isfinite(bottom).sum():     # a skin without a deck: its sides hold the water out
            ground = np.maximum(ground, self._walls())
        return bottom, np.where(np.isfinite(bottom), _full(ground), np.nan), raw

    def open_edges(self) -> int:
        """Edges that belong to an odd number of triangles: 0 for a closed surface."""
        if not hasattr(self, "_open"):
            q = np.round(self.tri.reshape(-1, 3) / (1e-6 * self.size.max())).astype(np.int64)
            k = np.unique(q, axis=0, return_inverse=True)[1].reshape(-1, 3)
            k = k[(k[:, 0] != k[:, 1]) & (k[:, 1] != k[:, 2]) & (k[:, 2] != k[:, 0])]
            e = np.sort(np.concatenate([k[:, [0, 1]], k[:, [1, 2]], k[:, [2, 0]]]), 1)
            self._open = int((np.unique(e, axis=0, return_counts=True)[1] % 2).sum())
        return self._open

    def shadow(self, across: int, level: float) -> tuple[float, float, float, float]:
        """What shows over the water, from the side (across = 0) or from ahead (1): area [m^2]; its middle along x or y, and over the water;
        its length along x or y."""
        q = self.tri[..., [across, 2, 1 - across]]
        low, size = q.reshape(-1, 3).min(0)[:2], np.ptp(q.reshape(-1, 3), axis=0)[:2]
        count = np.array([600, 600])
        k = np.unique(_lines(q, low, size / count, count)[0])
        u, z = ((k // 600, k % 600) + np.array([[0.5], [0.5]])) / 600 * size[:, None] + low[:, None]
        u, z = u[z > level], z[z > level] - level
        return (float(len(u) * np.prod(size / count)), float(u.mean()), float(z.mean()), float(np.ptp(u))) if len(u) else (0.0,) * 4

    def _uneven(self, a: int, along: int) -> float:
        """How far the model is from its mirror image across axis a, by the lengths of lines along `along`: 0 the same, 1 nothing alike."""
        q = self.tri[..., [3 - a - along, a, along]]
        flat = q.reshape(-1, 3)
        line, z, _ = _lines(q, flat.min(0)[:2], np.ptp(flat, axis=0)[:2] / 100, (100, 100))
        long, ends = np.zeros(10_000), np.r_[True, line[1:] != line[:-1], True]
        np.add.at(long, line, np.where(ends[1:len(line) + 1], z, 0) - np.where(ends[:len(line)], z, 0))
        long = long.reshape(100, 100)
        return float(np.abs(long - long[:, ::-1]).sum() / max(2 * long.sum(), 1e-12))

    def faults(self) -> list[str]:
        """What makes this model no use as a hull, and what to do about it: a sentence, or nothing."""
        (L, B, H), unit = self.size, float(np.linalg.norm(self.turn[:, 0]))
        shape = f"{L:.3g} m long, {B:.3g} m wide, {H:.3g} m high"
        if min(L, B, H) < 1e-6 * max(L, B, H):
            return [f"the model is flat ({shape}). It has to be the surface of a whole boat."]
        if not math.isclose(self.says.get("unit", unit), unit, rel_tol=0.01):
            own = next((u for u, s in UNITS.items() if math.isclose(s, self.says["unit"], rel_tol=0.01)), f"{self.says['unit']:g} m")
            return [f"the file says of itself that its unit is {own}. Write that as `unit`, or correct the file."]
        if not 0.2 <= L <= 400:
            fits = " or ".join(u for u, s in UNITS.items() if 1 <= L * s / unit <= 60)
            return [f"in this unit the boat is {shape}: the model is in another unit." + (f" Try {fits}." if fits else "")]
        if B > L:
            return [f"the boat is wider than long ({shape}). Give `ahead` another axis, or `up`."]
        Z, U = self._cut()
        bottom, up = Z[:, 0].reshape(FINE), U[:, 0].reshape(FINE)
        plan = np.isfinite(bottom)
        hollow = -_full(np.where(plan, -bottom, -np.inf))                                      # the bottom without what goes up into it
        for spots, what in ((plan & up, "one looks into the boat from below"),
                            (plan & (np.where(plan, bottom, 0) - np.where(plan, hollow, 0) > 0.02 * H), "a hole goes up into it")):
            if spots.sum() > HOLE * plan.sum():
                x, y = (np.argwhere(spots).mean(0) + 0.5) * self.step - self.size[:2] / 2
                return [f"the bottom is not closed: {what} over {spots.sum() * self.step.prod():.2g} m^2, around {x:.2f} m ahead of the middle "
                        f"and {y:.2f} m left. {self.open_edges()} edges of the model are open. Close it (Blender: 3D-Print Toolbox, Make "
                        "Manifold), or give a simple closed hull as `floats_on`."]
        if self._uneven(1, 2) > 0.05 and self._uneven(2, 1) < 0.02:
            return [f"the boat lies on its side: its left and right halves differ, its upper and lower halves are alike ({shape}). "
                    "Give `up` another axis."]
        return []


# ---- floating

@dataclass
class MeshHull(HullCfg):
    """A hull cut from a model, for everything that takes a HullCfg; made by `float_hull`. length and beam are those of the water line."""

    shape: str = "mesh"
    table: tuple = ()                        # a row a column: x, y, area, bottom, top [m, m^2], heights over the still water
    stations: tuple = ()                     # x, breadth at the water line, height of the deck [m]
    hulls: int = 1
    drag_widths: tuple[float, float] = (0.0, 0.0)          # [m] without the gap between hulls: for drag ahead and down, for roll
    windage: WindageCfg | None = None
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def _along(self, x, k):
        s = np.array(self.stations).T
        return np.interp(np.asarray(x, float), s[0], s[k])

    def breadth(self, x):
        return self._along(x, 1) * (abs(np.asarray(x, float)) <= self.length / 2)

    def bow_rise(self, x):
        return self._along(x, 2) - self.freeboard


@dataclass
class Floating:
    """A model afloat, upright. Heights [m] over the still water."""

    hull: MeshHull
    water_plane: float                       # [m^2]
    most: float                              # [kg] it carries with the water at `edge`
    edge: float                              # the lowest place of the deck's or the open boat's edge
    hollow: float                            # [m^2] of it are open and count as dry
    second: tuple[float, float]              # [m^4] second moments of the water plane, across and along: what rights the boat
    lost: tuple[float, float]                # the share of them that the columns do not have
    fullness: float                          # volume / (water plane x draft): 1 a box, 0.67 our ASV, 0.5 a V


def float_hull(model: Model, mass: float, com=None, turning=None, drawn: Model | None = None, columns=None,
               density: float = 1025.0) -> Floating:
    """The boat of this mass [kg] afloat. com: centre of mass in the frame of the Model; None: the middle of its volume. turning: radii of
    gyration about x, y, z [m]; None: hull.py's rule. drawn: the model that the wind sees, if another (from files with the same zero)."""
    size, step, dA, need = model.size, model.step, float(model.step.prod()), mass / density
    x, y = ((np.arange(n) + 0.5) * d - s / 2 for n, d, s in zip(FINE, step, size))
    level = size[2] / 2
    for _ in range(12):                                                                       # what counts as deck depends on the level
        bottom, top, raw = model.solid(level)
        holds = lambda h: float(np.nansum(np.clip(np.minimum(top, h) - bottom, 0, None))) * dA
        if holds(size[2]) < need:
            raise ModelError(f"it sinks: the hull keeps out {holds(size[2]):.3g} m^3 of water at most, enough for "
                             f"{density * holds(size[2]):.0f} kg, not {mass:g} kg. Look at the mass, the unit, and whether deck and sides are there.")
        last, low, level = level, 0.0, size[2]
        for _ in range(60):
            middle = (low + level) / 2
            low, level = (middle, level) if holds(middle) < need else (low, middle)
        if abs(last - level) < 1e-6 * size[2]:
            break
    if need < 0.003 * holds(size[2]):
        raise ModelError(f"it hardly touches the water: {mass:g} kg is very little for a boat {size[0]:.3g} m long and {size[1]:.3g} m wide. "
                         "Look at the mass and the unit.")
    plan = np.isfinite(bottom)
    wet = plan & (bottom < level) & (top > level)
    if not wet.any():
        raise ModelError("the whole boat is under water. Look at the mass and the unit.")
    ahead = np.flatnonzero(wet.any(1))
    ahead = max(np.split(ahead, np.flatnonzero(np.diff(ahead) > 1) + 1), key=len)             # the hull, not a motor's leg behind it
    left = np.flatnonzero(wet[ahead].any(0))
    L, B = float((np.ptp(ahead) + 1) * step[0]), float((np.ptp(left) + 1) * step[1])
    origin = np.array([(x[ahead[0]] + x[ahead[-1]]) / 2, (y[left[0]] + y[left[-1]]) / 2, level])
    X, Y = np.meshgrid(x - origin[0], y - origin[1], indexing="ij")

    lines = wet[ahead]                                                   # going across, how often does the water plane begin?
    hulls = int(np.bincount((lines[:, 1:] & ~lines[:, :-1]).sum(1) + lines[:, 0], lines.sum(1)).argmax())
    nx, ny = columns or (max(8, min(24, math.ceil(L / 4))), 4 if hulls == 1 else 8)
    cell = (np.arange(FINE[0]) * nx // FINE[0])[:, None] * ny + np.arange(FINE[1]) * ny // FINE[1]
    table = []
    for kind in (wet, plan & (bottom >= level), plan & (top <= level)):
        n = np.bincount(cell[kind], minlength=nx * ny)
        x_, y_, low, high = (np.bincount(cell[kind], v[kind], nx * ny) / np.maximum(n, 1) for v in (X, Y, bottom - level, top - level))
        some = n * dA * (high - low) > (0 if kind is wet else 1e-4) * need                    # crumbs left out
        table += [tuple(map(float, r)) for r in np.stack([x_, y_, n * dA, low, high], 1)[some]]

    body = np.where(plan, top - bottom, 0)
    if com is None:
        com = [float((body * v).sum() / body.sum()) for v in (X + origin[0], Y + origin[1], np.where(plan, (top + bottom) / 2, 0))]
    deck = np.where(wet, top - level, 0).sum(1) / np.maximum(wet.sum(1), 1)
    pick = np.linspace(ahead[0], ahead[-1], 41).round().astype(int)
    stations = [(float(at), float(wet[i].sum() * step[1]), float(deck[i])) for at, i in zip(np.linspace(-L / 2, L / 2, 41), pick)]
    middle = (abs(X) < 0.15 * L) & wet
    seen = lines.any(0)
    widths = float(seen.sum() * step[1]), float((32 * (abs(y - origin[1])[seen] ** 3).sum() * step[1]) ** 0.25)
    off = np.zeros(3) if drawn is None else model.shift - drawn.shift
    side, front = ((drawn or model).shadow(k, level - off[2]) for k in (0, 1))
    wind = WindageCfg(side_area=side[0], front_area=front[0], side_height=side[2], front_height=front[2],
                      side_ahead=side[1] + float(off[0] - origin[0]), length=side[3])
    hull = MeshHull(length=L, beam=B, draft=float(level), freeboard=float(np.median(top[middle if middle.any() else wet]) - level),
                    columns=(nx, ny), com=tuple(float(c - o) for c, o in zip(com, origin)), density=density, table=tuple(table),
                    stations=tuple(stations), hulls=hulls, drag_widths=widths, windage=wind, origin=tuple(map(float, origin)),
                    **({} if turning is None else {"gyration": (turning[0] / B, turning[1] / L, turning[2] / L)}))

    dry = np.pad(~(plan & (top > level)), 1, constant_values=True)                            # the edge: next to open water
    edge = ~dry[1:-1, 1:-1] & (dry[:-2, 1:-1] | dry[2:, 1:-1] | dry[1:-1, :-2] | dry[1:-1, 2:])
    lowest = float(np.quantile(top[edge], 0.02))
    second = lambda v, a: float((a * v * v).sum() - (a * v).sum() ** 2 / a.sum())
    c = np.array([r for r in table if r[3] < 0 < r[4]])
    exact = [second(v[wet], np.full(wet.sum(), dA)) for v in (Y, X)]
    return Floating(hull, float(wet.sum()) * dA, density * holds(lowest), lowest - float(level),
                    float((wet & (top - raw > 0.01 * size[2])).sum()) * dA, tuple(exact),
                    tuple(1 - second(c[:, k], c[:, 2]) / e for k, e in zip((1, 0), exact)), need / (float(wet.sum()) * dA * float(level)))
