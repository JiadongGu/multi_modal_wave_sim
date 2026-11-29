"""Solid things in each world: obstacles, docks, walls. Distances, collisions and berths, for all worlds at once.

Shapes are horizontal outlines extruded straight down into the water and up to a height `top` above it:

    circle    buoy, pillar, mooring post             centre a, radius r
    capsule   pier, breakwater, wall, moored hull    segment a -> b, half-thickness r
    box       pontoon, barge                         centre a, half-sizes b, rotated by yaw
    polyline  harbour walls, simple coastline         a chain of capsules (see polyline())

Every shape answers one question, its signed distance: how far a point is from its outline, negative inside.
A vessel is not a point: its footprint is a ring of outline points (footprint_outline), turned with the
vessel, and its clearance is the smallest signed distance over those points and every shape in its world.
Clearance below zero is a collision.

Physics uses these exact shapes; what a camera sees is separate. Each shape carries an asset name
("buoy_red", "pier_concrete", ...) that the simulator maps to a detailed 3D model, so a model can be swapped,
or randomised between look-alikes for training, without touching any distance or collision.

Coordinates: voyage frame (plot position + the world's treadmill offset, see fleet.py), metres, x/y horizontal.
Objects are fixed in the sea, so a treadmill move changes no distance. Every world has its own set, stored as
[num_worlds, max_shapes] slots; unused slots are inactive and ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .conventions import body_to_world

CIRCLE, CAPSULE, BOX = 0, 1, 2
_KINDS = {"circle": CIRCLE, "capsule": CAPSULE, "box": BOX}


@dataclass
class Shape:
    kind: str                                   # "circle" | "capsule" | "box"
    a: tuple[float, float]                      # circle/box: centre; capsule: one end
    b: tuple[float, float] = (0.0, 0.0)         # capsule: other end; box: half-sizes (along its x, its y)
    radius: float = 0.0                         # circle radius, capsule half-thickness, box corner rounding (0 = sharp)
    yaw: float = 0.0                            # box rotation [rad]
    top: float = 2.0                            # height of the top above the mean water level [m]
    asset: str = ""                             # visual model name, resolved by the simulator

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"shape kind must be one of {sorted(_KINDS)}, not {self.kind!r}")


def circle(x, y, r, top=2.0, asset="") -> Shape:
    return Shape("circle", (x, y), radius=r, top=top, asset=asset)


def capsule(x0, y0, x1, y1, half_thickness, top=2.0, asset="") -> Shape:
    return Shape("capsule", (x0, y0), (x1, y1), radius=half_thickness, top=top, asset=asset)


def box(x, y, half_length, half_width, yaw=0.0, top=2.0, asset="") -> Shape:
    return Shape("box", (x, y), (half_length, half_width), yaw=yaw, top=top, asset=asset)


def polyline(points, half_thickness=0.25, top=2.0, asset="") -> list[Shape]:
    """A wall along consecutive points, as joined capsules."""
    pts = list(points)
    return [capsule(*pts[i], *pts[i + 1], half_thickness, top, asset) for i in range(len(pts) - 1)]


def footprint_outline(length: float, beam: float, n: int = 12, style: str = "ellipse") -> torch.Tensor:
    """[n, 2] body-frame points around a hull's waterline outline (x forward, y port).

    "ellipse" suits a slender monohull (Wigley); "rect" a boxy or twin hull (catamaran, BlueBoat)."""
    t = torch.linspace(0.0, 2.0 * math.pi, n + 1, dtype=torch.float64)[:-1]
    x, y = torch.cos(t), torch.sin(t)
    if style == "rect":                                     # squash the circle onto the rectangle's edges
        m = torch.maximum(x.abs(), y.abs())
        x, y = x / m, y / m
    elif style != "ellipse":
        raise ValueError("style must be 'ellipse' or 'rect'")
    return torch.stack([0.5 * length * x, 0.5 * beam * y], -1).float()


def place_outline(outline: torch.Tensor, pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """Footprint points in the voyage frame: [n, 2] body outline, [R, 3] position, [R, 4] (x, y, z, w) -> [R, n, 2].
    The outline is turned by the full attitude and projected down, so a heeling hull narrows a little."""
    r, n = pos.shape[0], outline.shape[0]
    body = torch.cat([outline.to(pos), torch.zeros(n, 1, dtype=pos.dtype, device=pos.device)], -1)
    world = body_to_world(quat, body.expand(r, n, 3))
    return pos[:, None, :2] + world[..., :2]


class WorldObjects:
    """Up to `max_shapes` shapes per world, for `num_worlds` worlds, as batched tensors."""

    def __init__(self, num_worlds: int, max_shapes: int, device="cpu", dtype=torch.float32) -> None:
        self.num_worlds, self.max_shapes = num_worlds, max_shapes
        kw = {"device": device, "dtype": dtype}
        self.kind = torch.zeros(num_worlds, max_shapes, dtype=torch.long, device=device)
        self.a = torch.zeros(num_worlds, max_shapes, 2, **kw)
        self.b = torch.zeros(num_worlds, max_shapes, 2, **kw)
        self.radius = torch.zeros(num_worlds, max_shapes, **kw)
        self.yaw = torch.zeros(num_worlds, max_shapes, **kw)
        self.top = torch.zeros(num_worlds, max_shapes, **kw)
        self.active = torch.zeros(num_worlds, max_shapes, dtype=torch.bool, device=device)
        self.asset_id = torch.full((num_worlds, max_shapes), -1, dtype=torch.long, device=device)
        self.assets: list[str] = []                # asset_id -> name, for the simulator's model registry

    # ------------------------------------------------------------------ filling

    def _asset(self, name: str) -> int:
        if not name:
            return -1
        if name not in self.assets:
            self.assets.append(name)
        return self.assets.index(name)

    def set(self, world: int, shapes: list[Shape]) -> None:
        """Replace world `world`'s objects (called at reset, so a Python loop over a few shapes is fine)."""
        if len(shapes) > self.max_shapes:
            raise ValueError(f"{len(shapes)} shapes, but this scene has room for {self.max_shapes} per world")
        self.clear([world])
        for i, s in enumerate(shapes):
            self.kind[world, i] = _KINDS[s.kind]
            self.a[world, i] = torch.tensor(s.a, dtype=self.a.dtype)
            self.b[world, i] = torch.tensor(s.b, dtype=self.b.dtype)
            self.radius[world, i] = s.radius
            self.yaw[world, i] = s.yaw
            self.top[world, i] = s.top
            self.asset_id[world, i] = self._asset(s.asset)
            self.active[world, i] = True

    def clear(self, world_ids) -> None:
        world_ids = torch.as_tensor(world_ids, dtype=torch.long, device=self.active.device)
        self.active[world_ids] = False
        self.asset_id[world_ids] = -1

    def count(self) -> torch.Tensor:
        """[W] number of objects in each world."""
        return self.active.sum(-1)

    # ------------------------------------------------------------------ queries

    def _gathered(self, rows):
        names = ("kind", "a", "b", "radius", "yaw", "active")
        if rows is None:
            return [getattr(self, n) for n in names]
        rows = torch.as_tensor(rows, dtype=torch.long, device=self.active.device)
        return [getattr(self, n)[rows] for n in names]

    def _sdf_all(self, xy: torch.Tensor, rows=None) -> torch.Tensor:
        """[B, P, S] signed distance of every point to every slot (inactive slots: +inf)."""
        kind, a, b, radius, yaw, active = self._gathered(rows)
        p = xy[:, :, None, :]                                                # [B, P, 1, 2]
        a_, b_ = a[:, None], b[:, None]                                      # [B, 1, S, 2]
        r_ = radius[:, None]                                                 # [B, 1, S]
        # circle and capsule: distance to the segment a -> b (a circle is a zero-length segment)
        seg = torch.where((kind == CIRCLE)[:, None, :, None], torch.zeros_like(b_ - a_), b_ - a_)
        h = ((p - a_) * seg).sum(-1) / (seg * seg).sum(-1).clamp_min(1e-12)
        h = h.clamp(0.0, 1.0)
        d_seg = (p - a_ - h[..., None] * seg).norm(dim=-1) - r_
        # box: rotate the point into the box frame, then the usual rectangle distance
        c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        rel = p - a_
        lx = c * rel[..., 0] + s * rel[..., 1]
        ly = -s * rel[..., 0] + c * rel[..., 1]
        qx, qy = lx.abs() - (b_[..., 0] - r_), ly.abs() - (b_[..., 1] - r_)
        outside = torch.stack([qx.clamp_min(0.0), qy.clamp_min(0.0)], -1).norm(dim=-1)
        d_box = outside + torch.minimum(torch.maximum(qx, qy), torch.zeros_like(qx)) - r_
        d = torch.where((kind == BOX)[:, None], d_box, d_seg)
        return torch.where(active[:, None], d, torch.full_like(d, float("inf")))

    def signed_distance(self, xy: torch.Tensor, rows=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Nearest object to each point: (signed distance [B, P], slot index [B, P]).
        xy is [W, P, 2] (one row per world), or [R, P, 2] with `rows` [R] giving each row's world."""
        d = self._sdf_all(xy, rows)
        dist, idx = d.min(-1)
        return dist, idx

    def direction(self, xy: torch.Tensor, rows=None, eps: float = 1e-3) -> torch.Tensor:
        """[B, P, 2] unit vector pointing away from the nearest object (towards free water); zero where there is none."""
        dx = torch.tensor([eps, 0.0], dtype=xy.dtype, device=xy.device)
        dy = torch.tensor([0.0, eps], dtype=xy.dtype, device=xy.device)
        f = lambda q: self.signed_distance(q, rows)[0]
        g = torch.stack([(f(xy + dx) - f(xy - dx)), (f(xy + dy) - f(xy - dy))], -1) / (2 * eps)
        g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
        return g / g.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def clearance(self, pos: torch.Tensor, quat: torch.Tensor, outline: torch.Tensor, rows=None):
        """Each vessel's clearance: (smallest signed distance of its footprint [R], nearest slot [R],
        footprint point closest to it [R, 2]). Below zero means it is touching or inside an object."""
        pts = place_outline(outline, pos, quat)                              # [R, n, 2]
        dist, idx = self.signed_distance(pts, rows)                          # [R, n]
        best, k = dist.min(-1)
        r = torch.arange(pts.shape[0], device=pts.device)
        return best, idx[r, k], pts[r, k]

    def collided(self, pos, quat, outline, rows=None, margin: float = 0.0) -> torch.Tensor:
        """[R] True where a vessel's footprint is within `margin` of (or inside) an object."""
        return self.clearance(pos, quat, outline, rows)[0] < margin


@dataclass
class Berths:
    """A target spot and heading per world (where a docking task wants the vessel to end up)."""

    pos: torch.Tensor        # [W, 2]
    heading: torch.Tensor    # [W] rad

    @classmethod
    def empty(cls, num_worlds: int, device="cpu", dtype=torch.float32) -> "Berths":
        return cls(torch.zeros(num_worlds, 2, device=device, dtype=dtype), torch.zeros(num_worlds, device=device, dtype=dtype))

    def error(self, pos: torch.Tensor, yaw: torch.Tensor, rows=None) -> tuple[torch.Tensor, torch.Tensor]:
        """(distance from the berth [R], heading error wrapped to [-pi, pi] [R])."""
        p, h = (self.pos, self.heading) if rows is None else (self.pos[rows], self.heading[rows])
        dist = (pos[:, :2] - p).norm(dim=-1)
        err = torch.atan2(torch.sin(yaw - h), torch.cos(yaw - h))
        return dist, err
