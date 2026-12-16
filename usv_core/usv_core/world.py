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

    def set_slot(self, slot: int, kind: str, a: torch.Tensor, b: torch.Tensor | None = None, radius=0.0, yaw=0.0,
                 top=2.0, active: torch.Tensor | None = None) -> None:
        """Every world's slot `slot` becomes a `kind` shape ("circle" / "capsule" / "box") in one batched write:
        a [W, 2] (centre, or one capsule end), b [W, 2] (box half-sizes or the other capsule end), radius, yaw, top as
        numbers or [W]; `active` [W] bool (default all). For per-episode placement of many worlds at once."""
        def col(v):
            return torch.as_tensor(v, dtype=self.top.dtype, device=self.top.device).expand(self.num_worlds).clone()
        self.kind[:, slot] = _KINDS[kind]
        self.a[:, slot] = a.to(self.a)
        self.b[:, slot] = torch.zeros_like(self.a[:, slot]) if b is None else b.to(self.b)
        self.radius[:, slot] = col(radius)
        self.yaw[:, slot] = col(yaw)
        self.top[:, slot] = col(top)
        self.active[:, slot] = True if active is None else active.to(self.active.device)

    def set_rows(self, world_ids, slot: int, kind, a: torch.Tensor, b: torch.Tensor | None = None, radius=0.0,
                 yaw=0.0, top=2.0, active=True) -> None:
        """Slot `slot` of the worlds `world_ids` [n] in one batched write (resets of a subset of worlds): kind is a
        name ("circle" / "capsule" / "box") or [n] kind codes; a, b [n, 2]; radius, yaw, top, active numbers or [n]."""
        w = torch.as_tensor(world_ids, dtype=torch.long, device=self.active.device)
        n = w.numel()
        kw = {"dtype": self.top.dtype, "device": self.top.device}
        col = lambda v: torch.as_tensor(v, **kw).expand(n)
        k = (torch.full((n,), _KINDS[kind], dtype=torch.long, device=w.device) if isinstance(kind, str)
             else torch.as_tensor(kind, dtype=torch.long, device=w.device).expand(n))
        self.kind[w, slot] = k
        self.a[w, slot] = a.to(self.a)
        self.b[w, slot] = torch.zeros(n, 2, **kw) if b is None else b.to(self.b)
        self.radius[w, slot], self.yaw[w, slot], self.top[w, slot] = col(radius), col(yaw), col(top)
        self.active[w, slot] = torch.as_tensor(active, dtype=torch.bool, device=w.device).expand(n)
        self.asset_id[w, slot] = -1

    def set_boxes(self, slot: int, centre: torch.Tensor, half: torch.Tensor, yaw: torch.Tensor, top) -> None:
        """Every world's slot `slot` becomes a box, in one batched write: centre [W, 2], half-sizes [W, 2]
        (along its x, its y), yaw [W], top [W] or a number. For moving things updated each step (a hull as an
        obstacle), where set() would loop in Python."""
        self.kind[:, slot] = BOX
        self.a[:, slot] = centre.to(self.a)
        self.b[:, slot] = half.to(self.b)
        self.radius[:, slot] = 0.0
        self.yaw[:, slot] = yaw.to(self.yaw)
        self.top[:, slot] = torch.as_tensor(top, dtype=self.top.dtype, device=self.top.device)
        self.active[:, slot] = True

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


# ---------------------------------------------------------------------------------------- rays (for the lidar)

def _interval_circle(ox, oy, dx, dy, cx, cy, r):
    """Ray parameter interval (s_in, s_out) where the horizontal track is inside a circle; (inf, -inf) if never."""
    A = dx * dx + dy * dy
    px, py = ox - cx, oy - cy
    B = 2.0 * (dx * px + dy * py)
    C = px * px + py * py - r * r
    disc = B * B - 4.0 * A * C
    flat = A < 1e-12                                     # vertical ray: inside for all s, or never
    sq = torch.sqrt(disc.clamp_min(0.0))
    A_ = torch.where(flat, torch.ones_like(A), A)
    s_in, s_out = (-B - sq) / (2.0 * A_), (-B + sq) / (2.0 * A_)
    inf = torch.full_like(s_in, math.inf)
    miss = (disc < 0.0) & ~flat
    s_in = torch.where(miss, inf, s_in)
    s_out = torch.where(miss, -inf, s_out)
    s_in = torch.where(flat, torch.where(C <= 0.0, -inf, inf), s_in)
    s_out = torch.where(flat, torch.where(C <= 0.0, inf, -inf), s_out)
    return s_in, s_out


def _interval_box(ox, oy, dx, dy, cx, cy, hx, hy, yaw):
    """Same for a rotated rectangle (slab method in the box's own frame)."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    rx, ry = ox - cx, oy - cy
    lo = [c * rx + s * ry, -s * rx + c * ry]
    ld = [c * dx + s * dy, -s * dx + c * dy]
    s_in = torch.full_like(ox, -math.inf)
    s_out = torch.full_like(ox, math.inf)
    for o_, d_, h_ in ((lo[0], ld[0], hx), (lo[1], ld[1], hy)):
        level = d_.abs() < 1e-12
        safe = torch.where(level, torch.ones_like(d_), d_)
        t1, t2 = (-h_ - o_) / safe, (h_ - o_) / safe
        near, far = torch.minimum(t1, t2), torch.maximum(t1, t2)
        inside_slab = o_.abs() <= h_
        near = torch.where(level, torch.where(inside_slab, torch.full_like(near, -math.inf), torch.full_like(near, math.inf)), near)
        far = torch.where(level, torch.where(inside_slab, torch.full_like(far, math.inf), torch.full_like(far, -math.inf)), far)
        s_in, s_out = torch.maximum(s_in, near), torch.minimum(s_out, far)
    return s_in, s_out


def _first_hit(s_in, s_out, oz, dz, top, max_range):
    """First hit on a solid that is the outline extruded from below the water up to `top`: the side where the
    ray enters the outline below the top, or the top face for a ray that comes down onto it. inf if none."""
    valid = (s_in <= s_out) & (s_out >= 0.0)
    s_enter = s_in.clamp_min(0.0)
    z_enter = oz + dz * s_enter
    side = valid & (z_enter <= top)
    safe_dz = torch.where(dz.abs() < 1e-9, torch.full_like(dz, -1e-9), dz)
    s_top = (top - oz) / safe_dz
    on_top = valid & ~side & (dz < 0.0) & (s_top >= s_enter) & (s_top <= s_out)
    hit = torch.where(side, s_enter, torch.where(on_top, s_top, torch.full_like(s_in, math.inf)))
    return torch.where(hit <= max_range, hit, torch.full_like(hit, math.inf))


def ray_ranges(o, d, kind, a, b, radius, yaw, top, active, max_range: float) -> torch.Tensor:
    """[B, R] distance along each ray to the first shape it hits (inf if none).

    o, d: [B, R, 3] ray origins and unit directions (voyage frame). Shape tensors are [B, S] / [B, S, 2], one row
    of slots per ray row. Shapes are looped over one slot at a time so memory stays at one [B, R] per term.
    A box's corner rounding is ignored here (sharp corners); capsules are a box plus two end circles."""
    ox, oy, oz = o[..., 0], o[..., 1], o[..., 2]
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
    best = torch.full_like(ox, math.inf)
    for k in range(kind.shape[1]):
        if not bool(active[:, k].any()):
            continue
        col = lambda t: t[:, k, None]                            # [B, 1] -> broadcasts over rays
        kk, on, h = kind[:, k, None], active[:, k, None], col(top)
        ax, ay, bx, by, r = a[:, k, 0, None], a[:, k, 1, None], b[:, k, 0, None], b[:, k, 1, None], col(radius)
        # only the tests for the kinds this slot holds (slots usually hold one kind in every world: a 1-4x saving)
        k_on = kind[:, k][active[:, k]]
        has_circle, has_capsule, has_box = (bool((k_on == x).any()) for x in (CIRCLE, CAPSULE, BOX))
        inf = torch.full_like(ox, math.inf)
        hit_c = hit_e = hit_m = hit_b = inf
        if has_circle or has_capsule:                    # circle (also each end of a capsule)
            hit_c = _first_hit(*_interval_circle(ox, oy, dx, dy, ax, ay, r), oz, dz, h, max_range)
        if has_capsule:                                  # the other end, and the middle as a box along the segment
            hit_e = _first_hit(*_interval_circle(ox, oy, dx, dy, bx, by, r), oz, dz, h, max_range)
            seg_len = torch.sqrt((bx - ax) ** 2 + (by - ay) ** 2)
            seg_yaw = torch.atan2(by - ay, bx - ax)
            hit_m = _first_hit(*_interval_box(ox, oy, dx, dy, 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * seg_len, r,
                                              seg_yaw), oz, dz, h, max_range)
        if has_box:
            hit_b = _first_hit(*_interval_box(ox, oy, dx, dy, ax, ay, bx, by, col(yaw)), oz, dz, h, max_range)
        hit = torch.where(kk == CIRCLE, hit_c, torch.where(kk == BOX, hit_b, torch.minimum(hit_m, torch.minimum(hit_c, hit_e))))
        best = torch.minimum(best, torch.where(on, hit, torch.full_like(hit, math.inf)))
    return best


@dataclass
class VesselBoxes:
    """Hulls of the vessels in each world as boxes, for other vessels' lidars: [W, V] slots.

    Built every scan from the vessels' current voyage poses (VesselBoxes.build); `slot` says which slot each
    vessel landed in, so a lidar can leave out its own hull."""

    centre: torch.Tensor     # [W, V, 2]
    half: torch.Tensor       # [W, V, 2] half length, half beam
    yaw: torch.Tensor        # [W, V]
    top: torch.Tensor        # [W, V] deck height (absolute z)
    active: torch.Tensor     # [W, V] bool

    @classmethod
    def build(cls, num_worlds: int, world: torch.Tensor, pos: torch.Tensor, quat: torch.Tensor,
              half_length, half_beam, deck_above_com, max_per_world: int | None = None):
        """(boxes, slot [V]). world [V], pos [V, 3], quat [V, 4]; sizes are numbers or [V] tensors."""
        world = torch.as_tensor(world, dtype=torch.long, device=pos.device)
        v = world.numel()
        order = torch.argsort(world, stable=True)
        sorted_world = world[order]
        first = torch.searchsorted(sorted_world, sorted_world, right=False)
        slot = torch.empty_like(world)
        slot[order] = torch.arange(v, device=pos.device) - first
        n_slots = int(slot.max()) + 1 if v else 0
        if max_per_world is not None:
            if n_slots > max_per_world:
                raise ValueError(f"{n_slots} vessels in one world, more than max_per_world={max_per_world}")
            n_slots = max_per_world
        kw = {"device": pos.device, "dtype": pos.dtype}
        full = lambda x: torch.as_tensor(x, **kw).expand(v) if torch.as_tensor(x).dim() == 0 else torch.as_tensor(x, **kw)
        x, y, z, w = quat.unbind(-1)
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        boxes = cls(torch.zeros(num_worlds, n_slots, 2, **kw), torch.zeros(num_worlds, n_slots, 2, **kw),
                    torch.zeros(num_worlds, n_slots, **kw), torch.zeros(num_worlds, n_slots, **kw),
                    torch.zeros(num_worlds, n_slots, dtype=torch.bool, device=pos.device))
        boxes.centre[world, slot] = pos[:, :2]
        boxes.half[world, slot] = torch.stack([full(half_length), full(half_beam)], -1)
        boxes.yaw[world, slot] = yaw
        boxes.top[world, slot] = pos[:, 2] + full(deck_above_com)
        boxes.active[world, slot] = True
        return boxes, slot

    @classmethod
    def cat(cls, *parts: "VesselBoxes") -> "VesselBoxes":
        """Join the slots of several tables of the same worlds: [W, V1] + [W, V2] -> [W, V1 + V2]. Slots keep their
        order, so a `slot` from the first table's build() still points at the same vessel."""
        return cls(*(torch.cat([getattr(p, f) for p in parts], 1) for f in ("centre", "half", "yaw", "top", "active")))
