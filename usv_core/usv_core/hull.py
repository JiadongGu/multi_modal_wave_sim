"""Hull geometry as vertical columns, and buoyancy from them.

The column method
-----------------
Seen from above, the hull's waterplane is cut into a grid of cells. Each cell
becomes a vertical column (a prism) with

    xy      its centre, hull frame (x forward from midship, y to port)
    area    the waterplane area inside the cell at the design draft
    bottom  z of its floor, chosen so the column's volume at the design draft
            equals the hull's true volume over that cell
    top     z of the deck (design waterline + freeboard, plus the cell's mean
            sheer if the bow is raised)

Hull frame: x forward, y port, z up, origin at midship on the design
waterline. The column floors are averages, so the hull's displaced volume,
waterplane area (heave stiffness) and their distribution along and across the
hull are right; the exact underwater shape inside each cell is not.

Each step, per column per boat: rotate the column into the world with the
boat's pose, ask the sea for the water height there, and take the submerged
depth d = clamp(eta - z_floor, 0, z_deck - z_floor). Then

    vertical force    rho g A d                       (Archimedes, per column)
    horizontal force  -rho g A d (d eta/dx, d eta/dy)  (the wave slope pushes the
                      submerged volume downslope: the hydrostatic pressure under
                      a tilted surface has a horizontal gradient)

applied at the column's horizontal position; torque about the centre of mass
is the sum of r x F. Roll and pitch righting moments are not programmed in:
they come out of the low side's columns sinking deeper than the high side's.

Simplifications
---------------
Columns stay vertical in the world as the hull tilts (their floor and deck
points move with the hull, but the prism is not slanted), which is accurate
for moderate angles. Pressure is hydrostatic under the local surface (no
diffraction, no radiation, no dynamic pressure), the same assumption as the
extension's triangle-cutting BuoyancyPressure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

from .constants import GRAVITY, WATER_DENSITY_SALT
from .conventions import BodyState, Wrench, body_to_world
from .model import HullModel, ModelContext


@dataclass
class HullCfg:
    """A hull. Lengths in metres; defaults are the Journee (1992) Wigley model the extension uses.

    shape      "wigley": y = (B/2)(1 - (2x/L)^2)(1 + a2 (2x/L)^2)(1 - (z/T)^2) below the waterline,
               wall-sided above it; "box": rectangular; "wedge": a V bottom all along (drop tests);
               (a hull from a 3D model is a hull_mesh.MeshHull, shape "mesh": made by float_hull, not by hand);
               "planing": a V bottom of constant deadrise with vertical sides, a cut-off stern and a rounded bow: the
               models of Fridsma (1969, Davidson Laboratory report 1275, fig. 1)
    a2         fuller ends for a Wigley hull: 0.2 for the models Journee tested (his report's eq. in section 2)
    draft      depth of the keel below the design waterline (T)
    freeboard  deck height above the design waterline
    bow_freeboard  deck height at the stem, for a raised bow: the deck rises from `freeboard` at midship as
               (2x/L)^2, the shape of the Load Lines Convention's standard sheer (Reg. 38: 0, 1/9, 4/9, 1 of the
               bow rise at midship, 1/3 L, 1/6 L and 0 from the stem); flat aft of midship. None: flat deck all along.
               Adds reserve buoyancy only; mass, inertia and CoM stay as set by the other fields.
               For the 6.1 m ego use 0.97: a 22'-0" workboat with 3'-6" at the bow (glen-l.com/eagle), scaled by length.
    deadrise   "planing" only: how much the bottom rises to the sides [deg]
    bow_length  "planing" only: the bow, seen from above and from the side, is a quarter ellipse this long, the keel rising
               to the deck at the stem; None: one beam. Such a hull floats level only with com[0] at its
               HullGeometry.center_of_buoyancy[0] (aft of midship); give it 16 x 6 columns or more, and at more than 3 m/s
               AddedMassCfg(planing=PlaningCfg()): without it, boats that surfed turned over (up to 6 % in a minute at SS2-4)
    columns    (along, across) grid of buoyancy columns
    com        centre of mass in the hull frame (z measured from the design waterline)
    gyration   radii of gyration about x, y, z as fractions of (beam, length, length);
               rule-of-thumb ship values, used only for the inertia handed to the physics engine
    """

    shape: Literal["wigley", "box", "wedge", "planing"] = "wigley"
    length: float = 6.10
    beam: float = 2.72
    draft: float = 0.60
    freeboard: float = 0.40
    columns: tuple[int, int] = (8, 4)
    com: tuple[float, float, float] = (0.0, 0.0, 0.0)
    density: float = WATER_DENSITY_SALT
    gravity: float = GRAVITY
    gyration: tuple[float, float, float] = (0.35, 0.25, 0.25)
    integration_samples: int = 64  # per cell side, for the exact per-cell volume at construction
    bow_freeboard: float | None = None
    a2: float = 0.0
    deadrise: float = 20.0
    bow_length: float | None = None

    def __post_init__(self) -> None:
        if self.bow_freeboard is not None and self.bow_freeboard < self.freeboard:
            raise ValueError("bow_freeboard must be at least freeboard: the deck rises toward the bow")
        if self.shape == "planing":
            if not 0.0 <= self.deadrise <= 45.0:
                raise ValueError("deadrise must lie between 0 and 45 degrees")
            if self.beam / 2 * math.tan(math.radians(self.deadrise)) >= self.draft + self.freeboard:
                raise ValueError("the V bottom of this beam and deadrise reaches above the deck")
            if not 0.0 < (self.beam if self.bow_length is None else self.bow_length) < self.length:
                raise ValueError("the bow must be shorter than the hull")

    def _bow(self, x):
        """1 along the hull, falling to 0 at the stem as a quarter ellipse ("planing")."""
        bow = self.beam if self.bow_length is None else self.bow_length
        s = (x > self.length / 2 - bow) * (x - self.length / 2 + bow) / bow
        return abs(1 - s * s) ** 0.5

    def keel_rise(self, x):
        """Height of a "planing" hull's keel at x above its lowest point (a float, an array or a tensor)."""
        return (self.draft + self.freeboard) * (1 - self._bow(x))

    def chine(self, x):
        """Breadth between the chines of a "planing" hull at x: where its V bottom meets the sides."""
        return self.beam * self._bow(x)

    def bow_rise(self, x):
        """Deck height above `freeboard` at x (hull frame; a float or a tensor)."""
        rise = 0.0 if self.bow_freeboard is None else self.bow_freeboard - self.freeboard
        return rise * ((x > 0) * 2 * x / self.length) ** 2

    def breadth(self, x):
        """Breadth at the design waterline at x (hull frame; a float, an array or a tensor)."""
        if self.shape == "planing":
            wide, wet = self.chine(x), self.draft - self.keel_rise(x)
            wet = (wet + abs(wet)) / max(math.tan(math.radians(self.deadrise)), 1e-9)            # 2 x half breadth
            return (wide + wet - abs(wide - wet)) / 2                                            # the smaller of the two
        u = (2 * x / self.length) ** 2
        return 2 * (self.beam / 2) * (1 - u) * (1 + self.a2 * u) if self.shape == "wigley" else self.beam


class HullGeometry:
    """Columns for one hull, shared by every boat. Tensors are [C] or [C, 2] (C = number of columns)."""

    def __init__(self, cfg: HullCfg, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float64):
        self.cfg = cfg
        if cfg.shape == "mesh":
            self._from_table(device, dtype)
            return
        nx, ny = cfg.columns
        L, B, T, s = cfg.length, cfg.beam, cfg.draft, cfg.integration_samples

        # Fine sample grid over each cell (float64 on the CPU; done once).
        cx = (torch.arange(nx, dtype=torch.float64) + 0.5) / nx * L - L / 2
        cy = (torch.arange(ny, dtype=torch.float64) + 0.5) / ny * B - B / 2
        fx = (torch.arange(s, dtype=torch.float64) + 0.5) / s - 0.5          # offsets within a cell, in cells
        x = cx[:, None, None, None] + fx[None, None, :, None] * (L / nx)     # [nx, 1, s, 1]
        y = cy[None, :, None, None] + fx[None, None, None, :] * (B / ny)     # [1, ny, 1, s]
        dA = (L / nx) * (B / ny) / (s * s)

        if cfg.shape == "box":
            inside = torch.ones(nx, ny, s, s, dtype=torch.bool)
            depth = torch.full((nx, ny, s, s), T, dtype=torch.float64)
        elif cfg.shape in ("wigley", "wedge"):
            half = torch.as_tensor(cfg.breadth(x) / 2, dtype=torch.float64)   # waterline half-breadth b(x)
            ratio = (y.abs() / half.clamp_min(1e-12)).expand(nx, ny, s, s)
            inside = (ratio < 1.0) & (half > 0).expand(nx, ny, s, s)
            depth = (1 - ratio).clamp_min(0.0)                               # hull depth below the waterline at (x, y)
            depth = T * (torch.sqrt(depth) if cfg.shape == "wigley" else depth)
        elif cfg.shape == "planing":                                         # below zero: above the waterline, in the bow
            inside = (y.abs() < cfg.chine(x) / 2).expand(nx, ny, s, s)
            depth = (T - cfg.keel_rise(x) - y.abs() * math.tan(math.radians(cfg.deadrise))).expand(nx, ny, s, s)
        else:
            raise ValueError(f"unknown hull shape {cfg.shape!r}")

        area = inside.sum((-1, -2)).to(torch.float64) * dA                   # [nx, ny] waterplane area per cell
        volume = (depth * inside).sum((-1, -2)) * dA                         # [nx, ny] design volume per cell
        waterplane = area
        keep = area > 1e-9 * L * B
        xs = (x * inside).sum((-1, -2)) * dA / area.clamp_min(1e-30)         # area centroid of each cell
        ys = (y * inside).sum((-1, -2)) * dA / area.clamp_min(1e-30)

        self.area = area[keep].to(device, dtype)
        self.xy = torch.stack([xs[keep], ys[keep]], -1).to(device, dtype)
        self.bottom = (-volume[keep] / area[keep]).to(device, dtype)          # floor z: volume / area below z = 0
        # each cell's mean deck rise, so the volume between waterline and deck is right too (zero for a flat deck)
        self._rise = (cfg.bow_rise(x) * inside).sum((-1, -2))[keep] * dA / area[keep]
        self.top = torch.full_like(self.bottom, cfg.freeboard) + self._rise.to(self.bottom)

        if cfg.shape == "planing":                                           # columns that stand above the water displace none
            volume = volume.clamp_min(0.0)
            waterplane = (inside & (depth > 0)).sum((-1, -2)).to(torch.float64) * dA
        self.volume = volume[keep].sum().item()                              # design displacement [m^3]
        self.waterplane_area = waterplane[keep].sum().item()
        self.mass = cfg.density * self.volume                                # floats at the design draft
        self.center_of_buoyancy = (
            (xs[keep] * volume[keep]).sum().item() / self.volume,
            (ys[keep] * volume[keep]).sum().item() / self.volume,
            -(volume[keep] ** 2 / area[keep]).sum().item() / (2 * self.volume),
        )

    def _from_table(self, device, dtype) -> None:
        """Columns already cut from a model (hull_mesh.py); those wholly over or under the still water are in no water plane."""
        x, y, area, bottom, top = torch.tensor(self.cfg.table, dtype=torch.float64).T
        volume = area * (top.clamp(max=0.0) - bottom).clamp_min(0.0)
        self.area, self.xy, self.bottom, self.top = (v.to(device, dtype) for v in (area, torch.stack([x, y], -1), bottom, top))
        self._rise = top - self.cfg.freeboard
        self.volume = volume.sum().item()
        self.waterplane_area = area[(bottom < 0) & (top > 0)].sum().item()
        self.mass = self.cfg.density * self.volume
        self.center_of_buoyancy = tuple((v * volume).sum().item() / self.volume for v in (x, y, (top.clamp(max=0.0) + bottom) / 2))

    @property
    def num_columns(self) -> int:
        return self.area.shape[0]

    def inertia(self) -> tuple[float, float, float]:
        """Diagonal inertia about the CoM [kg m^2] from the radii of gyration. Hand this to the physics engine."""
        kx, ky, kz = self.cfg.gyration
        c = self.cfg
        return (self.mass * (kx * c.beam) ** 2, self.mass * (ky * c.length) ** 2, self.mass * (kz * c.length) ** 2)

    def _column_points(self, dev, dtype):
        """Column floor and deck points [C, 3] in the body frame, relative to the CoM. Cached per device/dtype."""
        key = (dev, dtype)
        cache = self.__dict__.setdefault("_points_cache", {})
        if key not in cache:
            com = torch.tensor(self.cfg.com, dtype=dtype, device=dev)
            xy = self.xy.to(dev, dtype)
            zeros = torch.zeros_like(xy[:, :1])
            floor = torch.cat([xy, self.bottom.to(dev, dtype)[:, None]], -1) - com
            deck = torch.cat([xy, zeros + self.cfg.freeboard + self._rise.to(dev, dtype)[:, None]], -1) - com
            cache[key] = (floor, deck)
        return cache[key]

    def submersion(self, state: BodyState, sea, t) -> tuple[torch.Tensor, torch.Tensor]:
        """Place every boat's columns and measure how deep each one sits in its sea.

        Returns floor [N, C, 3] (env-local column floor points) and depth [N, C]
        (wet depth: water height minus floor, between 0 and the column's height).
        `sea` None means still water.
        """
        floor_b, deck_b = self._column_points(state.device, state.pos.dtype)
        n = state.num_envs
        floor = state.pos[:, None, :] + body_to_world(state.quat, floor_b.expand(n, -1, -1))
        deck_z = state.pos[:, None, 2] + body_to_world(state.quat, deck_b.expand(n, -1, -1))[..., 2]
        eta = torch.zeros_like(deck_z) if sea is None else sea.height(floor[..., :2], t)
        depth = torch.minimum((eta - floor[..., 2]).clamp_min(0.0), (deck_z - floor[..., 2]).clamp_min(0.0))
        return floor, depth

    def submersion_for(self, state: BodyState, ctx) -> tuple[torch.Tensor, torch.Tensor]:
        """submersion(state, ctx.sea, ctx.t), worked out once per physics step and shared by every model that
        needs it (buoyancy and damping both do). Kept in ctx.extras, which is new each step."""
        memo = ctx.extras.get("_submersion")
        if memo is not None and memo[0] is self and memo[1] is state:
            return memo[2]
        out = self.submersion(state, ctx.sea, ctx.t)
        ctx.extras["_submersion"] = (self, state, out)
        return out

    def wet_fraction(self, depth: torch.Tensor) -> torch.Tensor:
        """[N] submerged volume over the design displacement, capped at 1. 0 = flying, 1 = at or below design draft."""
        return ((depth * self.area.to(depth)).sum(-1) / self.volume).clamp(max=1.0)


class ColumnBuoyancy(HullModel):
    """Buoyancy and wave-slope force from the hull's columns. Needs ctx.sea (None means still water).

    slanted  a column's wet volume is its area times the wet length along the hull's own axis, so a boat under water
             displaces all its volume at any tilt short of 90 degrees. Off (the physics every policy up to 19 Dec 2026
             was trained in) it is the area times the wet height straight up: 2 % too little at 10 degrees, 13 % at 30,
             half at 60, so a boat pushed under nose first may never come back up."""

    def __init__(self, geometry: HullGeometry, slanted: bool = False):
        self.geo, self.slanted = geometry, slanted
        self._rho_g_area = geometry.cfg.density * geometry.cfg.gravity * geometry.area   # [C]

    def wrench(self, state: BodyState, ctx: ModelContext) -> Wrench:
        dtype, dev, n = state.pos.dtype, state.device, state.num_envs
        floor, depth = self.geo.submersion_for(state, ctx)                              # [N, C, 3], [N, C]
        slope = torch.zeros_like(floor[..., :2]) if ctx.sea is None else ctx.sea.slope(floor[..., :2], ctx.t)

        # Apply each column's force at the middle of its wet part, measured up the hull's own vertical
        # axis. On a tilted hull that point sits sideways of the floor; using the floor instead would put
        # the centre of buoyancy at keel depth and lose the KB term of the righting moment.
        up_body = torch.zeros(n, 3, device=dev, dtype=dtype)
        up_body[:, 2] = 1.0
        hull_up = body_to_world(state.quat, up_body)                                    # [N, 3]
        along = depth / hull_up[:, 2:3].clamp_min(1e-6)                                 # wet length along the axis
        lift = self._rho_g_area.to(dev, dtype) * (along if self.slanted else depth)     # [N, C]
        force = torch.cat([-lift[..., None] * slope, lift[..., None]], -1)              # [N, C, 3]
        r = floor - state.pos[:, None, :] + (0.5 * along)[..., None] * hull_up[:, None, :]
        torque = torch.cross(r, force, dim=-1).sum(1)
        return Wrench(force.sum(1), torque)
