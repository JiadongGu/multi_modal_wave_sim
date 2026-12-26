"""Lidar against the sea: one independent lidar per boat, each seeing only its own sea.

Isaac Lab's ray caster only hits meshes frozen at startup, and the sea is a moving
formula, so the rays are intersected with the sea directly through the sea socket.
Row i of the scan uses environment i's sea and boat i's pose; nothing is shared
between boats and nothing touches the rendered scene.

Pattern: `channels` elevation angles times a full circle of azimuths, fixed to the
hull (x forward, y port, z up), so the scan rolls and pitches with the boat.

Finding the hit, for a ray origin o and direction d: the ray is above the water at
range s while f(s) = o_z + s d_z - eta(o_xy + s d_xy, t) > 0.
  1. Limit the search. No wave is higher than the sum of its amplitudes, so the ray
     can only meet the water where its height is within that bound.
  2. March through that window in `march_steps` steps; the first step with f <= 0
     brackets the hit.
  3. Bisect the bracket.
A crest narrower than one march step can be jumped over (steps are longest on near-level
rays at long range). A sensor already under the water reads range 0. No return reads inf.

What comes back off the water (LidarCfg.water). "solid": every beam that meets water returns (the default, and all
results before Dec 2026). "angle": each beam that meets water returns with a chance set by the light it gets back,
as the reflectance of a matt target, facing the lidar, that would send back as much. With a the angle between the
beam and the water's normal where it lands (waves included; 0 = straight on, 90 = skimming):
  clear water  0.02 exp(-tan^2 a / s) / (4 s cos^5 a): mirror facets that happen to face the lidar. s is the slope
               variance of the ripples the sea model does not draw. Hu et al. 2008 (Atmos. Chem. Phys. 8, 3593, eq. 3
               and 4; reflectance 0.0193 at 1064 nm, measured from space looking straight down), divided by cos a to
               count per beam and with the exponent that fits s = total variance. Near-level beams get nothing.
  foam         FOAM_REFLECTANCE cos a: a matt scatterer.
  needed       0.10 (range / ref_range)^2: a 10 % target just makes it at ref_range, and light falls with range^2.
Chance of a return: foam 0.9^((needed / foam)^5), fitted to one lidar's datasheets (Ouster OS1: 90 % at one range, 50 %
at 1.2 times it). Clear water exp(-needed / clear): single glints flicker, taken as exponential (an assumption).
Real boats agree in kind: "few or no returns" off inland water (arXiv 2609.14903), spurious ones from wakes and breaking
crests (arXiv 2608.21276). NOT modelled: muddy water, which does return (2609.14903, 45-56 NTU); mirror images of
objects in calm water; the lidar's own blind zone and weaker gain close up, so returns within a few metres are an upper limit.

Spray (scan(..., spray=cloud), a SprayCloud; without it nothing here runs). interference_beams.py gives, per beam, the optical depth
D up to what it hits and the strongest echo of the spray, S, where a matt target of reflectance R at range r gives R / r^2.
  the target   is seen with the light left, exp(-2 D), out and back: needed is exp(2 D) times larger. Water under "angle" takes
               its own formulas; objects, hulls and "solid" water, which always return without spray, return with the foam
               formula's chance divided by its value at D = 0, so a beam that meets no spray is never lost.
  the spray    returns with the foam formula's chance: 0.9^((needed at 1 m / S)^5).
  both seen    the stronger one is reported, as lidars with one return do (Ouster OS1: "strongest"); the fog model of Hahner et al.
               2021 (arXiv 2108.05249) for cars' lidars does the same.
Against real scans of cars on a wet road, on drives held out (tools/perception/road_spray.py, SemanticSpray++): 2 of the 6 measures planned
at the start match: the range step between neighbouring echoes, and the share of spray among beams that miss the car, which returns
scattered at random match too and which fails once a mistake in the tool is repaired. Misses: echoes too evenly faint (two measures), too
little clumped, spread a little too wide along the beam (inside after the repair). Of two measures added later, car returns lost per
echo matches, but chance does as well; "the next beam returns spray too" matched and misses after the repair. Echoes within 4 m: untested.
All that was read with even puffs. With puffs of 16 ragged lumps the same drives, no longer unseen, give 3 of 6 (8 lumps: 2): the clumping
comes inside, at about half of the real median; the echoes stay too evenly faint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .conventions import BodyState, body_to_world
from .interference_beams import cross


@dataclass
class LidarCfg:
    """channels × (360 / horizontal_res) rays. mount: lidar position in the body frame, from the CoM [m]."""

    channels: int = 16
    vertical_fov: tuple[float, float] = (-15.0, 15.0)   # degrees
    horizontal_res: float = 2.0                         # degrees
    max_range: float = 100.0                            # [m]
    mount: tuple[float, float, float] = (0.0, 0.0, 1.5)
    update_period: float = 0.1                          # [s] of simulated time, used by the environment
    march_steps: int = 32
    refine_steps: int = 10
    wave_bound: float = 15.0                            # [m] height limit for a sea that does not report one
    backend: str = "auto"                               # wave search: "torch", "warp" (one GPU kernel per ray,
                                                        # lidar_warp.py) or "auto" (warp when it can run here)
    level: bool = False                                 # rays turn with the heading only (roll and pitch removed,
                                                        # like an IMU-stabilised scan); the sensor still rides the hull
    noise_std: float = 0.0                              # [m] range noise, Gaussian, on every return
    noise_rel: float = 0.0                              # extra noise as a share of the range (std = std + rel x range)
    dropout: float = 0.0                                # chance that a return is lost (reads inf, source NONE)
    water: str = "solid"                                # beams that meet water: "solid" all return; "angle" by the angle
                                                        # and foam (see the top of this file)
    ref_range: float = 90.0                             # [m] where a 10 % matt target returns 9 times in 10 (Ouster OS1
                                                        # rev 7: 90; weaker lidars 40-50); used by water="angle" and spray
    # used with scan(..., spray=) only; limits in SPRAY_LIMITS
    reflectance: float = 0.10                           # of obstacles and hulls: a dark target of the datasheets (bright: 0.8)
    drop_ratio: float = 40.0                            # [sr] light a drop takes out / throws straight back. 19 for cloud drops
                                                        # (O'Connor et al. 2004); 20-60 at 0.1-0.3 mm and 30-100 at 1-4 mm a few
                                                        # mrad beside straight back, where the receiver sits
                                                        # (tools/perception/drop_backscatter.py)
    blind: float = 0.5                                  # [m] no echo of spray closer than this (OS1 rev 7: 0.5)
    pulse: float = 1.5                                  # [m] of spray that answer together: half a 10 ns pulse (typical:
                                                        # 10-20 ns, Hahner et al. 2021)


NONE, WATER, OBJECT, VESSEL, SPRAY = 0, 1, 2, 3, 4      # what a return hit (LidarScan.source)

CALM_RIPPLE = 3e-3                                      # slope variance in calm air (Cox & Munk 1954); ~0.07 at 13 m/s wind
WATER_REFLECTANCE = 0.02                                # straight on, 0.0193 at 1064 nm (Hu et al. 2008)
FOAM_REFLECTANCE = 0.14                                 # whitecaps 0.22 +- 0.11 in visible light (Koepke 1984), about a
                                                        # third less near 865 nm (Frouin et al. 1996): range 0.07-0.36
RIPPLE_RANGE = (1e-6, 0.3)                              # what the clear-water formula can take: a mirror, and twice the
                                                        # ~0.14 of a 40 m/s wind (beyond ~1 it would light up level beams)
SPRAY_LIMITS = {"reflectance": (0.01, 1.0), "drop_ratio": (5.0, 500.0), "blind": (0.1, 5.0), "pulse": (0.1, 5.0)}
MAX_REF_RANGE = 1000.0                                  # [m] several times any lidar we know; far beyond it water turns solid


def _in_range(name: str, value, lo: float, hi: float, floor: float):
    """A number outside lo..hi is refused; an [N] tensor is clamped (checking it would make the GPU wait)."""
    if torch.is_tensor(value):
        return value.clamp(floor, hi)
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be within {lo:g} to {hi:g}, got {value!r}")
    return max(value, floor)


def water_return_chance(cos_a, ranges, foam, ripple, ref_range: float):
    """Chance that a beam meeting water comes back (formulas: top of this file). cos_a: cosine between the beam and the
    water's normal; foam: share of the surface that is foam, 0-1; ripple: slope variance of the undrawn ripples, 0-0.3
    (0 is a mirror: only straight-on beams return). See _in_range for values outside."""
    foam = _in_range("foam", foam, 0.0, 1.0, 0.0)
    ripple = _in_range("ripple", ripple, 0.0, RIPPLE_RANGE[1], RIPPLE_RANGE[0])
    cos_a = cos_a.clamp(1e-3, 1.0)
    needed = 0.10 * (ranges / ref_range) ** 2
    clear = WATER_REFLECTANCE / (4.0 * ripple * cos_a ** 5) * torch.exp((1.0 - cos_a ** -2) / ripple)
    p_clear = torch.nan_to_num(torch.exp(-needed / clear), nan=0.0)        # 0 / 0: no light back, whatever was needed
    p_foam = 0.9 ** ((needed / (FOAM_REFLECTANCE * cos_a)) ** 5)
    return p_clear + foam * (p_foam - p_clear)


@dataclass
class LidarScan:
    """ranges [N, R] in metres (inf: no return). hits [N, R, 3] in the same frame as state.pos (inf: no return).
    source [N, R]: NONE, WATER, OBJECT, VESSEL or SPRAY, the simulator's truth for each return (to measure sea clutter).
    water [N, R], only with LidarCfg.water="angle": the exact range where water stopped the beam, returned or not
    (inf: water did not stop it).
    Only with spray, all [N, R]: clear, clear_source: ranges and source as they would be without the spray, before noise and
    dropout; light: share of the light left after the spray in front of what the beam meets, out and back (1: no spray)."""

    ranges: torch.Tensor
    hits: torch.Tensor
    source: torch.Tensor | None = None
    water: torch.Tensor | None = None
    clear: torch.Tensor | None = None
    clear_source: torch.Tensor | None = None
    light: torch.Tensor | None = None


def sectors(ranges: torch.Tensor, cfg: LidarCfg) -> torch.Tensor:
    """[N, azimuths]: the nearest return per azimuth sector over all rows (a 2D or 2.5D scan as the policy sees it).
    Ray order is row-major (row 0 = lowest elevation), as SeaLidar builds it."""
    n = ranges.shape[0]
    return ranges.reshape(n, cfg.channels, -1).min(dim=1).values


class SeaLidar:
    def __init__(self, cfg: LidarCfg | None = None, device="cpu", dtype=torch.float32):
        self.cfg = cfg or LidarCfg()
        c = self.cfg
        if c.water not in ("solid", "angle"):
            raise ValueError(f"LidarCfg.water is 'solid' or 'angle', got {c.water!r}")
        if c.water == "angle" and not 0.0 < c.ref_range <= MAX_REF_RANGE:
            raise ValueError(f"LidarCfg.ref_range must be above 0 and at most {MAX_REF_RANGE:g} m, got {c.ref_range!r}")
        for name, (lo, hi) in SPRAY_LIMITS.items():
            _in_range(f"LidarCfg.{name}", getattr(c, name), lo, hi, lo)
        elevation = torch.deg2rad(torch.linspace(c.vertical_fov[0], c.vertical_fov[1], c.channels, device=device, dtype=dtype))
        azimuth_count = int(round(360.0 / c.horizontal_res))
        azimuth = torch.arange(azimuth_count, device=device, dtype=dtype) * 2.0 * math.pi / azimuth_count
        el, az = torch.meshgrid(elevation, azimuth, indexing="ij")
        self.directions = torch.stack([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()], -1).reshape(-1, 3)  # [R, 3] body
        self.mount = torch.tensor(c.mount, device=device, dtype=dtype)

    @property
    def num_rays(self) -> int:
        return self.directions.shape[0]

    def _torch_sea_ranges(self, above_water, start, end, n, r, o):
        c = self.cfg
        submerged = above_water(torch.zeros(n, r, device=o.device, dtype=o.dtype)) <= 0.0
        searching = (end > start) & ~submerged
        low = start.clone()
        high = end.clone()
        found = torch.zeros_like(searching)
        previous = start.clone()
        for step in range(1, c.march_steps + 1):
            s = start + (end - start) * step / c.march_steps
            crossed = searching & ~found & (above_water(s) <= 0.0)
            low = torch.where(crossed, previous, low)
            high = torch.where(crossed, s, high)
            found |= crossed
            previous = s
            if not bool((searching & ~found).any()):
                break

        for _ in range(c.refine_steps):
            middle = 0.5 * (low + high)
            below = above_water(middle) <= 0.0
            high = torch.where(below, middle, high)
            low = torch.where(below, low, middle)

        ranges = torch.where(found, high, torch.full_like(high, math.inf))
        ranges = torch.where(submerged, torch.zeros_like(ranges), ranges)
        return ranges

    def scan(self, state: BodyState, sea, t, objects=None, vessels=None, rows=None, self_slot=None,
             generator: torch.Generator | None = None, foam=0.0, ripple=CALM_RIPPLE, spray=None) -> LidarScan:
        """One scan for every row of `state`. Rays stop at the first thing they hit: the sea and, if given,
        `objects` (world.WorldObjects: obstacles, docks, walls) and `vessels` (world.VesselBoxes: other hulls).

        rows       [N] world of each row (default: row i is world i). `sea` must already answer per row
                   (a world sea when rows are worlds, or its select(rows) view; see fleet.VesselGroup.sea)
        self_slot  [N] each row's own slot in `vessels` (from VesselBoxes.build), so a lidar never sees its hull
        generator  for the noise and dropouts (LidarCfg.noise_std / noise_rel / dropout) and the returns off water and spray
        foam       share of the water that is foam, 0-1, and
        ripple     slope variance of the ripples `sea` does not draw, 0-0.3: a number or [N]; used by LidarCfg.water="angle" only
        spray      interference.SprayCloud, row i = boat i, its puffs in the frame of state.pos; None: no spray
        """
        c, n, r = self.cfg, state.num_envs, self.num_rays
        origin = state.pos + body_to_world(state.quat, self.mount.expand(n, 3))             # [N, 3]
        aim = state.quat
        if c.level:                                       # heading only: (0, 0, sin(yaw / 2), cos(yaw / 2))
            x, y, z, w_ = state.quat.unbind(-1)
            yaw = torch.atan2(2 * (w_ * z + x * y), 1 - 2 * (y * y + z * z))
            zero = torch.zeros_like(yaw)
            aim = torch.stack([zero, zero, torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)
        d = body_to_world(aim, self.directions.expand(n, -1, -1))                           # [N, R, 3]
        o = origin[:, None, :].expand(n, r, 3)

        def above_water(s):                                                                 # f(s), [N, R]
            p = o + s[..., None] * d
            return p[..., 2] - sea.height(p[..., :2], t)

        bound = sea.height_bound() if hasattr(sea, "height_bound") else None
        bound = torch.full((n,), c.wave_bound, device=o.device, dtype=o.dtype) if bound is None else bound.to(o)
        bound = bound[:, None] + 0.01                                 # margin: flat water's bound is exactly 0
        oz, dz = o[..., 2], d[..., 2]
        safe_dz = torch.where(dz.abs() < 1e-6, torch.full_like(dz, 1e-6), dz)
        to_bound_top, to_bound_bottom = (bound - oz) / safe_dz, (-bound - oz) / safe_dz
        start = torch.minimum(to_bound_top, to_bound_bottom).clamp_min(0.0)                 # ray enters the wave band
        end = torch.maximum(to_bound_top, to_bound_bottom).clamp_max(c.max_range)           # ray leaves it, or range limit
        level = dz.abs() < 1e-6
        inside = oz.abs() <= bound
        start = torch.where(level, torch.zeros_like(start), start)
        end = torch.where(level, torch.where(inside, torch.full_like(end, c.max_range), torch.full_like(end, -1.0)), end)

        ranges = waves = None
        if c.backend in ("warp", "auto"):
            from . import lidar_warp
            if lidar_warp.available(o.device):
                waves = lidar_warp.waves_of(sea, t, n, o.device, o.dtype)                   # None: a sea it cannot search
                if waves is not None:
                    ranges = lidar_warp.sea_ranges(origin, d, sea, t, start, end, c.march_steps, c.refine_steps, waves)
            elif c.backend == "warp":
                raise RuntimeError("LidarCfg.backend='warp' needs the warp package and a CUDA device")
        if ranges is None:                                  # torch reference path (also seas the kernel lacks)
            ranges = self._torch_sea_ranges(above_water, start, end, n, r, o)
        source = torch.where(torch.isfinite(ranges), torch.full(ranges.shape, WATER, dtype=torch.uint8, device=o.device),
                             torch.full(ranges.shape, NONE, dtype=torch.uint8, device=o.device))
        if objects is not None or vessels is not None:
            from .world import BOX, ray_ranges

            w = torch.arange(n, device=o.device) if rows is None else torch.as_tensor(rows, dtype=torch.long, device=o.device)
            if objects is not None:
                g = lambda x: x[w]
                r_obj = ray_ranges(o, d, g(objects.kind), g(objects.a), g(objects.b), g(objects.radius),
                                   g(objects.yaw), g(objects.top), g(objects.active), c.max_range)
                source = torch.where(r_obj < ranges, torch.full_like(source, OBJECT), source)
                ranges = torch.minimum(ranges, r_obj)
            if vessels is not None and vessels.active.shape[1] > 0:
                active = vessels.active[w].clone()
                if self_slot is not None:
                    own = torch.as_tensor(self_slot, dtype=torch.long, device=o.device)
                    mine = own >= 0
                    active[mine.nonzero(as_tuple=False).squeeze(-1), own[mine]] = False
                kind = torch.full_like(active, BOX, dtype=torch.long)
                zeros = torch.zeros_like(vessels.yaw[w])
                r_ves = ray_ranges(o, d, kind, vessels.centre[w], vessels.half[w], zeros,
                                   vessels.yaw[w], vessels.top[w], active, c.max_range)
                source = torch.where(r_ves < ranges, torch.full_like(source, VESSEL), source)
                ranges = torch.minimum(ranges, r_ves)
        beams = None
        if spray is not None:
            if not 0.0 < c.ref_range <= MAX_REF_RANGE:
                raise ValueError(f"LidarCfg.ref_range must be above 0 and at most {MAX_REF_RANGE:g} m, got {c.ref_range!r}")
            beams = cross(origin, d, ranges.clamp(max=c.max_range), spray, c.blind, c.pulse, c.drop_ratio, c.backend,
                          generator)
            met, met_range = source, ranges                              # what stops each beam, returned or not
            clear, clear_source = ranges, source
        water = None
        if c.water == "angle":
            wet = source == WATER
            water = torch.where(wet, ranges, torch.full_like(ranges, math.inf))
            if waves is not None:
                cos_a = lidar_warp.hit_cosine(origin, d, water, waves)
            else:
                slope = sea.slope(o[..., :2] + torch.where(wet, ranges, torch.zeros_like(ranges))[..., None] * d[..., :2], t)
                cos_a = ((slope * d[..., :2]).sum(-1) - dz) / torch.sqrt(1.0 + (slope * slope).sum(-1))
            per_row = lambda v: v.to(ranges).reshape(-1, 1) if torch.is_tensor(v) else v
            chance = water_return_chance(cos_a, water, per_row(foam), per_row(ripple), c.ref_range)
            draw = torch.rand(ranges.shape, generator=generator, device=o.device, dtype=ranges.dtype)
            lost = wet & (ranges > 0.0) & ~(draw < chance)               # 0 m: the lidar itself is under water
            if beams is not None:
                clear = torch.where(lost, torch.full_like(ranges, math.inf), ranges)
                clear_source = torch.where(lost, torch.full_like(source, NONE), source)
                chance = water_return_chance(cos_a, water * torch.exp(beams.depth), per_row(foam), per_row(ripple), c.ref_range)
                lost = wet & (ranges > 0.0) & ~(draw < chance)
            ranges = torch.where(lost, torch.full_like(ranges, math.inf), ranges)
            source = torch.where(lost, torch.full_like(source, NONE), source)
        if beams is not None:
            at_1m = 0.10 / c.ref_range ** 2
            bright = torch.where(met == WATER, FOAM_REFLECTANCE, c.reflectance).to(ranges)
            sure = (met == NONE) | (met_range <= 0.0) | ((met == WATER) & (c.water == "angle"))      # nothing (more) to lose
            short = (at_1m * met_range ** 2 / bright).clamp(1e-6, 1e6)       # bounded: infinite x 0 would lose a beam in clear air
            chance = 0.9 ** (short ** 5 * torch.expm1(10.0 * beams.depth))
            kw = {"generator": generator, "device": o.device, "dtype": ranges.dtype}
            lost = ~sure & ~(torch.rand(ranges.shape, **kw) < chance)
            ranges = torch.where(lost, torch.full_like(ranges, math.inf), ranges)
            source = torch.where(lost, torch.full_like(source, NONE), source)
            seen = torch.rand(ranges.shape, **kw) < 0.9 ** ((at_1m / beams.signal) ** 5)
            left = torch.where(source == NONE, 0.0, bright * torch.exp(-2.0 * beams.depth) / met_range.clamp_min(1e-6) ** 2)
            echo = seen & (beams.signal > left)
            ranges = torch.where(echo, beams.range, ranges)
            source = torch.where(echo, torch.full_like(source, SPRAY), source)
        if c.noise_std > 0 or c.noise_rel > 0 or c.dropout > 0:
            kw = {"generator": generator, "device": o.device, "dtype": ranges.dtype}
            found = torch.isfinite(ranges)
            std = c.noise_std + c.noise_rel * torch.nan_to_num(ranges, posinf=0.0)
            noisy = (ranges + std * torch.randn(ranges.shape, **kw)).clamp_min(0.0)
            ranges = torch.where(found, noisy, ranges)
            lost = found & (torch.rand(ranges.shape, **kw) < c.dropout)
            ranges = torch.where(lost, torch.full_like(ranges, math.inf), ranges)
            source = torch.where(lost, torch.full_like(source, NONE), source)
        hits = torch.where(torch.isfinite(ranges)[..., None], o + torch.nan_to_num(ranges, posinf=0.0)[..., None] * d,
                           torch.full_like(o, math.inf))
        if beams is None:
            return LidarScan(ranges, hits, source, water)
        return LidarScan(ranges, hits, source, water, clear, clear_source, torch.exp(-2.0 * beams.depth))
