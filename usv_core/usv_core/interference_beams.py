"""Beams through a spray cloud: the light each beam loses, and the strongest echo the spray itself sends back.

    beams = cross(origin, dirs, limit, cloud, blind, pulse, ratio)          # SeaLidar.scan(..., spray=cloud) does this

Light lost. Every puff is a handful of balls of drops (cloud.balls(); its `lumps`), so along a beam that crosses one the optical depth is the
ball's depth x chord / diameter, with the chord of interference.py (`chord`), ragged edge included. Only the spray in front of `limit` counts (what the beam hits, or the lidar's range).

Echo. Light thrown straight back per metre and per sr is extinction / ratio. A pulse is metres long and adds up what `pulse` metres of
spray send back. The spray along the beam is cut into such stretches, the first at `blind` or where the spray begins, the next where
the last one ends or spray begins again. Each gives
    signal = pi / ratio  x  (1 - exp(-2 x)) / 2  x  exp(-2 y) / z^2         x: depth of the stretch, y: depth before it
and the strongest is kept. In these units a matt target of reflectance R, facing the lidar at range r, gives R / r^2. z is the range the
echo reads: the middle of the stretch's spray when thin (exact to first order, 1 / z^2 included), its near edge when thick:
edge + (middle - edge) (1 / x - 2 / (exp(2 x) - 1)).
Few drops. A beam is 1-3 cm wide (BEAM), so it holds m = x area / (pi d^2 / 2) drops of diameter d: hundreds in mist, one or none in thin
spray of 1 mm drops. Each stretch draws its number K of drops (Poisson, mean m; puffs of different drops: the m that gives the same
scatter), its signal goes with K / m, and its range scatters as the mean of K places in the spray. No drop, no echo. The light lost needs
no such draw: where it matters there are many drops.
NOT modelled: light scattered forward by a drop and still seen (half of what a drop larger than the beam's spread takes out, so
the depth is up to twice too large for large drops); light scattered more than once; drops that glint more than others.

Same two ways as the wave search: torch (the reference, and the Mac), and one Warp kernel per ray on an NVIDIA GPU. They draw different
random numbers.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from . import lidar_warp
from .interference import FADE, OCTAVES, SWING, TURN, WAVES, balls, chord

BEAM = (0.0095, math.radians(0.18))                      # [m] wide where it leaves the lidar, [rad] spread (Ouster OS1 datasheet)
CHUNK = 4_000_000                                        # beams x puffs looked at together by the torch path
MANY = 1e4                                               # drops from which on their number is no longer drawn
DARK = 20.0                                              # depth behind which no echo is looked for: 4e-18 of the light is left
_kernel = None


class BeamSpray(NamedTuple):
    """Per beam [N, R]: depth (one way, up to `limit`), signal of the strongest echo (0: none) and its range [m] (inf: none)."""

    depth: torch.Tensor
    signal: torch.Tensor
    range: torch.Tensor


def cross(origin, dirs, limit, cloud, blind: float, pulse: float, ratio: float, backend: str = "auto", generator=None) -> BeamSpray:
    """origin [N, 3], dirs [N, R, 3] (unit length), limit [N, R]: beams, in the frame of cloud.pos. cloud: an
    interference.SprayCloud, or anything with pos [N, P, 3], radius and drop [N, P] and depth() [N, P] (even puffs); row i is boat i's
    own spray."""
    n, r = limit.shape
    if cloud.pos.shape[0] != n:
        raise ValueError(f"the spray cloud has {cloud.pos.shape[0]} boats, the scan {n}")
    pos, radius, depth, phase, ragged = balls(cloud)[:5]                                              # [N, P, lumps]
    lumps = radius.shape[2]
    reach = ((pos - cloud.pos[:, :, None]).norm(dim=-1) + radius).amax(-1)                   # of a puff's balls from its middle
    thick = torch.where(radius > 0, depth / (2 * radius.clamp_min(1e-6)), 0.0)              # extinction [1/m]
    shade = (math.pi / 2 * cloud.drop ** 2)[..., None].expand_as(radius)                    # [m^2] light one drop takes out
    pos, radius, thick, shade, phase = (v.flatten(1, 2) for v in (pos, radius, thick, shade, phase))
    if backend != "torch" and lidar_warp.available(limit.device):
        return _warp_cross(origin, dirs, limit, cloud.pos, reach, lumps, pos, radius, thick, shade, phase, ragged, blind, pulse, ratio,
                           generator)
    puffs = [v.to(limit) for v in (pos, radius, thick, shade, phase)]
    rows = max(1, CHUNK // max(1, r * pos.shape[1]))
    parts = [_torch_cross(*(v[i:i + rows] for v in (origin, dirs, limit, *puffs)), ragged, blind, pulse, ratio, generator)
             for i in range(0, n, rows)]
    return BeamSpray(*(torch.cat(v) for v in zip(*parts)))


def _torch_cross(origin, dirs, limit, pos, radius, thick, shade, phase, ragged, blind, pulse, ratio, generator):
    to = (pos - origin[:, None])[:, None]                                                   # [N, 1, P, 3]
    near, far = chord(to, dirs[:, :, None], radius[:, None], limit[..., None], phase[:, None], ragged)           # [N, R, P]
    hit = (far > near) & (thick[:, None] > 0)
    total = ((far - near) * thick[:, None] * hit).sum(-1)
    signal, at = torch.zeros_like(limit), torch.full_like(limit, math.inf)
    n, r = hit.any(-1).nonzero(as_tuple=True)
    if n.numel() == 0:
        return total, signal, at
    slot = hit[n, r].float().topk(int(hit.sum(-1).max()), dim=-1).indices                   # [M, H]: only the puffs each beam meets
    keep = hit[n, r].gather(1, slot)
    a = torch.where(keep, near[n, r].gather(1, slot), math.inf)
    b = torch.where(keep, far[n, r].gather(1, slot), -math.inf)
    k, dim = thick[n].gather(1, slot) * keep, shade[n].gather(1, slot)
    best, where = torch.zeros_like(a[:, 0]), torch.full_like(a[:, 0], math.inf)

    def begin(after):                                                                       # where spray first is, from here on
        return torch.where(b > after[:, None], torch.maximum(a, after[:, None]), math.inf).amin(-1)

    s = begin(torch.full_like(best, blind))
    before = ((torch.minimum(b, s[:, None]) - a).clamp_min(0.0) * k).nan_to_num(0.0).sum(-1)
    while bool(((s < math.inf) & (before < DARK)).any()):
        on = (s < math.inf) & (before < DARK)
        s0 = torch.where(on, s, 0.0)[:, None]
        lo, hi = torch.maximum(a, s0), torch.minimum(b, s0 + pulse)
        part = torch.where((hi > lo) & on[:, None], (hi - lo) * k, 0.0)
        x = part.sum(-1)
        one = x.clamp_min(1e-30)
        mid = torch.where(part > 0, (lo * hi).clamp_min(0.0).sqrt(), 0.0)
        middle = (part * mid).sum(-1) / one
        wide = ((part * (mid ** 2 + torch.where(part > 0, hi - lo, 0.0) ** 2 / 12)).sum(-1) / one - middle ** 2).clamp_min(0.0).sqrt()
        deep = torch.where(x < 0.01, 1 - x / 3, 1 / x.clamp_min(0.01) - 2 / torch.expm1(2 * x.clamp_min(0.01)))
        area = math.pi / 4 * (BEAM[0] + BEAM[1] * middle) ** 2
        drops = x * (x / (part * dim).sum(-1).clamp_min(1e-30)) * area
        count = torch.poisson(drops.clamp(0.0, MANY), generator=generator)
        kind = {"generator": generator, "device": s.device, "dtype": s.dtype}
        few = drops < MANY
        shift = torch.where(few & (count > 0), wide * torch.randn(s.shape, **kind) / count.clamp_min(1.0).sqrt(), 0.0)
        z = torch.minimum(torch.maximum(s0[:, 0] + (middle + shift - s0[:, 0]) * deep, s0[:, 0]), torch.where(part > 0, hi, s0).amax(-1))
        echo = math.pi / ratio * -torch.expm1(-2 * x) / 2 * torch.exp(-2 * before) / z.clamp_min(blind).square()
        echo = torch.where(few, echo * count / drops.clamp_min(1e-30), echo)
        better = on & (x > 0) & (echo > best)
        best, where = torch.where(better, echo, best), torch.where(better, z, where)
        before = before + x
        s = torch.where(on, begin(s0[:, 0] + pulse), math.inf)
    signal[n, r], at[n, r] = best, where
    return total, signal, at


def _load():
    global _kernel
    if _kernel is not None:
        return
    import warp as wp

    wide_0, wide_1, many, dark = *BEAM, MANY, DARK                                          # fixed in the compiled kernel
    fade, swing, octaves, waves, turn = FADE, SWING, OCTAVES, WAVES, wp.mat33(*(v for row in TURN for v in row))

    @wp.func
    def wear(u: wp.vec3, phase: float) -> float:                    # as in interference.py
        p = waves * u + phase * wp.vec3(1.0, 1.7, 2.3)
        n = float(0.0)
        high = float(1.0)
        for _ in range(octaves):
            n += high * (wp.sin(p[0]) * wp.cos(p[1]) + wp.sin(p[1]) * wp.cos(p[2]) + wp.sin(p[2]) * wp.cos(p[0]))
            p = 2.0 * (turn * p)
            high = high / 2.0
        return wp.max(fade * wp.dot(u, u) + swing * n, 0.0)

    @wp.func
    def chord(to: wp.vec3, d: wp.vec3, radius: float, limit: float, phase: float, ragged: float, start: float,
              end: float) -> wp.vec2:                               # as in interference.py; nothing for balls outside start to end
        along = wp.dot(to, d)
        aside = to - along * d
        gap = radius * radius - wp.dot(aside, aside)
        if not (gap > 0.0):
            return wp.vec2(0.0, 0.0)
        half = wp.sqrt(gap)
        if along + half <= start or along - half >= end:
            return wp.vec2(0.0, 0.0)
        if ragged > 0.0:
            half = half * wp.exp(-ragged * wear(aside / radius, phase))
        return wp.vec2(wp.max(along - half, 0.0), wp.min(along + half, limit))

    @wp.func
    def past(pos: wp.array3d(dtype=float), radius: wp.array2d(dtype=float), i: int, j: int, o: wp.vec3, d: wp.vec3) -> bool:
        to = wp.vec3(pos[i, j, 0], pos[i, j, 1], pos[i, j, 2]) - o              # the beam passes the puff, and so all its lumps
        aside = to - wp.dot(to, d) * d
        return not (wp.dot(aside, aside) < 1.001 * radius[i, j] * radius[i, j])

    @wp.kernel
    def through_spray(origin: wp.array2d(dtype=float), dirs: wp.array3d(dtype=float), limit: wp.array2d(dtype=float),
                      whole: wp.array3d(dtype=float), size: wp.array2d(dtype=float), lumps: int,
                      pos: wp.array3d(dtype=float), radius: wp.array2d(dtype=float), thick: wp.array2d(dtype=float),
                      shade: wp.array2d(dtype=float), phase: wp.array2d(dtype=float), ragged: float, seed: wp.array(dtype=wp.int32), blind: float, pulse: float, back: float,
                      puffs: int, depth: wp.array2d(dtype=float), signal: wp.array2d(dtype=float), at: wp.array2d(dtype=float)):
        i, r = wp.tid()
        o = wp.vec3(origin[i, 0], origin[i, 1], origin[i, 2])
        d = wp.vec3(dirs[i, r, 0], dirs[i, r, 1], dirs[i, r, 2])
        total = float(0.0)
        none = float(1.0e30)
        s = float(1.0e30)
        before = float(0.0)
        for k in range(puffs):                                      # all the spray, and where the first stretch begins
            if lumps > 1 and past(whole, size, i, k, o, d):
                continue
            for j in range(k * lumps, (k + 1) * lumps):
                if thick[i, j] > 0.0:
                    c = chord(wp.vec3(pos[i, j, 0], pos[i, j, 1], pos[i, j, 2]) - o, d, radius[i, j], limit[i, r], phase[i, j], ragged, 0.0,
                              limit[i, r])
                    if c[1] > c[0]:
                        total += (c[1] - c[0]) * thick[i, j]
                        before += wp.max(wp.min(c[1], blind) - c[0], 0.0) * thick[i, j]
                        if c[1] > blind:
                            s = wp.min(s, wp.max(c[0], blind))
        depth[i, r] = total
        best = float(0.0)
        where = float(wp.inf)
        state = wp.rand_init(seed[i], r)
        while s < none and before < dark:
            e = s + pulse
            x = float(0.0)
            first = float(0.0)
            second = float(0.0)
            mixed = float(0.0)
            end = float(s)
            after = float(1.0e30)
            for k in range(puffs):
                if lumps > 1 and past(whole, size, i, k, o, d):
                    continue
                for j in range(k * lumps, (k + 1) * lumps):
                    if thick[i, j] > 0.0:
                        c = chord(wp.vec3(pos[i, j, 0], pos[i, j, 1], pos[i, j, 2]) - o, d, radius[i, j], limit[i, r], phase[i, j], ragged, s,
                                  after)
                        lo = wp.max(c[0], s)
                        hi = wp.min(c[1], e)
                        if hi > lo:
                            part = (hi - lo) * thick[i, j]
                            mid = wp.sqrt(lo * hi)
                            x += part
                            first += part * (mid - s)
                            second += part * ((mid - s) * (mid - s) + (hi - lo) * (hi - lo) / 12.0)
                            mixed += part * shade[i, j]
                            end = wp.max(end, hi)
                        if c[1] > c[0] and c[1] > e:
                            after = wp.min(after, wp.max(c[0], e))
            if x > 0.0:
                middle = first / x
                wide = wp.sqrt(wp.max(second / x - middle * middle, 0.0))
                deep = 1.0 - x / 3.0
                got = 2.0 * x * (1.0 - x)                           # 1 - exp(-2 x), whose difference cancels when x is small
                if x >= 0.01:
                    deep = 1.0 / x - 2.0 / (wp.exp(2.0 * x) - 1.0)
                if x >= 1.0e-3:
                    got = 1.0 - wp.exp(-2.0 * x)
                beam = wide_0 + wide_1 * (s + middle)
                drops = x * (x / wp.max(mixed, 1.0e-30)) * 0.7853982 * beam * beam
                gain = float(1.0)
                if drops < many:
                    count = float(wp.poisson(state, drops))
                    gain = count / wp.max(drops, 1.0e-30)
                    if count > 0.0:
                        middle += wide * wp.randn(state) / wp.sqrt(count)
                z = wp.clamp(s + middle * deep, s, end)
                echo = gain * back * got * wp.exp(-2.0 * before) / (z * z)
                if echo > best:
                    best = echo
                    where = z
            before += x
            s = after
        signal[i, r] = best
        at[i, r] = where

    _kernel = through_spray


def _warp_cross(origin, dirs, limit, whole, size, lumps, pos, radius, thick, shade, phase, ragged, blind, pulse, ratio, generator):
    import warp as wp

    _load()
    f = lambda x: wp.from_torch(x.to(torch.float32).contiguous())
    seed = torch.randint(0, 2 ** 31 - 1, limit.shape[:1], generator=generator, device=limit.device, dtype=torch.int32)
    out = [torch.empty(limit.shape, device=limit.device, dtype=torch.float32) for _ in range(3)]
    wp.launch(_kernel, dim=tuple(limit.shape), device=wp.device_from_torch(limit.device),
              inputs=[f(origin), f(dirs), f(limit), f(whole), f(size), lumps, f(pos), f(radius), f(thick), f(shade), f(phase), float(ragged),
                      wp.from_torch(seed), float(blind), float(pulse), math.pi / ratio / 2, int(size.shape[1])], outputs=[wp.from_torch(v) for v in out])
    return BeamSpray(*(v.to(limit.dtype) for v in out))
