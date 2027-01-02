"""Fast water for camera training: sea and sky painted into the pictures of all boats by one Warp kernel, without any mesh.

    water = FastWater(num_boats, device=dev, seed=0)              # draws how each boat's day looks
    rgb, depth = water.draw(rgb, depth, pos, quat, K, sea, t)     # Isaac's pictures, with sea and sky where no object is
    water.reset(ids)                                              # new looks for these boats
    light, depth = water.light(...the same..., drops)             # the light itself, before a camera makes 0-255 of it
    rgb = water.develop(light, gain, glow)                        # and the picture of it

Input    rgb [N, H, W, 3] uint8 and depth [N, H, W] (or [..., 1]; along the lens axis, inf: nothing there) as Isaac's camera gives them;
         pos [N, 3], quat [N, 4] (x, y, z, w; x ahead, z up) of the cameras in the frame of the sea (plot position + treadmill offset,
         z = 0 at the still water); K the 3 x 3 lens matrix; sea and t: what the physics uses.
Output   new rgb and depth. A pixel whose object is nearer than the sea shows the object; the rest is sea (with its depth) or sky.
         Light: linear, half floats, 1 about white, the sun's disc in the ten thousands. Isaac's pictures are turned back into light (`unfilm`).

Effects, not a renderer. For each pixel:
1. Where the ray meets the sea: the sum of sines of the physics. It walks with the MARCH strongest waves, in steps as long as the
   height over the water allows, and close to the water with all of them. Where the waves are lower than a pixel, the sea is a plane.
2. The slope there. Each sine is averaged over the pixel's own patch of water (a Gaussian: wave times exp(-x), Gaussian of its phase),
   so far water does not flicker. Slopes lost that way are kept as roughness, as Olano & Baker's LEAN mapping does. Waves shorter than
   the simulator's come from one tile of ripples that all boats share, turned and shifted for each; still shorter ones are roughness.
   How rough in all: water_look.py, from the sea.
3. The light: the sky mirrored by the angle (Schlick), for the slopes one can see from there (at a flat angle mostly those that face
   the eye); sunlight mirrored by the share of slopes that point at the sun (Cox & Munk's idea); the water's own colour.
   Sparks: that share is an average over the pixel's patch of water. One facet of the patch is looked up in the finest ripples (they run with the
   sea), and only what is left of the roughness, SHARP of it, stays an average: a few pixels get all the light and the others none, the same in all.
4. Foam where the water falls faster than a share of g, now, 0.6 or 1.3 s ago: the same sines with an earlier phase, so nothing is
   remembered from frame to frame. A fixed lace pattern wears it away. Close by (CLOSE) the same pattern is laid in it twice more, 4 cm to
   1 cm fine: streaks along the wind and froth, with holes, and the white grows with the thickness of the foam in place of an even patch. By eye.
5. The air: light from d metres away keeps exp(-fade d) (usv_core/interference_air.py) and gets the light of the sky at the horizon there, brighter
   towards the sun, for the rest. The haze is a layer (`_layer`), so the sky and the sun are seen through more of it the lower one looks. The 50 km of
   a clear day are in the painted sky already. Rain also makes the water rough and dull, with rings of drops within some 10 m, and covers a share of each pixel with drops (`drops`).
The sky is one formula (horizon to zenith, glow round the sun, a layer of clouds); the sea mirrors the same one, blurred.

Not in it: the hull's mirror image and shadow on the water, looking into the water, wakes, spray. Isaac lights the boats
with its own sun, not with this one. An object's outline keeps a trace of the floor Isaac drew behind it: `dark_floor(cfg.scene)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import warp as wp

from usv_core.interference_air import extinction, rain_extinction
from usv_core.interference_camera import rain_drops

from .water_look import water_look

wp.set_module_options({"enable_backward": False, "fast_math": True})

MARCH, STEPS = 14, 24                                       # waves used on the way, and steps at most
RIPPLE_N, RIPPLE_M = 512, 23.7                              # the tile of ripples: cells, size [m]
RIPPLE_WAVES = (0.12, 2.4)                                  # [m] their lengths
LACE_N, LACE_M = 512, 9.3                                   # pattern of foam
CLOSE = 1.2                                                 # foam closer than this many of its pattern's cells (18 mm) to a pixel gets finer foam in it: in
                                                            # a picture 1280 wide from 13 m on, wholly from 3 m; in one under 430 wide (47 deg) never
CLOUD_N = 512
CLEAR = 50.0                                                # [km] visibility of the day as painted
POCK = 0.06                                                 # [m] squares of the sea in which one rain drop at a time makes a ring
SHOWER = 1500.0                                             # [m] of rain on the way to a low sun, at most: by eye
SHARP = 0.30                                                # share of the roughness that a spark's own facet has
FINE, SMOOTH = 0.00068, 0.75                                # [rad] a pixel up to which sparks stay apart (1280 across 47 deg), and how fast more even beyond
EVEN = 0.33                                                 # so that the path is as bright in a small picture as in a large one
GLOW = 0.9                                                  # light of the sky beside the sun, over the sky's own, for sunlight of 7: by eye
GLARING, MOST = 1.3, 3.0                                    # light no sky has, and the most a pixel counts over it
GRID = 32                                                   # cells across the picture for what the lens spreads and the meter sees
FLOOR = (0.025, 0.030, 0.036)                               # Isaac shows it about as bright as the painted sea is on average


@dataclass
class FastWaterCfg:
    """How a day may look. (lo, hi): drawn for each boat at reset; lo == hi pins it."""

    sun_height: tuple[float, float] = (15.0, 60.0)          # [deg]
    sun_from: tuple[float, float] = (-180.0, 180.0)         # [deg] to the left of +x
    clouds: tuple[float, float] = (0.0, 1.0)                # share of the sky
    light: tuple[float, float] = (0.75, 1.3)                # exposure
    warmth: tuple[float, float] = (-0.06, 0.06)             # red up and blue down
    depth_tone: tuple[float, float] = (0.0, 1.0)            # water: 0 deep blue, 1 green coast
    murk: tuple[float, float] = (0.6, 1.6)                  # how much light the water sends back
    roughness: tuple[float, float] = (0.7, 1.3)             # times what the sea's wind gives
    foam: tuple[float, float] = (0.8, 1.2)                  # 1: the threshold of water_look; more: more foam


def _uniform(cfg_range, n, gen):
    return cfg_range[0] + (cfg_range[1] - cfg_range[0]) * torch.rand(n, generator=gen)


def light_of(height, side, clouds):
    """The light of days with the sun `height` and `side` degrees up and to the left of +x under a share of clouds, [N] each -> towards the
    sun, sunlight on a square metre facing it, colours of zenith and horizon, the sky's light on average, [N, 3] each. By eye."""
    dev = height.device
    rgb = lambda *v: torch.tensor(v, device=dev)
    deg, height, side, clouds = height, torch.deg2rad(height), torch.deg2rad(side), clouds[:, None]
    air = 1 / (torch.sin(height) + 0.15 * (3.885 + deg) ** -1.253)
    sunlight = 9.0 * torch.exp(-air[:, None] * rgb(0.10, 0.17, 0.32)) * (1 - 0.97 * clouds ** 3)
    grey = clouds ** 2 * 0.8
    day = 0.55 + 0.45 * torch.sin(height)[:, None]
    zenith = day * (rgb(0.09, 0.21, 0.52) * (1 - grey) + rgb(0.42, 0.46, 0.52) * grey)
    horizon = day * (rgb(0.52, 0.66, 0.86) * (1 - grey) + rgb(0.60, 0.64, 0.68) * grey)
    sun = torch.stack([torch.cos(height) * torch.cos(side), torch.cos(height) * torch.sin(side), torch.sin(height)], -1)
    return sun, sunlight, zenith, horizon, 0.55 * zenith + 0.45 * horizon + 0.02 * sunlight


def _horizon(eye):
    """[m] to the horizon from `eye` metres up: the earth is round, the painted sea is not."""
    return 3570.0 * eye.clamp_min(0.1).sqrt()


def _layer(visibility):
    """[m] height of haze one can see `visibility` km through: a kilometre of it, thick fog a hundred metres. By eye."""
    return 1000.0 * (visibility / 5.0).clamp(max=1.0) ** 0.5


def through_haze(visibility, rain):
    """How often light from straight above is caught, over a clear day: optical depth [N] of the haze and rain over a boat."""
    return extinction(visibility) * _layer(visibility) - extinction(CLEAR) * 1000.0 + 1000.0 * rain_extinction(rain)


def direct_share(height, visibility, rain):
    """Share of the sunlight that comes straight from the sun, `height` degrees up, through haze and rain [N]. A shower is SHOWER wide: a low sun
    shines in from beside it, and gets through a light one."""
    way = 1 / torch.sin(torch.deg2rad(height)).clamp_min(0.05)
    return torch.exp(-through_haze(visibility, torch.zeros_like(rain)) * way - rain_extinction(rain) * (1000.0 * way).clamp(max=SHOWER))


def unfilm():
    """[256] what `film` made each step of a picture from, colour by colour, before its mixing of colours."""
    z = (torch.arange(256, dtype=torch.float64) / 255) ** (1 / 0.4545)
    a, b, c = 2.51 - 2.43 * z, 0.03 - 0.59 * z, -0.14 * z
    return ((-b + (b * b - 4 * a * c).sqrt()) / (2 * a) / 0.72).float()


# ---------------------------------------------------------------- patterns, made once

def _mips(m: torch.Tensor) -> torch.Tensor:
    """[C, n, n] -> [cells of all sizes, C]: the map, then each half as fine, down to 1 cell."""
    out, m = [], m[None]
    while True:
        out.append(m[0].permute(1, 2, 0).reshape(-1, m.shape[1]))
        if m.shape[-1] == 1:
            return torch.cat(out).contiguous()
        m = torch.nn.functional.avg_pool2d(m, 2)


def _ranks(x: torch.Tensor) -> torch.Tensor:
    """The same pattern with every value from 0 to 1 equally often."""
    out = torch.empty(x.numel())
    out[x.reshape(-1).argsort()] = (torch.arange(x.numel()) + 0.5) / x.numel()
    return out.reshape(x.shape)


def _cloud_map(n: int = CLOUD_N) -> torch.Tensor:
    g = torch.Generator().manual_seed(11)
    f = torch.fft.fftfreq(n, 1 / n)
    k = torch.hypot(f[:, None], f[None]).clamp_min(1e-6)
    s = torch.complex(torch.randn(n, n, generator=g), torch.randn(n, n, generator=g)) * k**-1.75 * (k > 1.5)
    return _mips(_ranks(torch.fft.ifft2(s).real)[None])


def _lace_map(n: int = LACE_N) -> torch.Tensor:
    """Threads round dark holes: the distance to the border between the cells of scattered points, three sizes on top of each other."""
    g = torch.Generator().manual_seed(4)
    y, x = torch.meshgrid((torch.arange(n) + 0.5) / n, (torch.arange(n) + 0.5) / n, indexing="ij")
    p = torch.stack([y, x], -1)
    p = p + 0.012 * torch.sin(2 * math.pi * p.flip(-1) * torch.tensor([3.0, 4.0]) + 1) + 0.006 * torch.sin(2 * math.pi * p.flip(-1) * 9)
    total = torch.zeros(n, n)
    for side, weight in ((6, 1.0), (16, 0.75), (39, 0.45)):                        # one point somewhere in each of side x side squares
        jitter = torch.rand(side, side, 2, generator=g)
        at = p * side
        home = at.floor()
        d = []
        for a in range(-2, 3):
            for b in range(-2, 3):
                q = home + torch.tensor([a, b])
                i = q.long() % side
                d.append((q + jitter[i[..., 0], i[..., 1]] - at).norm(dim=-1))
        near = torch.stack(d, -1).topk(2, largest=False).values
        total += weight * (near[..., 1] - near[..., 0]).clamp(max=1.1)
    return _mips(_ranks(total)[None])


class _Ripples:
    """A patch of short wind waves running along +x that repeats: slopes with a variance of 1 in all, and their square for what a
    coarser look loses. Spectrum k^-4, spread as cos^2 of half the angle, twice."""

    def __init__(self, device):
        n, g = RIPPLE_N, torch.Generator().manual_seed(7)
        f = torch.fft.fftfreq(n, 1 / n) * 2 * math.pi / RIPPLE_M
        kx, ky = torch.meshgrid(f, f, indexing="ij")
        k = torch.hypot(kx, ky).clamp_min(1e-6)
        length = 2 * math.pi / k
        band = ((length - RIPPLE_WAVES[0]) / 0.05).clamp(0, 1) * ((RIPPLE_WAVES[1] - length) / 0.6).clamp(0, 1)
        amp = k**-2 * (torch.cos(torch.atan2(ky, kx) / 2) ** 4 + 0.05) ** 0.5 * band
        amp = amp / ((amp * k) ** 2).sum().sqrt()                   # slopes: one half of |.|^2 stays in the real part ...
        s = torch.complex(torch.randn(n, n, generator=g), torch.randn(n, n, generator=g)) * amp * n * n      # ... of 2 per number
        self.w = (9.81 * k + 7.3e-5 * k**3).sqrt().to(device)
        self.sx, self.sy = (1j * kx * s).to(device), (1j * ky * s).to(device)
        now = torch.stack([torch.fft.ifft2(v).real for v in (1j * kx * s, 1j * ky * s)])                      # slopes looked up between the cells
        u = torch.rand(1, 1, 200_000, 2, generator=g) * 2 - 1
        self.spread = tuple(torch.nn.functional.grid_sample(now[None], u, align_corners=False)[0, :, 0].std(-1).tolist())

    def at(self, t: float) -> torch.Tensor:
        turn = torch.exp(-1j * self.w * t)
        sx, sy = torch.fft.ifft2(self.sx * turn).real, torch.fft.ifft2(self.sy * turn).real
        return _mips(torch.stack([sx, sy, sx**2 + sy**2]))


# ---------------------------------------------------------------- the kernel

@wp.func
def cell(m: wp.array(dtype=wp.vec3), n: int, level: int, u: float, v: float) -> wp.vec3:
    k = n >> level
    start = 4 * (n * n - k * k) // 3
    x = u * float(k) - 0.5
    y = v * float(k) - 0.5
    i = int(wp.floor(x))
    j = int(wp.floor(y))
    f = x - float(i)
    g = y - float(j)
    i0 = i & (k - 1)
    j0 = j & (k - 1)
    i1 = (i + 1) & (k - 1)
    j1 = (j + 1) & (k - 1)
    return (m[start + i0 * k + j0] * (1.0 - f) + m[start + i1 * k + j0] * f) * (1.0 - g) + (
        m[start + i0 * k + j1] * (1.0 - f) + m[start + i1 * k + j1] * f) * g


@wp.func
def seen(m: wp.array(dtype=wp.vec3), n: int, levels: int, u: float, v: float, width: float) -> wp.vec3:
    """The map at (u, v) [tiles], averaged over about `width` cells."""
    level = wp.clamp(wp.log2(wp.max(width, 1.0)), 0.0, float(levels) - 1.001)
    a = int(level)
    return wp.lerp(cell(m, n, a, u, v), cell(m, n, a + 1, u, v), level - float(a))


@wp.func
def cell1(m: wp.array(dtype=float), n: int, level: int, u: float, v: float) -> float:
    k = n >> level
    start = 4 * (n * n - k * k) // 3
    x = u * float(k) - 0.5
    y = v * float(k) - 0.5
    i = int(wp.floor(x))
    j = int(wp.floor(y))
    f = x - float(i)
    g = y - float(j)
    i0 = i & (k - 1)
    j0 = j & (k - 1)
    i1 = (i + 1) & (k - 1)
    j1 = (j + 1) & (k - 1)
    return (m[start + i0 * k + j0] * (1.0 - f) + m[start + i1 * k + j0] * f) * (1.0 - g) + (
        m[start + i0 * k + j1] * (1.0 - f) + m[start + i1 * k + j1] * f) * g


@wp.func
def seen1(m: wp.array(dtype=float), n: int, levels: int, u: float, v: float, width: float) -> float:
    level = wp.clamp(wp.log2(wp.max(width, 1.0)), 0.0, float(levels) - 1.001)
    a = int(level)
    return wp.lerp(cell1(m, n, a, u, v), cell1(m, n, a + 1, u, v), level - float(a))


@wp.struct
class Day:
    """How each boat's day looks, [N] each."""
    sun: wp.array(dtype=wp.vec3)                    # towards the sun
    sunlight: wp.array(dtype=wp.vec3)               # on a square metre facing it
    zenith: wp.array(dtype=wp.vec3)
    horizon: wp.array(dtype=wp.vec3)
    water: wp.array(dtype=wp.vec3)                  # light the water itself sends up, for a sky of brightness 1
    ambient: wp.array(dtype=wp.vec3)                # the sky's light on average
    cloud: wp.array(dtype=wp.vec3)                  # share, place of the pattern
    direct: wp.array(dtype=wp.vec3)                 # sunlight that comes through the haze, on a square metre facing it
    glare: wp.array(dtype=wp.vec3)                  # the same as the sea mirrors it: white when the sun is up, less what clouds hide
    haze: wp.array(dtype=wp.vec3)                   # light of hazy air, seen level and away from the sun
    glow: wp.array(dtype=wp.vec3)                   # and beside the sun, more
    air: wp.array(dtype=wp.vec4)                    # light lost per metre, depth of the haze overhead, metres to the horizon, how much brighter overhead
    drop: wp.array(dtype=wp.vec3)                   # light of falling drops
    drop_rate: wp.array(dtype=float)                # share of the squares of POCK that show a ring
    unexpose: wp.array(dtype=wp.vec3)               # 1 / exposure, for what Isaac has drawn


@wp.func
def sky(day: Day, e: int, d: wp.vec3, blur: float, pixel: float, clouds: wp.array(dtype=float)) -> wp.vec3:
    """Light from direction d, averaged over `blur` [rad]; pixel: the blur of one pixel."""
    up = wp.max(d[2], 0.0)
    c = wp.lerp(day.zenith[e], day.horizon[e], wp.exp(-4.5 * up) * 0.85 + 0.15 * (1.0 - up))
    b2 = blur * blur
    off = 1.0 - wp.dot(d, day.sun[e])
    share = day.cloud[e][0]
    clear = 1.0 - 0.9 * share * share
    glow = 0.022 * 0.12 / (0.12 + b2) * wp.exp(-off / (0.12 + b2)) + 0.05 * 0.006 / (0.006 + b2) * wp.exp(-off / (0.006 + b2))
    c = c + day.sunlight[e] * (glow * clear)
    if share > 0.0:
        flat = 1.0 / (up + 0.10)
        x = 0.055 * d[0] * flat + day.cloud[e][1]
        y = 0.055 * d[1] * flat + day.cloud[e][2]
        w = 0.055 * flat * (blur + pixel) * float(CLOUD_N)
        v = seen1(clouds, CLOUD_N, 10, x, y, w * wp.min(1.0 + flat * 0.3, 2.5))
        soft = 0.16 + 0.5 * wp.min(blur, 0.6)
        a = wp.smoothstep(1.0 - share - soft, 1.0 - share + soft, v + 0.16 * (share - 0.5)) * wp.smoothstep(0.0, 0.10, up)
        thick = wp.clamp((v - 1.0 + share) * 1.6, 0.0, 1.0)
        white = day.ambient[e] * (1.15 - 0.55 * thick) + day.sunlight[e] * ((0.075 - 0.055 * thick) * (1.0 + 1.5 * wp.exp(-off / 0.10)) * clear)
        c = wp.lerp(c, white, a * 0.92)
    return c


@wp.func
def air_light(day: Day, e: int, d: wp.vec3) -> wp.vec3:
    """Light of the hazy air in direction d: fog is a little brighter overhead than over the water, as in clips."""
    up = wp.max(d[2], 0.0)
    return day.haze[e] * (1.0 + day.air[e][3] * up / (up + 0.25)) + day.glow[e] * wp.exp(-4.5 * wp.sqrt(2.0 * wp.max(1.0 - wp.dot(d, day.sun[e]), 0.0)))


@wp.func
def heaven(day: Day, e: int, d: wp.vec3, blur: float, pixel: float, clouds: wp.array(dtype=float)) -> wp.vec3:
    """The sky as it is seen through the haze."""
    c = sky(day, e, d, blur, pixel, clouds)
    if day.air[e][1] <= 1.0e-4:
        return c
    t = wp.exp(-day.air[e][1] / wp.max(d[2], 0.01))
    return c * t + air_light(day, e, d) * (1.0 - t)


@wp.func
def from_afar(day: Day, e: int, c: wp.vec3, view: wp.vec3, way: float) -> wp.vec3:
    """Light c from a thing `way` metres off, and that of the air before it."""
    t = wp.exp(-day.air[e][0] * wp.min(way, day.air[e][2]))
    return c * t + air_light(day, e, view) * (1.0 - t)


@wp.func
def thing(rgb: wp.vec3ub, back: wp.array(dtype=float), day: Day, e: int, view: wp.vec3, way: float) -> wp.vec3:
    """Light of what Isaac has drawn there."""
    y = wp.vec3(back[int(rgb[0])], back[int(rgb[1])], back[int(rgb[2])])
    x = wp.vec3(1.2766397 * y[0] - 0.1869949 * y[1] - 0.0896448 * y[2], -0.1328698 * y[0] + 1.2413080 * y[1] - 0.1084383 * y[2],
                -0.0576959 * y[0] - 0.1682015 * y[1] + 1.2258974 * y[2])
    return from_afar(day, e, wp.cw_mul(x, day.unexpose[e]), view, way)


@wp.func
def film(x: wp.vec3) -> wp.vec3:
    """Light to picture: a soft shoulder, colours paler where it is bright, and the screen's curve."""
    y = wp.vec3(0.80 * x[0] + 0.13 * x[1] + 0.07 * x[2], 0.09 * x[0] + 0.83 * x[1] + 0.08 * x[2], 0.05 * x[0] + 0.12 * x[1] + 0.83 * x[2])
    z = wp.vec3(0.0, 0.0, 0.0)
    for c in range(3):
        v = wp.max(y[c], 0.0) * 0.72
        z[c] = wp.pow(wp.clamp(v * (2.51 * v + 0.03) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0), 0.4545)
    return z


@wp.func
def stored(x: wp.vec3) -> wp.vec3h:
    return wp.vec3h(wp.float16(wp.min(x[0], 30000.0)), wp.float16(wp.min(x[1], 30000.0)), wp.float16(wp.min(x[2], 30000.0)))


@wp.kernel
def paint(
    rgb: wp.array(dtype=wp.vec3ub, ndim=3),
    depth: wp.array(dtype=float, ndim=3),
    eye: wp.array(dtype=float),                     # [N] height of the camera over still water
    ahead: wp.array(dtype=wp.vec3), left: wp.array(dtype=wp.vec3), up: wp.array(dtype=wp.vec3),      # left, up: one pixel
    middle: wp.vec2,                                # of the picture [pixels]
    waves: wp.array(dtype=wp.vec4, ndim=2),         # [N, K] strongest first: k cos, k sin, amplitude, phase at the camera
    turns: wp.array(dtype=wp.vec4, ndim=2),         # [N, K] cos, sin of what the phase was 0.6 s and 1.3 s ago, less today's
    bounds: wp.array(dtype=wp.vec4),                # [N] highest crest, steepness for the steps, standard deviation of the height, of the weaker waves x 3
    rough: wp.array(dtype=wp.vec4),                 # [N] ripples (standard deviation of slope), rest (variance), foam threshold, span [g]
    tile: wp.array(dtype=wp.vec4),                  # [N] cos, sin of the ripples' way, place of the camera on their tile
    lace_at: wp.array(dtype=wp.vec2),               # [N] place of the camera on the foam's tile
    day: Day,
    back: wp.array(dtype=float),                    # unfilm
    drops: wp.array(dtype=float, ndim=3), raining: bool, now: float,                                 # share of the pixel behind falling drops
    facets: wp.vec2,                                # standard deviation of the ripples' slopes between the cells
    ripples: wp.array(dtype=wp.vec3), lace: wp.array(dtype=float), clouds: wp.array(dtype=float),
    march: int, steps: int,
    out: wp.array(dtype=wp.vec3h, ndim=3),
    out_depth: wp.array(dtype=float, ndim=3),
):
    e, i, j = wp.tid()
    far = depth[e, i, j]
    d = ahead[e] + left[e] * (middle[0] - float(j) - 0.5) + up[e] * (middle[1] - float(i) - 0.5)
    oz = eye[e]
    pixel = wp.length(up[e])                        # height of a pixel at 1 m
    top = bounds[e][0]
    steep = bounds[e][1]
    flat = wp.sqrt(d[0] * d[0] + d[1] * d[1])
    size = wp.length(d)
    view = d / size
    wet = float(0.0)
    if raining:
        wet = drops[e, i, j]
    lift = d[2] / pixel                             # pixels above the horizon
    down = -d[2]
    hit = bool(False)
    s = float(0.0)
    if oz > top:
        if down > 0.0:
            s = (oz - top) / down
    reach = wp.max(bounds[e][2] / pixel, 32.0)      # beyond it waves are lower than a pixel or so: a plane
    if s > far:                                     # an object before the first crest
        out[e, i, j] = stored(wp.lerp(thing(rgb[e, i, j], back, day, e, view, far * size), day.drop[e], wet))
        out_depth[e, i, j] = far
        return

    # ---- 1. where the ray meets the sea
    count = waves.shape[1]
    if s < reach and (down > 0.0 or oz < top):
        pace = wp.max(steep * flat + down, 0.02)    # the most the ray and the water can close in a step of 1
        h0 = float(0.0)
        s0 = float(0.0)
        for n in range(steps):
            x = s * d[0]
            y = s * d[1]
            h = oz - s * down
            for c in range(march):
                w = waves[e, c]
                h -= w[2] * wp.sin(w[0] * x + w[1] * y + w[3])
            if h < bounds[e][3]:                    # close: the weaker waves count too
                for c in range(march, count):
                    w = waves[e, c]
                    h -= w[2] * wp.sin(w[0] * x + w[1] * y + w[3])
                if wp.abs(h) < 0.06 * pixel * s + 0.004:
                    hit = True
                    break
            if h > 0.0 and s >= far:                # still over the water behind the object
                out[e, i, j] = stored(wp.lerp(thing(rgb[e, i, j], back, day, e, view, far * size), day.drop[e], wet))
                out_depth[e, i, j] = far
                return
            rate = pace
            if n > 0:                               # as the last step closed, with room for a crest; at most twice as far
                rate = wp.clamp(1.7 * (h0 - h) / (s - s0), 0.5 * pace, pace)
            h0 = h
            s0 = s
            s = wp.max(s + h / rate, 0.0)
            if s > reach:
                break
        if s <= reach and down > 0.0:
            hit = True
    share = float(1.0)                              # of sea in this pixel; the rest is sky
    if not hit:
        share = wp.clamp(0.5 - lift, 0.0, 1.0)
        if share > 0.0:
            s = wp.max(oz / wp.max(down, 0.25 * pixel), wp.min(s, reach))
            if oz <= 0.0:
                share = 0.0
    colour = wp.vec3(0.0, 0.0, 0.0)
    if share < 1.0:
        if far < 1.0e6:
            out[e, i, j] = stored(wp.lerp(thing(rgb[e, i, j], back, day, e, view, far * size), day.drop[e], wet))
            out_depth[e, i, j] = far
            return
        colour = heaven(day, e, view, 0.0, pixel, clouds)
        gap = 1.0 - wp.dot(view, day.sun[e])
        if day.air[e][1] <= 1.0e-4:                 # in haze the glow is in the light of the air
            colour = colour + day.glow[e] * wp.exp(-4.5 * wp.sqrt(2.0 * gap))
        disc = 0.000016 + 0.25 * pixel * pixel      # the sun itself, with all its light, no smaller than a pixel
        if gap < 12.0 * disc or gap < 0.004:        # and a soft edge, some degrees wide
            colour = colour + day.glare[e] * (wp.exp(-gap / disc) / (6.2832 * disc) + 2.4 * wp.exp(-gap / 0.0004))
        if share <= 0.0:
            out[e, i, j] = stored(wp.lerp(colour, day.drop[e], wet))
            out_depth[e, i, j] = far
            return

    # ---- 2. the slope there, averaged over the pixel's patch of water
    x = s * d[0]
    y = s * d[1]
    vx = view[0]
    vy = view[1]
    run = wp.max(wp.sqrt(vx * vx + vy * vy), 1.0e-4)
    ax = vx / run                                   # away from the eye
    ay = vy / run
    all_slopes = wp.sqrt(0.5 * (steep * steep / 2.0 + rough[e][0] * rough[e][0] + rough[e][1]))
    wide = 0.42 * pixel * s                         # standard deviation of the patch across ...
    long = wide * size / wp.max(-view[2], 0.35 * all_slopes)                                                  # ... and along
    eta = float(0.0)
    sx = float(0.0)
    sy = float(0.0)
    lost = float(0.0)
    fall = float(0.0)
    fall1 = float(0.0)
    fall2 = float(0.0)
    for c in range(count):
        w = waves[e, c]
        kk = w[0] * w[0] + w[1] * w[1]
        along = w[0] * ax + w[1] * ay
        q = 0.5 * (along * along * long * long + (kk - along * along) * wide * wide)
        power = w[2] * w[2] * kk
        if q > 6.0:
            lost += 0.5 * power
            continue
        psi = w[0] * x + w[1] * y + w[3]
        sn = wp.sin(psi)
        cs = wp.cos(psi)
        eta += w[2] * sn
        keep = 1.0 / (1.0 + q * (1.0 + q * (0.5 + q * 0.1667)))
        g = w[2] * cs * keep
        sx += g * w[0]
        sy += g * w[1]
        lost += 0.5 * power * (1.0 - keep * keep)
        a = wp.sqrt(power) * keep                   # its acceleration in g: omega^2 = g k
        ago = turns[e, c]
        fall += a * sn
        fall1 += a * (sn * ago[0] + cs * ago[1])
        fall2 += a * (sn * ago[2] + cs * ago[3])
    if s >= far:                                    # an object in front of the water
        out[e, i, j] = stored(wp.lerp(thing(rgb[e, i, j], back, day, e, view, far * size), day.drop[e], wet))
        out_depth[e, i, j] = far
        return
    r = tile[e]
    u = (x * r[0] + y * r[1]) / RIPPLE_M + r[2]
    v = (y * r[0] - x * r[1]) / RIPPLE_M + r[3]
    flatter = wide * size / wp.max(-view[2] + run * (sx * ax + sy * ay), 0.12 * all_slopes)                  # the patch on this wave's own slope
    blur = 1.6 * wide * wp.pow(wp.min(flatter / wide, 40.0), 0.8)                                            # nearer its length than its width: crests stay whole
    m = seen(ripples, RIPPLE_N, 10, u, v, blur * float(RIPPLE_N) / RIPPLE_M)
    amp = rough[e][0]
    sx += amp * (m[0] * r[0] - m[1] * r[1])
    sy += amp * (m[0] * r[1] + m[1] * r[0])
    lost += amp * amp * wp.max(m[2] - m[0] * m[0] - m[1] * m[1], 0.0) + rough[e][1]
    fine = 0.6 * amp                                # the same tile again, 5 times smaller and turned the other way
    if wide < 0.06:
        m = seen(ripples, RIPPLE_N, 10, 5.0 * u + 2.0 * v, 5.0 * v - 2.0 * u, 5.4 * blur * float(RIPPLE_N) / RIPPLE_M)
        sx += fine * (m[0] * r[0] - m[1] * r[1])
        sy += fine * (m[0] * r[1] + m[1] * r[0])
        lost += fine * fine * wp.max(m[2] - m[0] * m[0] - m[1] * m[1], 0.0)
    else:
        lost += fine * fine

    if raining and wide < 0.006:                    # rings of rain drops, close by: one in each square of POCK that is hit in this turn
        gu = u * RIPPLE_M / POCK
        gv = v * RIPPLE_M / POCK
        dice = wp.rand_init(17 + e, int(wp.floor(gu)) * 5419 + int(wp.floor(gv)))
        age = wp.randf(dice) + now / 0.25
        dice = wp.rand_init(int(age), int(wp.floor(gu)) * 7919 + int(wp.floor(gv)))
        age -= wp.floor(age)
        if wp.randf(dice) < day.drop_rate[e]:
            px = (gu - wp.floor(gu) - 0.3 - 0.4 * wp.randf(dice)) * POCK
            py = (gv - wp.floor(gv) - 0.3 - 0.4 * wp.randf(dice)) * POCK
            away = wp.max(wp.sqrt(px * px + py * py), 1.0e-4)
            band = (away - 0.35 * POCK * age) / 0.004
            push = 0.8 * (1.0 - age) * band * wp.exp(-band * band) / away
            sx += push * (px * r[0] - py * r[1])
            sy += push * (px * r[1] + py * r[0])

    # ---- 3. light
    sigma = wp.sqrt(0.5 * lost)
    tilt = -view[2] / run + sx * ax + sy * ay       # how far the mean slope faces the eye
    nu = wp.max(tilt / sigma, -3.0)
    phi = 0.3989 * wp.exp(-0.5 * nu * nu)
    part = 1.0 / (1.0 + wp.exp(-1.6 * nu - 0.07 * nu * nu * nu))                                             # share of slopes that do
    area = nu * part + phi
    bias = wp.min(sigma * part / wp.max(area, 1.0e-3), 3.0 * sigma)
    nx = -(sx + bias * ax)
    ny = -(sy + bias * ay)
    normal = wp.normalize(wp.vec3(nx, ny, 1.0))
    look = wp.clamp(-wp.dot(normal, view), 0.03, 1.0)
    mirror = 1.0 - look
    mirror = 0.02 + 0.98 * mirror * mirror * mirror * mirror * mirror
    bounce = view + normal * (2.0 * look)
    bounce = wp.normalize(wp.vec3(bounce[0], bounce[1], wp.abs(bounce[2]) + 0.01))
    sun = day.sun[e]
    light = day.direct[e]
    high = wp.clamp(0.5 + eta / (4.0 * bounds[e][2] + 0.02), 0.0, 1.0)                                       # crests let light through
    body = wp.cw_mul(day.water[e], day.ambient[e] + light * (0.16 * sun[2])) * (0.75 + 0.5 * high * high)
    sea = heaven(day, e, bounce, 1.6 * sigma, 0.0, clouds) * mirror + body * (1.0 - mirror)
    half = wp.normalize(sun - view)
    if half[2] > 0.05:
        spread = lost + 0.0008
        graze = 1.0 + wp.dot(half, view)
        f = 0.02 + 0.98 * graze * graze * graze * graze * graze
        h2 = half[2] * half[2]
        strong = 0.7 * f / (3.1416 * 4.0 * h2 * h2 * wp.max(run * sigma * area, 0.02))
        ex = -half[0] / half[2] - sx
        ey = -half[1] / half[2] - sy
        mean = strong * wp.exp(-(ex * ex + ey * ey) / spread) / spread                                       # share of the slopes that point at the sun
        # a spark: the slope of one facet in the pixel's patch, from ripples finer than those counted above ...
        near = 1.0 - wp.smoothstep(0.004, 0.02, wide)
        m = cell(ripples, RIPPLE_N, 0, 5.0 * u + 2.0 * v, 5.0 * v - 2.0 * u) * wp.sqrt(1.0 - near)
        if near > 0.0:
            m += cell(ripples, RIPPLE_N, 0, 13.0 * u - 3.0 * v, 13.0 * v + 3.0 * u) * wp.sqrt(near)
        few = wp.sqrt(0.5 * spread * (1.0 - SHARP))
        zx = few * m[0] / facets[0]
        zy = few * m[1] / facets[1]
        ex -= zx * r[0] - zy * r[1]
        ey -= zx * r[1] + zy * r[0]
        rest = SHARP * spread                       # ... and what is left to it: the same mean, in fewer places
        single = wp.min(wp.pow(FINE / pixel, SMOOTH), 1.0)                                                    # large pixels see many, bright and dark waves too:
        glint = wp.lerp(mean, strong * wp.exp(-(ex * ex + ey * ey) / rest) / rest, single)
        sea = sea + day.glare[e] * (glint / (1.0 + 3.0 * (1.0 + EVEN * (1.0 - single)) * mean))              # in all as bright as a camera shows the path as a whole

    # ---- 4. foam
    limit = rough[e][2]
    amount = wp.max(wp.clamp((fall - limit) / rough[e][3], 0.0, 1.0), wp.max(
        0.62 * wp.clamp((fall1 - limit) / rough[e][3], 0.0, 1.0), 0.36 * wp.clamp((fall2 - limit) / rough[e][3], 0.0, 1.0)))
    if amount > 0.0:
        cells = 2.4 * wide * float(LACE_N) / LACE_M
        close = pixel < 3.0 * FINE and cells < CLOSE
        if close:                                    # the pattern is finer than the search for the surface: one step closer to it, or seams show
            miss = wp.clamp((oz + s * d[2] - eta) / wp.max(down + sx * d[0] + sy * d[1], 0.3 * down + 0.02), -0.05, 0.05)
            x += miss * d[0]
            y += miss * d[1]
            u += miss * (d[0] * r[0] + d[1] * r[1]) / RIPPLE_M
            v += miss * (d[1] * r[0] - d[0] * r[1]) / RIPPLE_M
        worn = seen1(lace, LACE_N, 10, x / LACE_M + lace_at[e][0], y / LACE_M + lace_at[e][1], cells * 1.5)
        soft = 0.12 + 0.05 * wp.min(cells, 8.0)
        white = wp.smoothstep(-soft, soft, amount - worn)
        pale = 0.78
        if close:
            by = 1.0 - wp.smoothstep(0.25 * CLOSE, CLOSE, cells)
            streak = seen1(lace, LACE_N, 10, 7.0 * u, 18.0 * v, cells * 27.0 * LACE_M / RIPPLE_M)            # u: down the wind; whole numbers, for u and v jump by 1
            froth = seen1(lace, LACE_N, 10, 38.0 * u + 0.37, 50.0 * v + 0.11, cells * 75.0 * LACE_M / RIPPLE_M)
            thick = amount - worn - 0.45 * (streak - 0.4) - 0.3 * (froth - 0.4)
            white = wp.lerp(white, 1.0 - wp.exp(-5.0 * wp.max(thick + 0.08, 0.0)), by)
            pale -= 0.2 * by * froth
        white *= wp.min(1.0, 0.35 + amount)
        lit = wp.max(sun[2] - 0.5 * (sx * sun[0] + sy * sun[1]), 0.1)
        sea = wp.lerp(sea, (day.ambient[e] + light * (lit * 0.3183)) * pale, white)
    sea = from_afar(day, e, sea, view, s * size)
    if share < 1.0:
        sea = wp.lerp(colour, sea, share)
    out[e, i, j] = stored(wp.lerp(sea, day.drop[e], wet))
    if share < 0.5:
        s = far
    out_depth[e, i, j] = s


@wp.kernel
def shrink(light: wp.array(dtype=wp.vec3h, ndim=3), c: int, thing: wp.array(dtype=bool, ndim=3), bright: wp.array(dtype=float),
           out: wp.array(dtype=wp.vec3, ndim=3), glare: wp.array(dtype=float)):
    """Means over squares of c x c pixels, those at the edges cut; glare: light over `bright` on sea and sky, at most MOST in a pixel, mean of the picture."""
    e, i, j = wp.tid()
    total = wp.vec3(0.0, 0.0, 0.0)
    n = float(0.0)
    over = float(0.0)
    for a in range(i * c, wp.min((i + 1) * c, light.shape[1])):
        for b in range(j * c, wp.min((j + 1) * c, light.shape[2])):
            x = light[e, a, b]
            total += wp.vec3(float(x[0]), float(x[1]), float(x[2]))
            n += 1.0
            if not thing[e, a, b]:
                over += wp.clamp((float(x[0]) + float(x[1]) + float(x[2])) / 3.0 - bright[e], 0.0, MOST)
    out[e, i, j] = total / n
    wp.atomic_add(glare, e, over / float(light.shape[1] * light.shape[2]))


@wp.kernel
def make_picture(light: wp.array(dtype=wp.vec3h, ndim=3), expose: wp.array(dtype=wp.vec3), glow: wp.array(dtype=wp.vec3, ndim=3), c: int, stray: float,
                 out: wp.array(dtype=wp.vec3ub, ndim=3)):
    """The last stage: exposure, light astray in the lens, film, 0-255."""
    e, i, j = wp.tid()
    h = light[e, i, j]
    x = wp.vec3(float(h[0]), float(h[1]), float(h[2]))
    if stray > 0.0:
        y = wp.clamp((float(i) + 0.5) / float(c) - 0.5, 0.0, float(glow.shape[1]) - 1.001)
        z = wp.clamp((float(j) + 0.5) / float(c) - 0.5, 0.0, float(glow.shape[2]) - 1.001)
        a = int(y)
        b = int(z)
        x = wp.lerp(x, wp.lerp(wp.lerp(glow[e, a, b], glow[e, a + 1, b], y - float(a)), wp.lerp(glow[e, a, b + 1], glow[e, a + 1, b + 1], y - float(a)),
                               z - float(b)), stray)
    p = film(wp.cw_mul(x, expose[e])) * 255.0
    out[e, i, j] = wp.vec3ub(wp.uint8(p[0] + 0.5), wp.uint8(p[1] + 0.5), wp.uint8(p[2] + 0.5))


# ---------------------------------------------------------------- for the caller

def dark_floor(scene) -> None:
    """Make the blue floor under the sea dark and grey, in a scene's settings, before the env is made. Isaac mixes the floor into the
    outline of every object; blue, it leaves a bright rim round the hull that no real camera shows."""
    scene.backdrop.spawn.visual_material.diffuse_color = FLOOR


def _arr(x: torch.Tensor, dtype=wp.float32):
    return wp.from_torch(x.float().contiguous(), dtype=dtype)


class FastWater:
    def __init__(self, num_envs: int, cfg: FastWaterCfg | None = None, device="cpu", seed: int = 0):
        wp.init()
        self.cfg, self.num_envs, self.device = cfg or FastWaterCfg(), num_envs, torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())           # Warp wants the number
        self._gen = torch.Generator().manual_seed(seed)
        self._ripples = _Ripples(self.device)
        self._lace, self._clouds = _lace_map()[:, 0].to(self.device), _cloud_map()[:, 0].to(self.device)
        self._back, self._facets = unfilm().to(self.device), wp.vec2(*self._ripples.spread)
        self.look = torch.zeros(num_envs, 14, device=self.device)
        self.sight, self.rain = torch.full((num_envs,), CLEAR, device=self.device), torch.zeros(num_envs, device=self.device)        # [km], [mm/h]: set them
        self.reset()

    def reset(self, ids=None) -> None:
        """New looks for these boats (None: all)."""
        ids = torch.arange(self.num_envs) if ids is None else torch.as_tensor(ids).reshape(-1).cpu()
        c, n = self.cfg, ids.numel()
        rows = [_uniform(r, n, self._gen) for r in (c.sun_height, c.sun_from, c.clouds, c.light, c.warmth, c.depth_tone, c.murk,
                                                    c.roughness, c.foam)] + [torch.rand(n, generator=self._gen) for _ in range(5)]
        self.look[ids.to(self.device)] = torch.stack(rows, -1).to(self.device)

    def rows(self, ids) -> "FastWater":
        """The same water for some of the boats only."""
        out = object.__new__(FastWater)
        out.__dict__.update(self.__dict__)
        out.look, out.sight, out.rain = self.look[ids].clone(), self.sight[ids].clone(), self.rain[ids].clone()
        out.num_envs = out.look.shape[0]
        return out

    def expose(self) -> torch.Tensor:
        """[N, 3] what the camera makes of light, by the boat's own numbers."""
        return self.look[:, 3:4] * (1 + self.look[:, 4:5] * torch.tensor([1.0, 0.0, -1.0], device=self.device))

    def _day(self, eye=None) -> Day:
        """Colours of the light from the height of the sun, the clouds and the boat's own numbers (by eye)."""
        L = self.look
        rgb = lambda *v: torch.tensor(v, device=self.device)
        sun, sunlight, zenith, horizon, ambient = light_of(L[:, 0], L[:, 1], L[:, 2])
        water = (rgb(0.008, 0.030, 0.050) * (1 - L[:, 5:6]) + rgb(0.022, 0.060, 0.052) * L[:, 5:6]) * L[:, 6:7]
        over, shine = through_haze(self.sight, self.rain).clamp_min(0), direct_share(L[:, 0], self.sight, self.rain)[:, None]
        strong = (sunlight * rgb(0.21, 0.72, 0.07)).sum(-1, keepdim=True)
        up = ((L[:, :1] - 2) / 5).clamp(0, 1)
        white = torch.lerp(sunlight, strong * rgb(1.03, 1.0, 0.94), up * up * (3 - 2 * up))      # orange only just over the horizon, as in photos
        open_ = 1 - L[:, 2:3]
        ambient = ambient + 0.6 * (1 - shine) * sunlight * sun[:, 2:] / math.pi                  # what the haze takes comes from all around
        grey = (horizon * rgb(0.21, 0.72, 0.07)).sum(-1, keepdim=True) * rgb(0.99, 1.0, 1.01)
        haze = torch.lerp(horizon, grey, 1 - torch.exp(-2 * over[:, None]))
        glow = GLOW / 7 * white * open_ * shine ** 0.25                                          # light bent a little stays near the sun
        eye = torch.full_like(over, 1.6) if eye is None else eye
        air = torch.stack([extinction(self.sight, self.rain), over, _horizon(eye), 0.4 * (1 - torch.exp(-over))], -1)
        d = Day()
        d.direct, d.glare, d.haze, d.glow = (_arr(v, wp.vec3) for v in (sunlight * shine, white * shine * open_, haze, glow))
        d.air, d.drop, d.unexpose = _arr(air, wp.vec4), _arr(ambient, wp.vec3), _arr(1 / self.expose(), wp.vec3)
        d.sun, d.sunlight, d.zenith, d.horizon = (_arr(v, wp.vec3) for v in (sun, sunlight, zenith, horizon))
        d.water, d.ambient = _arr(water, wp.vec3), _arr(ambient, wp.vec3)
        size, fall, many = rain_drops(self.rain)                                                 # drops over 1 mm on each square in a quarter of a second
        d.drop_rate = _arr(-torch.expm1(-(many * fall)[:, size > 1e-3].sum(-1) * POCK ** 2 * 0.25))
        d.cloud = _arr(L[:, [2, 9, 10]], wp.vec3)
        return d

    def _sea(self, sea, pos, t: float):
        """Everything the kernel needs of the waves, strongest first, with the phases taken in double precision at the camera."""
        n, dev = self.num_envs, self.device
        w = getattr(sea, "waves", None)
        if w is None:                                       # flat water: one wave of no height
            amp = torch.zeros(n, 1, device=dev)
            k, omega, phase, cd, sd = amp + 1, amp + 1, amp, amp + 1, amp
            rough, limit = torch.full((n,), 3e-3, device=dev), torch.full((n,), 9.0, device=dev)
            way = torch.zeros(n, device=dev)
        else:
            order = w.amp.argsort(-1, descending=True)
            amp, k, omega, phase, cd, sd = (v.gather(1, order) for v in (w.amp, w.k, w.omega, w.phase, w.cos_dir, w.sin_dir))
            rough, limit = water_look(w)
            rough, limit, way = rough**4, limit.clamp_min(0.05), w.heading.float()
        x, y = pos[:, :1].double(), pos[:, 1:2].double()
        at = torch.remainder(k.double() * (cd.double() * x + sd.double() * y) - omega.double() * t + phase.double(), 2 * math.pi).float()
        ago = [torch.stack([torch.cos(omega * v), torch.sin(omega * v)], -1) for v in (0.6, 1.3)]
        m = min(MARCH, amp.shape[1])
        slopes = (amp * k) ** 2 / 2
        dev_height = (amp**2 / 2).sum(-1).sqrt()
        top = torch.minimum(amp.sum(-1), 3.6 * dev_height) + 0.01
        weak = 3 * (amp[:, m:] ** 2 / 2).sum(-1).sqrt() + 0.02
        steep = 2.0 * slopes[:, :m].sum(-1).sqrt() + 0.01
        left = rough * self.look[:, 7]                      # slope variance no simulated wave carries: part ripples, part roughness
        calm = torch.exp(-self.rain / 40)                   # rain beats the ripples down and puts rings of its own there, too small to be seen: by eye
        span = 0.35 * limit.clamp(max=2.0) + 0.03
        waves = torch.stack([k * cd, k * sd, amp, at], -1)
        rough4 = torch.stack([(0.5 * left * calm).sqrt(), 0.32 * left + 0.0008 * self.rain, limit * (1.6 - 0.6 * self.look[:, 8]), span], -1)
        c, s = torch.cos(way).double(), torch.sin(way).double()
        x, y = x[:, 0], y[:, 0]
        tile = torch.stack([c, s, torch.remainder((x * c + y * s) / RIPPLE_M + self.look[:, 11], 1),
                            torch.remainder((y * c - x * s) / RIPPLE_M + self.look[:, 12], 1)], -1)
        lace = torch.stack([torch.remainder(x / LACE_M + self.look[:, 13], 1), torch.remainder(y / LACE_M + self.look[:, 11], 1)], -1)
        return (_arr(waves, wp.vec4), _arr(torch.cat(ago, -1), wp.vec4), _arr(torch.stack([top, steep, dev_height, weak], -1), wp.vec4),
                _arr(rough4, wp.vec4), _arr(tile, wp.vec4), _arr(lace, wp.vec2), m)

    def draw(self, rgb: torch.Tensor, depth: torch.Tensor, pos: torch.Tensor, quat: torch.Tensor, K, sea, t: float):
        """(rgb [N, H, W, 3] uint8, depth like `depth`) with sea and sky in them. See the top of the file."""
        light, far = self.light(rgb, depth, pos, quat, K, sea, t)
        return self.develop(light), far

    def light(self, rgb: torch.Tensor, depth: torch.Tensor, pos: torch.Tensor, quat: torch.Tensor, K, sea, t: float, drops=None):
        """The same as light [N, H, W, 3] in half floats. drops [N, H, W]: share of each pixel that falling rain covers."""
        n, h, w = rgb.shape[:3]
        if n != self.num_envs:
            raise ValueError(f"{n} pictures for {self.num_envs} boats")
        with self._stream():
            K = torch.as_tensor(K).float().cpu()
            x, y, z, r = quat.float().unbind(-1)
            ahead = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + r * z), 2 * (x * z - r * y)], -1)
            left = torch.stack([2 * (x * y - r * z), 1 - 2 * (x * x + z * z), 2 * (y * z + r * x)], -1)
            up = torch.linalg.cross(ahead, left)
            waves, turns, bounds, rough, tile, lace_at, march = self._sea(sea, pos, float(t))
            out = torch.empty((n, h, w, 3), dtype=torch.float16, device=self.device)
            far = torch.empty((n, h, w), device=self.device)
            wp.launch(paint, dim=(n, h, w), device=wp.device_from_torch(self.device), inputs=[
                wp.from_torch(rgb[..., :3].contiguous(), dtype=wp.vec3ub), wp.from_torch(depth.reshape(n, h, w).float().contiguous()),
                _arr(pos[:, 2]), _arr(ahead, wp.vec3), _arr(left / K[0, 0], wp.vec3), _arr(up / K[1, 1], wp.vec3),
                wp.vec2(float(K[0, 2]), float(K[1, 2])), waves, turns, bounds, rough, tile, lace_at, self._day(pos[:, 2]), wp.from_torch(self._back),
                wp.from_torch(far if drops is None else drops.float().contiguous()), drops is not None, float(t) % 1000.0, self._facets,
                wp.from_torch(self._ripples.at(float(t)), dtype=wp.vec3), wp.from_torch(self._lace), wp.from_torch(self._clouds),
                march, STEPS, wp.from_torch(out, dtype=wp.vec3h), wp.from_torch(far)])
        return out, far.reshape(depth.shape)

    def sun(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The way to the sun [N, 3] and its light as glare [N, 3], through haze, rain and clouds."""
        d = self._day()
        return wp.to_torch(d.sun), wp.to_torch(d.glare)

    def hazed(self, far: torch.Tensor, eye: torch.Tensor, K) -> torch.Tensor:
        """[N, H, W] the share of the light that the air takes on the way from what is `far` [N, H, W] along the lens axis; 0 for the sky, whose
        haze has no one distance. eye [N]: height of the camera."""
        h, w = far.shape[1:]
        y, x = torch.meshgrid((torch.arange(h) + 0.5 - float(K[1, 2])) / float(K[1, 1]), (torch.arange(w) + 0.5 - float(K[0, 2])) / float(K[0, 0]), indexing="ij")
        way = torch.minimum(far * (1 + x * x + y * y).sqrt().to(far), _horizon(eye)[:, None, None])
        return torch.where(torch.isfinite(far), -torch.expm1(-extinction(self.sight, self.rain)[:, None, None] * way), 0.0)

    def small(self, light: torch.Tensor, thing: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[N, rows, about GRID, 3] the light in large squares, with all of the sun in it; [N] how much glare is in the picture: light that neither sky
        nor foam has. thing [N, H, W]: where Isaac has drawn something: a white deck in the sun is no glare."""
        n, h, w = light.shape[:3]
        c = max(1, w // GRID)
        out, glare = torch.empty((n, -(-h // c), -(-w // c), 3), device=self.device), torch.zeros(n, device=self.device)
        sun, sunlight, _, _, ambient = light_of(self.look[:, 0], self.look[:, 1], self.look[:, 2])
        lit = direct_share(self.look[:, 0], self.sight, self.rain) * (sun[:, 2] + 0.25).clamp(max=1.0)
        bright = (0.1 + 0.82 * (ambient + sunlight * lit[:, None] / math.pi).mean(-1)).clamp_min(GLARING)                 # just over foam in this sun
        with self._stream():
            wp.launch(shrink, dim=out.shape[:3], device=wp.device_from_torch(self.device),
                      inputs=[wp.from_torch(light.contiguous(), dtype=wp.vec3h), c, wp.from_torch(thing.contiguous()), _arr(bright), wp.from_torch(out, dtype=wp.vec3), wp.from_torch(glare)])
        return out, glare

    def develop(self, light: torch.Tensor, gain=None, glow=None, stray: float = 0.0) -> torch.Tensor:
        """The picture [N, H, W, 3] uint8 a camera makes of light. gain [N]: of its meter; glow: `small`, blurred, of which the lens spreads the
        share `stray` over the picture."""
        out = torch.empty(light.shape, dtype=torch.uint8, device=self.device)
        expose = self.expose() if gain is None else self.expose() * gain[:, None]
        some = glow is not None and stray > 0
        with self._stream():
            wp.launch(make_picture, dim=light.shape[:3], device=wp.device_from_torch(self.device), inputs=[
                wp.from_torch(light.contiguous(), dtype=wp.vec3h), _arr(expose, wp.vec3), _arr(glow if some else light.new_zeros(1, 1, 1, 3), wp.vec3),
                max(1, light.shape[2] // GRID), float(stray) if some else 0.0, wp.from_torch(out, dtype=wp.vec3ub)])
        return out

    def _stream(self):
        return wp.ScopedStream(wp.stream_from_torch(self.device) if self.device.type == "cuda" else None)
