"""Spray in a camera's picture: the cloud of interference.py in front of it, and the water that lands on its lens.

    view = through_spray(rgb, depth, pos, quat, K, cloud, vel)                      # spray in the air only
    glass = LensWater(num_boats, K, (width, height))                                # water on the lens: one state per boat
    glass.step(cloud, pos, quat, vel, dt, wind)                                     # after every cloud.step
    view = through_spray(rgb, depth, pos, quat, K, cloud, vel, glass=glass)
    view.rgb                the degraded pictures; the clean ones stay with the caller
    view.lost, view.wet     the truth per pixel: share of light the spray took, share of it that came through water on the lens

Pictures as Isaac Lab's camera gives them: rgb [N, H, W, 3] 0-255, distance_to_image_plane [N, H, W, (1)] in metres (inf: sky), K the
intrinsic matrix [3, 3] (or [N, 3, 3]; one lens for all boats). pos [N, 3] and quat [N, 4] (x, y, z, w; x forward, z up) of the camera
in the frame of cloud.pos: subtract the env origins first. vel: the camera's velocity [m/s]. A picture without spray comes back bit for bit.

Light lost. The same puffs and the same optical depth as the lidar (interference_beams.py): cloud.depth() x chord / diameter, only in front of
the surface. The lidar takes a puff as an even ball, and so does this with lumps=0 and grain=False, pixel by pixel. By default the spray is
uneven, and one puff still hides as much of the picture as the even ball, whatever its depth, though not in the same pixels (measured:
within 6 % for depths 0.5 to 144, far, near and around the camera; 11 % less when a wall cuts off all but the front of a thick puff):
  lumps     a puff is drawn as a flat pattern facing the camera, CLUMPS parts with uneven shares and ragged edges, reaching ACROSS radii
            out. Uneven water hides less than even water, and a ragged edge reaches further the more water there is; so a table gives each
            depth D the depth T(D) at which the pattern hides what the even ball hides at D (_pattern). Under 2 radii from the camera it
            goes over into the even ball (CLOSE).
  grain     a pixel holds m = depth x its area / (pi d^2 / 2) drops of diameter d, so its depth scatters by 1 / sqrt(m) (lognormal), in
            cells stretched along the path of the drops, raised so that the mean light lost stays (_even_out). The light of the drops
            scatters as well, by GLINT / sqrt(drops seen).
  near      from NEAR[0] to NEAR[-1] metres drops are drawn one by one, up to EACH in every range of distances; the rest of them stay
            in the smooth part, so on average nothing is added. Each is a line as long as its way during `exposure`, blurred by the pupil,
            and wider where it would take more than 0.9 of a pixel's light.
Light given back. Water drops only scatter: light seen in the spray came in from somewhere, and followed backwards it leaves again, through
spray of depth x in proportion to 1 / (1 + 0.75 (1 - G) x) (what a slab without absorption lets through, two streams; G = 0.85 for water
drops much larger than the wavelength). So the light is the mean over five directions of the sky and five of the sea, weighted with the
ways out: thick spray is as bright as the sky it faces, white above and grey below. Sky colour: the sky in the picture times `sky`.

Water on the lens. A puff that sweeps over the glass leaves there the drops that were in its path: drops per m^3 x area x way, drawn at
random. Drops from FINE up are kept one by one as caps of a sphere; finer ones wet the glass as a haze. Caps that touch merge. Then
  run       a cap holds while rho g V sin(tilt) < surface tension x width x (cos receding - cos advancing) (Furmidge; the factor is 1 in [1]),
            beyond that it runs at 0.009 (surface tension / viscosity) (Bo - Bo at the limit), Bo = rho g sin(tilt) V^(2/3) / tension [2]
  dry       rho dV/dt = -pi a D (1 - humidity) c (0.27 theta^2 + 1.30) x ventilation, a: base radius (Hu & Larson 2002, seen only quoted),
            ventilation 1 + 0.3 sqrt(Re) Sc^(1/3) as for a drop in the open (Ranz & Marshall)
  seen      the pupil looks at a distant point through a disc of glass as wide as itself. The share of it under water shows the scene
            through the curved surface (Snell), turned by up to 13 deg (42 if coated) at the rim: a soft veil, not a sharp drop.
Pupil, glass distance, humidity and angles are settings. Contact angles: 40 / 10 deg by default (16-67 advancing read for glass; receding
8 on aluminium [1]: our range 5-30), a drop at rest 0.8 of the first [1]; `coated` 109 / 88 (a silanised slide, seen quoted). `wiper`: the
glass is dry again every so many seconds.

Read, the parts used: [1] White & Schmucker 2020, arXiv 2009.04059. [2] Le Grand et al. 2005, J. Fluid Mech. 541 (slopes 0.0067-0.011, oils;
water is our extrapolation). Seen quoted only: Raindrop Clarity, 2407.16957 (drops are blurred when the background is sharp).
NOT modelled: the sun itself (glare, sparkle, rainbows); the half of the lost light that large drops only bend by a fraction of a pixel (the
depth is up to twice too large for them, as for the lidar); drops turning the scene upside down in the air; blur by the boat's own turning;
splashing on the glass, trails behind running drops, wind pushing them (needs over 10 m/s along the glass [1]), salt left behind; water
falling from the rim; a housing that air and mist flow around; what lies outside the picture (the edge is repeated).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F

from .constants import GRAVITY
from .conventions import quat_to_matrix
from .interference import AIR_VISCOSITY

NEAR = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)                  # [m] along the axis: ranges in which drops are drawn one by one
EACH = 64                                               # at most so many places looked at in each of them
LAYERS, REACH = 8, (0.3, 12.0)                          # [m] the spray is sorted into so many layers, for what hides what
SIDES = torch.tensor([[0.0, 0.0, 1.0]] + [[x * 0.375 ** 0.5, y * 0.375 ** 0.5, 0.5] for x in (-1, 1) for y in (-1, 1)])
                                                        # five directions of the sky; their opposites end in the sea
GLINT = 0.5                                             # how much the light of single drops differs: each shows sky and sea upside down
G = 0.85                                                # mean cosine of the light scattered by a drop
GAMMA = 2.2                                             # pictures to light and back
CHUNK = {"cuda": 16_000_000, "cpu": 2_000_000}          # pixel-puff pairs looked at together
CLUMPS, CLUMP, FADE = 16, 0.65, 7.0                     # parts of a puff's pattern, their radius / its own, how fast they thin outwards
WIDTH, ACROSS = 0.17, 1.5                               # variance of the pattern's water along an axis (an even ball: 0.2; it would hide the
                                                        # same over a wider patch), and how far it reaches, in radii
CLOSE = (1.4, 2.0)                                      # distance / radius: from the even ball to the full pattern
DEPTHS = (math.log(1e-2), math.log(1e4), 29)            # of the table, evenly in the logarithm
TILES, TILE = 32, 128                                   # patterns inside a ball, and their size
FINE = 3e-4                                             # [m] smaller drops wet the glass as a haze
LANDING = 12                                            # drops a step may add to a lens; more land as larger ones
TENSION, WATER, VISCOSITY = 0.073, 1025.0, 1.07e-3      # [N/m], [kg/m^3], [Pa s] sea water near 18 C
VAPOUR, SPREAD = 0.0128, 2.5e-5                         # [kg/m^3] in saturated air at 15 C, [m^2/s]
INDEX = 1.34                                            # refraction, sea water

LIMITS = {"exposure": (0.0, 0.1), "pupil": (1e-4, 0.05), "glass": (1e-3, 1.0), "lumps": (0.0, 1.5), "sky": (0.1, 4.0), "sea": (0.0, 1.0),
          "advancing": (5.0, 150.0), "receding": (1.0, 150.0), "humidity": (0.0, 1.0), "wiper": (0.0, math.inf)}
_tables: dict = {}


@dataclass
class CameraCfg:
    exposure: float = 1e-3                              # [s] daylight: 1/4000 in the sun to 1/250 under cloud
    pupil: float = 2e-3                                 # [m] opening of the lens; small cameras 1-3 mm
    glass: float = 0.015                                # [m] from the pupil to the outer glass of the housing; 5-40 mm
    lumps: float = 0.7                                  # spread of ln(water) among the clumps of a puff; 0: even balls. Ours
    grain: bool = True                                  # single drops: in the pixel, and one by one near the lens
    sky: float = 1.5                                    # mean light of the upper sky / of the sky in the picture: 1 for an even sky,
                                                        # 2.3 under cloud (CIE overcast sky, against its horizon)
    sea: float = 0.1                                    # light from below / from the sky; our range 0.05-0.3 (foam)
    advancing: float = 40.0                             # [deg] contact angles of water on the glass
    receding: float = 10.0
    coated: bool = False                                # water-repellent: 109 / 88 deg instead
    humidity: float = 0.8
    wiper: float = 0.0                                  # [s] between wipes; 0: none
    slots: int = 32                                     # drops kept on each lens

    def __post_init__(self) -> None:
        if self.coated:
            self.advancing, self.receding = 109.0, 88.0
        for name, (lo, hi) in LIMITS.items():
            if not lo <= getattr(self, name) <= hi:
                raise ValueError(f"{name} must be within {lo:g} to {hi:g}, got {getattr(self, name)}")
        if self.receding > self.advancing or self.slots < LANDING:
            raise ValueError(f"receding must not exceed advancing, and slots must be at least {LANDING}")


class SprayView(NamedTuple):
    rgb: torch.Tensor                                   # [N, H, W, 3], type as given
    lost: torch.Tensor                                  # [N, H, W] share of the light taken by spray in the air
    wet: torch.Tensor                                   # [N, H, W] share of the light that came through water on the lens


def _lens(K) -> tuple[float, float, float, float]:
    K = torch.as_tensor(K)
    K = K[0] if K.dim() == 3 else K
    return tuple(float(K[i]) for i in ((0, 0), (1, 1), (0, 2), (1, 2)))


def _pattern(strength: float, device):
    """Patterns [1, 1, TILES x TILE, TILE]: depth of a puff of depth 1, seen in a square of 2 ACROSS radii, as much in all as the even
    ball's; and the table [TILES, DEPTHS] of ln(T / D): drawn at depth T, a pattern hides the share of light that the even ball hides at D."""
    key = (strength, str(device))
    if key not in _tables:
        g = torch.Generator().manual_seed(7)
        n = sum(0.7 ** k * F.interpolate(torch.randn(TILES, 1, s, s, generator=g), size=(TILE, TILE), mode="bicubic", align_corners=True)
                for k, s in enumerate((8, 16, 32, 64)))[:, 0]
        part = torch.exp(strength * torch.randn(TILES, CLUMPS, generator=g))
        part = part / part.sum(1, keepdim=True)
        at = torch.randn(TILES, CLUMPS, 2, generator=g)
        at = at - (at * part[..., None]).sum(1, keepdim=True)
        at = at * ((WIDTH - CLUMP ** 2 / (2 * FADE)) * 2 / (at.square().sum(-1) * part).sum(1))[:, None, None].sqrt()
        x = torch.linspace(-ACROSS, ACROSS, TILE)
        out = (x - at[..., 0, None, None]) ** 2 + (x[:, None] - at[..., 1, None, None]) ** 2
        v = (part[..., None, None] * torch.exp(-FADE * out / CLUMP ** 2)).sum(1) * torch.exp(1.5 * strength * n / n.std())
        v = v * (x ** 2 + x[:, None] ** 2 < ACROSS ** 2)
        cell = (2 * ACROSS / (TILE - 1)) ** 2
        v = v * (2 * math.pi / 3 / (v.sum((1, 2)) * cell))[:, None, None]
        depth = torch.linspace(*DEPTHS, dtype=torch.float64).exp()
        hides = 2 * math.pi * (0.5 - (1 - torch.exp(-depth) * (1 + depth)) / depth ** 2)        # the even ball: integral over its disc
        low, high = torch.full((TILES, len(depth)), -6.0), torch.full((TILES, len(depth)), 30.0)
        for _ in range(30):
            mid = (low + high) / 2
            less = torch.stack([-torch.expm1(-v * e.exp()[:, None, None]).sum((1, 2)) * cell for e in mid.T], 1) < hides
            low, high = torch.where(less, mid, low), torch.where(less, high, mid)
        _tables[key] = v.reshape(1, 1, TILES * TILE, TILE).to(device), (mid - depth.log()).float().to(device)
    return _tables[key]


def _even_out(depth, spread):
    """Factor for a depth that is multiplied by exp(sqrt(spread) x normal - spread / 2): with it the mean light lost is that of `depth`."""
    key = str(depth.device)
    if key not in _tables:
        x, s = torch.linspace(-9, 6, 61, dtype=torch.float64), torch.linspace(0, 4, 33, dtype=torch.float64)
        q = torch.special.ndtri((torch.arange(1000, dtype=torch.float64) + 0.5) / 1000)
        noise = s[:, None].sqrt() * q - s[:, None] / 2
        low, high = torch.zeros(33, 61, dtype=torch.float64), torch.full((33, 61), 30.0, dtype=torch.float64)
        for _ in range(30):
            mid = (low + high) / 2
            less = -torch.expm1(-torch.exp(mid[..., None] + x[:, None] + noise[:, None])).mean(-1) < -torch.expm1(-x.exp())
            low, high = torch.where(less, mid, low), torch.where(less, high, mid)
        _tables[key] = mid.float()[None, None].to(depth.device)
    at = torch.stack([(depth.clamp_min(1e-9).log() + 9) / 7.5 - 1, spread / 2 - 1], -1)
    return F.grid_sample(_tables[key], at[None, None], align_corners=True, padding_mode="border")[0, 0, 0].exp()


def _boxes(lo, hi):
    """Every pixel of the boxes lo..hi (x, y; hi not included), listed: box number, x, y."""
    size = (hi - lo).clamp_min(0)
    count = size[:, 0] * size[:, 1]
    which = torch.repeat_interleave(torch.arange(len(lo), device=lo.device), count)
    i = torch.arange(len(which), device=lo.device) - (count.cumsum(0) - count)[which]
    wide = size[which, 0]
    return which, lo[which, 0] + i % wide, lo[which, 1] + torch.div(i, wide, rounding_mode="floor")


def _parts(count, most):
    """Cut a list of box sizes into slices of at most about `most` pixels."""
    total = count.cumsum(0)
    if len(count) == 0:
        return []
    cuts = torch.searchsorted(total, torch.arange(most, int(total[-1]) + most, most, device=count.device), right=True).tolist()
    edges = sorted({0, len(count), *[min(max(c, 1), len(count)) for c in cuts]})
    return [slice(a, b) for a, b in zip(edges, edges[1:])]


def _layer(store, at, distance, depth, light):
    """Add spray to its two nearest layers. store [pixels x LAYERS, 2]; at: pixel."""
    a, b = math.log(REACH[0]), math.log(REACH[1])
    q = ((distance.clamp_min(1e-3).log() - a) / (b - a) * (LAYERS - 1)).clamp(0, LAYERS - 1)
    low = q.floor().clamp(max=LAYERS - 2)
    for k, w in ((low, 1 - (q - low)), (low + 1, q - low)):
        store.index_add_(0, at * LAYERS + k.long(), torch.stack([depth * w, depth * w * light], -1))


@torch.no_grad()
def through_spray(rgb, depth, pos, quat, K, cloud, vel=None, cfg: CameraCfg | None = None, glass: "LensWater | None" = None, sky=None,
                  generator=None) -> SprayView:
    """See the top of the file. sky: light of the sky, linear rgb 0-1, [3] or [N, 3]; None: taken from the picture (its sky, or where it is
    brightest if none shows). cloud: a SprayCloud or anything with pos, vel, radius, drop and depth()."""
    cfg = cfg or (glass.cfg if glass is not None else CameraCfg())
    n, h, w = rgb.shape[:3]
    if cloud.pos.shape[0] != n:
        raise ValueError(f"the spray cloud has {cloud.pos.shape[0]} boats, the pictures {n}")
    dev, lens = rgb.device, _lens(K)
    far = depth.reshape(n, h, w).float()
    far = torch.where(torch.isfinite(far) & (far > 0), far, 1e4)
    lost, wet = torch.zeros(n, h, w, device=dev), torch.zeros(n, h, w, device=dev)
    out = rgb.clone()
    spray = cloud.depth().float()
    spray = torch.where((cloud.radius > 0) & (spray > 0), spray, 0.0)
    damp = glass.wet() if glass is not None else torch.zeros(n, dtype=torch.bool, device=dev)
    busy = (_in_view(cloud.pos - pos[:, None], cloud.radius, spray, quat, lens, h, w, cfg) | damp).nonzero()[:, 0]
    vel = torch.zeros(n, 3, device=dev) if vel is None else vel
    rows = max(1, int(2.4e7 if dev.type == "cuda" else 1e7) // (h * w * LAYERS))
    for ids in busy.split(rows) if len(busy) else ():
        clean = (rgb[ids].float() / 255) ** GAMMA
        light = _sky(clean, far[ids]) if sky is None else torch.as_tensor(sky, device=dev, dtype=torch.float32).expand(n, 3)[ids]
        puffs = [v[ids].float() for v in (cloud.pos - pos[:, None], cloud.vel - vel[:, None], cloud.radius, cloud.drop)] + [spray[ids]]
        through, back = _air(puffs, far[ids], quat_to_matrix(quat[ids].float()), lens, cfg, generator)
        seen = clean * through[..., None] + back[..., None] * light[:, None, None]
        lost[ids] = 1 - through
        touched = lost[ids] > 0
        if bool(damp[ids].any()):
            seen, share = glass._show(seen, ids)
            wet[ids] = share
            touched = touched | (share > 0)
        new = seen.clamp(0, 1) ** (1 / GAMMA) * 255
        new = new.round().to(rgb.dtype) if not rgb.is_floating_point() else new.to(rgb.dtype)
        out[ids] = torch.where(touched[..., None], new, rgb[ids])
    return SprayView(out, lost, wet)


def _in_view(to, radius, spray, quat, lens, h, w, cfg):
    """[N] may any spray be in the picture? Balls as wide as their pattern, against the four sides of the view."""
    size = radius.float() * (ACROSS if cfg.lumps > 0 else 1.0)
    c, (fx, fy, cx, cy) = to.float() @ quat_to_matrix(quat.float()), lens                       # forward, left, up
    inside = (spray > 0) & (c[..., 0] + size > 0)
    for side, edge in ((-c[..., 1], (w - cx) / fx), (c[..., 1], cx / fx), (-c[..., 2], (h - cy) / fy), (c[..., 2], cy / fy)):
        inside &= (side - edge * c[..., 0]) < size * math.hypot(1.0, edge)
    return inside.any(-1)


def _sky(clean, far):
    """[N, 3] light of the sky in each picture: the mean where nothing is hit, or the brightest of 8 x 8 blocks."""
    open_ = (far >= 1e3).float()[..., None]
    count = open_.sum((1, 2))
    blocks = F.adaptive_avg_pool2d(clean.permute(0, 3, 1, 2), 8).flatten(2)
    bright = blocks.gather(2, blocks.mean(1, keepdim=True).argmax(2, keepdim=True).expand(-1, 3, 1))[..., 0]
    return torch.where(count >= 0.005 * far[0].numel(), (clean * open_).sum((1, 2)) / count.clamp_min(1.0), bright)


def _air(puffs, far, turn, lens, cfg, generator):
    """-> [N, H, W] share of the light that gets through the spray, and the light it gives back in units of the sky."""
    (pos, vel, radius, drop, depth), (n, h, w), (fx, fy, cx, cy) = puffs, far.shape, lens
    dev, p = far.device, pos.shape[1]
    store = torch.zeros(n * h * w * LAYERS, 2, device=dev)
    thick = torch.where(depth > 0, depth / (2 * radius.clamp_min(1e-6)), 0.0)                   # extinction [1/m]
    sides = SIDES.to(dev)
    shade = _shade(pos, radius, thick, sides)                                                   # [N, P, 10] depth of the others' spray
    # camera axes: x right, y down, z forward, as pixels run
    axes = torch.stack([-turn[..., 1], -turn[..., 2], turn[..., 0]], -1)                        # [N, 3, 3], world from camera
    here, move = pos @ axes, vel @ axes
    up = sides @ axes                                                                           # [N, 5, 3] the five directions, seen here
    one = (math.pi / 2 * drop ** 2).clamp_min(1e-12)                                            # [m^2] light one drop takes out
    number = thick / one                                                                        # drops per m^3
    taken = torch.zeros(n, p, len(NEAR) - 1, device=dev)
    if cfg.grain:
        taken = _single(store, here, move, radius, thick, one, number, shade, up, far, lens, cfg, generator)

    z, x, y, r = here[..., 2], here[..., 0], here[..., 1], radius * (ACROSS if cfg.lumps > 0 else 1.0)
    live = ((thick > 0) & (z + r > 0)).nonzero()
    b, i = live.unbind(-1)
    if len(b):
        lo, hi = [], []
        for c, f, mid, size in ((x[b, i], fx, cx, w), (y[b, i], fy, cy, h)):                    # where the ball shows, exactly
            dist = torch.hypot(c, z[b, i])
            inside = dist <= r[b, i]
            mid_angle, half = torch.atan2(c, z[b, i]), torch.asin((r[b, i] / dist.clamp_min(1e-6)).clamp(max=1.0))
            a, e = mid_angle - half, mid_angle + half
            edge = math.pi / 2 - 1e-3
            lo.append(torch.where(inside | (a < -edge), 0.0, (torch.tan(a.clamp(-edge, edge)) * f + mid).floor()).clamp(0, size))
            hi.append(torch.where(inside | (e > edge), float(size), (torch.tan(e.clamp(-edge, edge)) * f + mid).ceil()).clamp(0, size))
        lo, hi = torch.stack(lo, -1).long(), torch.stack(hi, -1).long()
        count = (hi - lo).clamp_min(0).prod(-1)
        keep = count > 0
        b, i, lo, hi, count = b[keep], i[keep], lo[keep], hi[keep], count[keep]
        tile = torch.randint(0, 2 ** 31 - 1, (len(b),), device=dev, generator=generator)
        table = torch.randn(65536, device=dev, generator=generator) if cfg.grain else None
        for part in _parts(count, CHUNK.get(dev.type, CHUNK["cpu"])):
            _puffs(store, b[part], i[part], lo[part], hi[part], tile[part], table, here, move, radius, thick, one, shade, up, taken, far, lens,
                   cfg)
    store = store.view(n, h, w, LAYERS, 2)
    each, lit = store.unbind(-1)
    before = each.cumsum(-1) - each
    back = (torch.exp(-before) * -torch.expm1(-each) * lit / each.clamp_min(1e-20)).sum(-1)
    return torch.exp(-each.sum(-1)), back


def _shade(pos, radius, thick, sides):
    """Depth of spray from the middle of each puff along each of SIDES, then the other way, its own left out: [N, P, 10]."""
    to = pos[:, None] - pos[:, :, None]                                                         # [N, P, P, 3] from each puff to the others
    along = to @ sides.T                                                                        # [N, P, P, 5]
    half = (radius[:, None, :, None] ** 2 - (to.square().sum(-1, keepdim=True) - along ** 2)).clamp_min(0.0).sqrt()
    end, start = along + half, along - half
    out = []
    for way in (end.clamp_min(0.0) - start.clamp_min(0.0), start.clamp(max=0.0).neg() - end.clamp(max=0.0).neg()):
        way.diagonal(dim1=1, dim2=2).zero_()
        out.append(torch.einsum("npjs,nj->nps", way, thick))
    return torch.cat(out, -1)


def _ways(point, up, radius, thick):
    """Depth of one ball from a point ([M, 3] from its middle) along the five directions, then the other way: [M, 10]."""
    q = (point[:, None] * up).sum(-1)
    half = (radius[:, None] ** 2 - point.square().sum(-1, keepdim=True) + q ** 2).clamp_min(0.0).sqrt()
    a, b = half - q, half + q                                                                   # ways out, for a point inside; a + b: all of it
    return torch.cat([torch.minimum(a.clamp_min(0.0), a + b), torch.minimum(b.clamp_min(0.0), a + b)], -1) * thick[:, None]


def _lit(depths, cfg):
    """Light in the spray, the sky of the picture = 1, where `depths` [M, 10] of spray lie between it and sky and sea."""
    out = 1 / (1 + 0.75 * (1 - G) * depths)
    up, down = out[:, :5].sum(-1), out[:, 5:].sum(-1)
    return cfg.sky * (up + cfg.sea * down) / (up + down)


def _puffs(store, b, i, lo, hi, tile, table, here, move, radius, thick, one, shade, up, taken, far, lens, cfg):
    """Every pixel each puff i of boat b may cover."""
    fx, fy, cx, cy = lens
    h, w = far.shape[1:]
    which, px, py = _boxes(lo, hi)
    ray = torch.stack([(px + 0.5 - cx) / fx, (py + 0.5 - cy) / fy], -1)
    slant = (1 + ray.square().sum(-1)).sqrt()                                                   # metres along the ray per metre of depth
    c, r, uneven = here[b, i], radius[b, i], cfg.lumps > 0
    d = torch.cat([ray, torch.ones_like(ray[:, :1])], -1) / slant[:, None]
    along = (c[which] * d).sum(-1)
    gap = along[:, None] * d - c[which]                                                         # from the middle to where the ray passes
    half = r[which] ** 2 - gap.square().sum(-1)
    limit = far[b[which], py, px] * slant
    on = half > 0
    if uneven:                                                                                  # beside the ball a thin layer, at its middle
        on = half > (1 - ACROSS ** 2) * r[which] ** 2
        half = torch.maximum(half, 0.04 * r[which] ** 2)
    half = half.clamp_min(0.0).sqrt()
    near, end = (along - half).clamp_min(0.0), torch.minimum(along + half, limit)
    on &= end > near
    which, px, py, d, gap, near, end, slant, half = (v[on] for v in (which, px, py, d, gap, near, end, slant, half))
    if len(which) == 0:
        return
    bb, ii = b[which], i[which]
    k, way = thick[bb, ii], end - near
    for j in range(len(NEAR) - 1):                                                              # already drawn one by one
        mine = taken[bb, ii, j]
        way = way - mine * (torch.minimum(end, NEAR[j + 1] * slant) - torch.maximum(near, NEAR[j] * slant)).clamp_min(0.0)
    depth = k * way.clamp_min(0.0)
    if uneven:
        mean = (2 * r[which] * k * way.clamp_min(0.0) / (2 * half)).clamp_min(1e-9)             # of the puff, for the part of its chord in view
        dist = c.norm(dim=-1)                                                                   # across the line of sight to the puff, its edge
        sight = c / dist.clamp_min(1e-6)[:, None]                                               # at 1 from near and far alike
        right = F.normalize(torch.stack([sight[:, 2], torch.zeros_like(r), -sight[:, 0]], -1) + 1e-9, dim=-1)
        down = torch.linalg.cross(sight, right)
        size = r / ((dist ** 2 - r ** 2).clamp_min(1e-12) ** 0.5)                               # tangent of the angle it shows under
        turn = d / (d * sight[which]).sum(-1, keepdim=True).clamp_min(1e-3) / size[which, None]
        shape = torch.stack([(turn * right[which]).sum(-1), (turn * down[which]).sum(-1)], -1)
        shape = ((shape / ACROSS).clamp(-1, 1) + 1) / 2 * (TILE - 1) + 0.5
        shape[:, 1] += (ii % TILES) * TILE                                                      # a puff keeps its pattern
        tiles, lift = _pattern(cfg.lumps, far.device)
        v = F.grid_sample(tiles, (shape / torch.tensor([TILE, TILES * TILE], device=far.device) * 2 - 1)[None, None], align_corners=False)[0, 0, 0]
        q = ((mean.log() - DEPTHS[0]) / (DEPTHS[1] - DEPTHS[0]) * (DEPTHS[2] - 1)).clamp(0, DEPTHS[2] - 1.001)
        m = q.long()
        v = v * mean * torch.lerp(lift[ii % TILES, m], lift[ii % TILES, m + 1], q - m).exp()
        share = ((dist / r - CLOSE[0]) / (CLOSE[1] - CLOSE[0])).clamp(0, 1)[which]
        even = torch.where(gap.square().sum(-1) < r[which] ** 2, depth, 0.0)
        depth = -torch.log((share * torch.exp(-v) + (1 - share) * torch.exp(-even)).clamp_min(1e-30))
    deep = near + torch.minimum((end - near) / 2, 1 / k)
    if cfg.grain:
        z = (near + end) / 2 / slant
        shift = (move[b, i, :2][which] - d[:, :2] * slant[:, None] * move[b, i, 2][which, None]) / z[:, None] * cfg.exposure
        one_way = (move[b, i, :2] - here[b, i, :2] / here[b, i, 2:].clamp_min(0.1) * move[b, i, 2:])
        e = one_way / one_way.norm(dim=-1, keepdim=True).clamp_min(1e-6)                        # direction of the streaks, one per puff
        e = torch.where(one_way.norm(dim=-1, keepdim=True) > 1e-6, e, torch.tensor([1.0, 0.0], device=far.device))[which]
        length = 1 + shift.norm(dim=-1) * (fx * fy) ** 0.5
        length = 2 ** (length.log2() * 2).round().div(2)                                        # in steps, so that cells stay whole
        s, t = px + 0.5, py + 0.5
        row = (t * e[:, 0] - s * e[:, 1]).floor().long()
        cell = ((s * e[:, 0] + t * e[:, 1]) / length + row * 0.618).floor().long()
        key = (cell * 73856093) ^ (row * 19349663) ^ (tile[which] * 83492791)
        noise = table[((key >> 7) ^ key) & 65535]
        wide = z ** 2 / (fx * fy) / one[bb, ii] * length                                        # drops in the cell for a depth of 1
        many = depth * wide
        s2 = torch.log1p(1 / many.clamp_min(0.02))
        depth = depth * torch.exp(s2.sqrt() * noise - s2 / 2) * _even_out(depth, s2)
    at = deep[:, None] * d
    depths = shade[bb, ii] + _ways(at - c[which], up[bb], r[which], k)
    light = _lit(depths, cfg)
    if cfg.grain:                                                                               # what is seen comes from the first depth of 1
        s2 = torch.log1p(GLINT ** 2 / torch.minimum(wide, many).clamp_min(1.0))
        light = light * torch.exp(s2.sqrt() * table[((key >> 5) ^ (key * 31)) & 65535] - s2 / 2)
    _layer(store, (bb * h + py) * w + px, deep, depth, light)


def _single(store, here, move, radius, thick, one, number, shade, up, far, lens, cfg, generator):
    """Draw the nearest drops one by one. -> [N, P, ranges] the share of each puff's drops drawn here."""
    fx, fy, cx, cy = lens
    n, h, w = far.shape
    dev, p, m = far.device, here.shape[1], len(NEAR) - 1
    edge = torch.tensor(NEAR, device=dev)
    wide, high = 1.1 * w / fx, 1.1 * h / fy                                                     # a little beyond the picture
    room = wide * high * (edge[1:] ** 3 - edge[:-1] ** 3) / 3 / EACH                            # [m^3] for each place
    share = torch.where(number[..., None] > 0, (1 / (number[..., None] * room).clamp_min(1e-12)).clamp(max=1.0), 0.0)
    share = share * (here[..., 2] - radius < NEAR[-1])[..., None]
    if not bool((share > 0).any()):
        return share
    u = torch.rand(n, m, EACH, 3, device=dev, generator=generator)
    z = (edge[:-1, None] ** 3 + (edge[1:] ** 3 - edge[:-1] ** 3)[:, None] * u[..., 2]) ** (1 / 3)
    ray = torch.stack([(w / 2 - cx) / fx + wide * (u[..., 0] - 0.5), (h / 2 - cy) / fy + high * (u[..., 1] - 0.5)], -1)
    at = (torch.cat([ray, torch.ones_like(z)[..., None]], -1) * z[..., None]).flatten(1, 2)     # [N, m x EACH, 3]
    gap = at[:, :, None] - here[:, None]                                                        # [N, places, P, 3]
    chance = (number[..., None] * room * share).transpose(1, 2).repeat_interleave(EACH, 1)      # [N, places, P]
    drawn = (gap.square().sum(-1) < radius[:, None] ** 2) & (torch.rand(chance.shape, device=dev, generator=generator) < chance)
    b, q, i = drawn.nonzero(as_tuple=True)
    if len(b) == 0:
        return share
    c, v = at[b, q], move[b, i]
    f, z = (fx * fy) ** 0.5, c[:, 2]
    x, y = c[:, 0] / z * fx + cx, c[:, 1] / z * fy + cy
    dx = torch.stack([(v[:, 0] - c[:, 0] / z * v[:, 2]) * fx, (v[:, 1] - c[:, 1] / z * v[:, 2]) * fy], -1) / z[:, None] * cfg.exposure
    long_ = dx.norm(dim=-1)
    dx = dx * (long_.clamp(max=0.5 * w) / long_.clamp_min(1e-6))[:, None]                       # never longer than half the picture
    long_ = long_.clamp(max=0.5 * w)
    e = torch.where(long_[:, None] > 1e-6, dx / long_.clamp_min(1e-6)[:, None], torch.tensor([1.0, 0.0], device=dev))
    size = (2 * one[b, i] / math.pi).sqrt()                                                     # diameter
    s = (0.25 + (f / z * size / 4) ** 2 * 2 + (f / z * cfg.pupil / 4) ** 2).sqrt()              # [px] pixel, drop and focus together
    area = one[b, i] * (f / z) ** 2                                                             # [px^2] of light taken
    for _ in range(4):                                                                          # nowhere more than there is: then it is wider
        top = area * torch.erf(long_.clamp_min(1e-3) / 2 ** 1.5 / s) / long_.clamp_min(1e-3) / (s * math.sqrt(2 * math.pi))
        s = s * (top / 0.9).clamp_min(1.0).sqrt()
    reach = (dx.abs() / 2 + 3 * s[:, None]).ceil()
    mid, full = torch.stack([x, y], -1), torch.tensor([w, h], device=dev)
    lo = torch.minimum((mid - reach).floor().clamp_min(0), full).long()
    hi = torch.minimum((mid + reach + 1).ceil().clamp_min(0), full).long()
    lit = _lit(shade[b, i] + _ways(c - here[b, i], up[b], radius[b, i], thick[b, i]), cfg)
    root = math.sqrt(2)
    for part in _parts((hi - lo).clamp_min(0).prod(-1), CHUNK.get(dev.type, CHUNK["cpu"])):
        k, px, py = _boxes(lo[part], hi[part])
        k = k + part.start
        front = z[k] < far[b[k], py, px]
        k, px, py = k[front], px[front], py[front]
        rx, ry = px + 0.5 - x[k], py + 0.5 - y[k]
        a, c_ = rx * e[k, 0] + ry * e[k, 1], ry * e[k, 0] - rx * e[k, 1]
        l, t = long_[k].clamp_min(1e-3), s[k] * root
        line = (torch.erf((a + l / 2) / t) - torch.erf((a - l / 2) / t)) / (2 * l)
        taken = area[k] * line * torch.exp(-(c_ / t) ** 2) / (t * math.sqrt(math.pi))           # share of the light in each pixel
        depth = -torch.log1p(-taken.clamp(max=0.95))
        _layer(store, (b[k] * h + py) * w + px, z[k], depth, lit[k])
    return share


class LensWater:
    """Water on the glass in front of each boat's camera. Drops [N, slots]: place [.., 2] (right, down from the axis, m), volume [m^3] (0:
    none). haze [N]: glass covered by fine drops, as an optical depth. Counted [N]: landed [kg], arrivals (drops)."""

    def __init__(self, num_boats: int, K, size: tuple[int, int], cfg: CameraCfg | None = None, device="cpu", seed: int = 0) -> None:
        self.cfg, self.device, self.num_boats = cfg or CameraCfg(), torch.device(device), num_boats
        self.lens, self.size = _lens(K), size
        self._gen = torch.Generator(device=self.device).manual_seed(seed)
        c, (fx, fy, cx, cy), (w, h) = self.cfg, self.lens, size
        edge = c.pupil / 2
        self.window = (-cx / fx * c.glass - edge, (w - cx) / fx * c.glass + edge, -cy / fy * c.glass - edge, (h - cy) / fy * c.glass + edge)
        self.area = (self.window[1] - self.window[0]) * (self.window[3] - self.window[2])
        a, r = math.radians(c.advancing), math.radians(c.receding)
        self.angle = max(min(0.8 * a, math.radians(120)), r)                        # of a drop at rest: 51 deg where 64 advances [1]
        self.bulk = math.pi * (2 + math.cos(self.angle)) * (1 - math.cos(self.angle)) ** 2 / (3 * math.sin(self.angle) ** 3)     # V / a^3
        self.hold = 2 * (math.cos(r) - math.cos(a)) * TENSION                       # [N per m of base radius]
        self.place = torch.zeros(num_boats, c.slots, 2, device=self.device)
        self.volume = torch.zeros(num_boats, c.slots, device=self.device)
        self.haze, self._wiped = torch.zeros(num_boats, device=self.device), torch.zeros(num_boats, device=self.device)
        self.landed, self.arrivals = (torch.zeros(num_boats, device=self.device, dtype=torch.float64) for _ in range(2))
        self._bead = torch.full((num_boats,), 1e-4, device=self.device)             # base radius of the haze's drops
        self.reset()

    def base(self) -> torch.Tensor:
        """[N, slots] radius of the wetted circle under each drop [m]."""
        return (self.volume / self.bulk) ** (1 / 3)

    def wet(self) -> torch.Tensor:
        return (self.volume > 0).any(-1) | (self.haze > 0)

    def wipe(self, ids=None) -> None:
        ids = slice(None) if ids is None else ids
        self.volume[ids] = self.haze[ids] = 0

    def reset(self, ids=None) -> None:
        ids = torch.arange(self.num_boats, device=self.device) if ids is None else torch.as_tensor(ids, device=self.device)
        self.wipe(ids)
        self.landed[ids] = self.arrivals[ids] = 0
        self._wiped[ids] = torch.rand(len(self._wiped[ids]), device=self.device, generator=self._gen) * min(self.cfg.wiper, 1e6)

    @torch.no_grad()
    def step(self, cloud, pos, quat, vel, dt: float, wind=None) -> None:
        """dt seconds pass, ending now: the cloud and the camera (pos, quat, vel) as they are now. wind: as for SprayCloud.step."""
        if not 0 < dt < math.inf:
            raise ValueError(f"dt must be positive, got {dt!r}")
        turn = quat_to_matrix(quat.float())
        air = torch.zeros(self.num_boats, 3, device=self.device)
        if wind is not None:
            wind = torch.as_tensor(wind, device=self.device, dtype=torch.float32)
            air[:, :wind.shape[-1]] = wind
        self._land(cloud, pos, turn, vel, dt)
        self._merge()
        self._run(turn, dt)
        self._dry((air - vel).norm(dim=-1), dt)
        if self.cfg.wiper > 0:
            self._wiped += dt
            due = self._wiped >= self.cfg.wiper
            self.volume, self.haze = torch.where(due[:, None], 0.0, self.volume), torch.where(due, 0.0, self.haze)
            self._wiped = torch.where(due, self._wiped % self.cfg.wiper, self._wiped)

    def _land(self, cloud, pos, turn, vel, dt):
        rel = (cloud.vel - vel[:, None]).float()
        speed = rel.norm(dim=-1).clamp_min(1e-9)
        way = rel / speed[..., None]
        to = (pos[:, None] + turn[:, None, :, 0] * self.cfg.glass - cloud.pos).float()                  # from the puff's middle to the glass
        # the glass went through the puff from `to + rel dt` to `to`, seen from the puff
        along = (to * way).sum(-1)
        half = (cloud.radius.float() ** 2 - to.square().sum(-1) + along ** 2).clamp_min(0.0).sqrt()
        through = (torch.minimum(along + speed * dt, half) - torch.maximum(along, -half)).clamp_min(0.0)
        facing = -(way * turn[:, None, :, 0]).sum(-1).clamp(-1.0, 0.0)
        thick = torch.where(cloud.radius > 0, cloud.depth() / (2 * cloud.radius.clamp_min(1e-6)), 0.0).float()
        drop = cloud.drop.float()
        hits = thick / (math.pi / 2 * drop ** 2).clamp_min(1e-12) * self.area * through * facing        # [N, P] drops, on average
        water = math.pi / 6 * drop ** 3
        fine = drop < FINE
        mist = hits * fine
        bead = (water / self.bulk) ** (1 / 3)
        cover = (mist * math.pi * bead ** 2).sum(-1) / self.area
        self._bead = torch.where(cover > 0, (self._bead * self.haze + (mist * bead ** 3).sum(-1) / (mist * bead ** 2).sum(-1).clamp_min(1e-30)
                                             * cover) / (self.haze + cover).clamp_min(1e-30), self._bead)
        self.haze = self.haze + cover
        hits = torch.where(fine, 0.0, hits)
        mean = hits.sum(-1)
        count = torch.poisson(mean.clamp(max=1e7), generator=self._gen)
        self.arrivals += count
        self.landed += WATER * (mist * water).sum(-1)
        if not bool((count > 0).any()):
            return
        kept = count.clamp(max=LANDING)
        from_ = torch.multinomial(torch.where(mean[:, None] > 0, hits, 1.0), LANDING, replacement=True, generator=self._gen)
        add = water.gather(1, from_) * (count / kept.clamp_min(1.0))[:, None] * (torch.arange(LANDING, device=self.device) < kept[:, None])
        self.landed += WATER * add.sum(-1)
        u = torch.rand(self.num_boats, LANDING, 2, device=self.device, generator=self._gen)
        x0, x1, y0, y1 = self.window
        spot = torch.stack([x0 + (x1 - x0) * u[..., 0], y0 + (y1 - y0) * u[..., 1]], -1)
        slot = self.volume.topk(LANDING, largest=False).indices                                         # empty ones first, then the smallest
        old = self.volume.gather(1, slot)
        self.volume = self.volume.scatter(1, slot, torch.where(add > 0, add + old, old))                # what was there is swept along
        slot2 = slot[..., None].expand(-1, -1, 2)
        self.place = self.place.scatter(1, slot2, torch.where((add > 0)[..., None], spot, self.place.gather(1, slot2)))

    def _merge(self, rounds: int = 3):
        for _ in range(rounds):
            a = self.base()
            near = (self.place[:, :, None] - self.place[:, None]).norm(dim=-1) < a[:, :, None] + a[:, None]
            rank = self.volume - torch.arange(a.shape[1], device=self.device) * 1e-18                   # no two alike
            into = near & (self.volume[:, None] > 0) & (self.volume[:, :, None] > 0) & (rank[:, None] > rank[:, :, None])
            if not bool(into.any()):
                return
            to = torch.where(into, rank[:, None], -math.inf).argmax(-1)                                 # the largest it touches
            goes = into.any(-1)
            goes &= ~goes.gather(1, to)                                                                 # its target stays this round
            gain = torch.zeros_like(self.volume).scatter_add(1, to, self.volume * goes)
            pull = torch.zeros_like(self.place).scatter_add(1, to[..., None].expand(-1, -1, 2), self.place * (self.volume * goes)[..., None])
            total = (self.volume + gain).clamp_min(1e-30)[..., None]
            self.place = torch.where((gain > 0)[..., None], (self.place * self.volume[..., None] + pull) / total, self.place)
            self.volume = torch.where(goes, 0.0, self.volume + gain)

    def _run(self, turn, dt):
        pull = torch.stack([turn[:, 2, 1], turn[:, 2, 2]], -1) * GRAVITY                                # gravity along the glass: right, down
        g = pull.norm(dim=-1, keepdim=True)
        a = self.base()
        bond = WATER * g * self.volume ** (2 / 3) / TENSION
        limit = bond * (self.hold * a / (WATER * g * self.volume).clamp_min(1e-20)).clamp(max=1e6) ** (2 / 3)   # Bo of the largest that holds
        speed = 0.009 * TENSION / VISCOSITY * (bond - limit).clamp(0.0, 10.0)
        self.place = self.place + (pull / g.clamp_min(1e-9))[:, None] * (speed * dt)[..., None]
        x, y = self.place.unbind(-1)
        x0, x1, y0, y1 = self.window
        gone = (x + a < x0) | (x - a > x1) | (y + a < y0) | (y - a > y1)
        self.volume = torch.where(gone, 0.0, self.volume)

    def _dry(self, wind, dt):
        rate = math.pi * SPREAD * (1 - self.cfg.humidity) * VAPOUR / WATER * (0.27 * self.angle ** 2 + 1.30)    # [m^2/s] x base radius

        def vent(a):
            return 1 + 0.3 * (2 * a * wind.reshape(-1, *[1] * (a.dim() - 1)) / AIR_VISCOSITY).sqrt() * (AIR_VISCOSITY / SPREAD) ** (1 / 3)

        a = self.base()
        left = (a ** 2 - 2 * rate * vent(a) * dt / (3 * self.bulk)).clamp_min(0.0)                      # exact: a^2 falls evenly
        self.volume = torch.where(left > 1e-10, self.bulk * left ** 1.5, 0.0)                           # under 10 um: dry
        life = 3 * self.bulk * self._bead ** 2 / (2 * max(rate, 1e-30) * vent(self._bead))
        self.haze = self.haze * torch.exp(-dt / life.clamp_min(1e-6))
        self.haze = torch.where(self.haze > 1e-4, self.haze, 0.0)

    def _show(self, scene, ids):
        """scene [M, H, W, 3] linear light of the boats `ids` -> the same through the wet glass, and the share of light that met water."""
        c, (fx, fy, cx, cy) = self.cfg, self.lens
        m, h, w = scene.shape[:3]
        dev = scene.device
        picture = scene.permute(0, 3, 1, 2)
        step = max(1, min(8, round(c.pupil / c.glass * min(fx, fy) / 5)))                               # the veil is soft: a coarser grid does
        gw, gh = -(-w // step) + 1, -(-h // step) + 1                                                   # nodes at pixel edges 0, step, 2 step
        low = F.adaptive_avg_pool2d(picture, (max(1, h // 4), max(1, w // 4)))
        b, j = (self.volume[ids] > 0).nonzero(as_tuple=True)
        sums = torch.zeros(m * gh * gw, 4, device=dev)
        if len(b):
            a, at = self.base()[ids][b, j], self.place[ids][b, j]
            reach = a + c.pupil / 2
            focal, middle = torch.tensor([fx, fy], device=dev), torch.tensor([cx, cy], device=dev)
            lo, hi = (((at + k * reach[:, None]) / c.glass * focal + middle) / step for k in (-1, 1))
            full = torch.tensor([gw, gh], device=dev)
            lo, hi = torch.minimum(lo.ceil().clamp_min(0), full).long(), torch.minimum((hi.floor() + 1).clamp_min(0), full).long()
            count = 24
            k = torch.arange(count, device=dev) + 0.5
            disc = torch.stack([(k / count).sqrt() * torch.cos(2.39996 * k), (k / count).sqrt() * torch.sin(2.39996 * k)], -1) * c.pupil / 2
            soft = c.pupil / math.sqrt(count)
            for part in _parts((hi - lo).clamp_min(0).prod(-1), CHUNK.get(dev.type, CHUNK["cpu"]) // count):
                q, gx, gy = _boxes(lo[part], hi[part])
                q = q + part.start
                ray = torch.stack([(gx * step - cx) / fx, (gy * step - cy) / fy], -1)
                off = ray[:, None] * c.glass + disc - at[q][:, None]                                    # where each part of the pupil looks through
                r = off.norm(dim=-1)
                inside = ((a[q][:, None] - r) / soft + 0.5).clamp(0, 1)
                tilt = (r / a[q][:, None]).clamp(max=1.0) * math.sin(self.angle)
                normal = torch.cat([off / r.clamp_min(1e-12)[..., None] * tilt[..., None], (1 - tilt ** 2).sqrt()[..., None]], -1)
                d = ray / (1 + ray.square().sum(-1, keepdim=True)).sqrt() / INDEX                       # inside the water
                d = torch.cat([d, (1 - d.square().sum(-1, keepdim=True)).sqrt()], -1)[:, None]
                dot = (d * normal).sum(-1)
                root = 1 - INDEX ** 2 * (1 - dot ** 2)
                out = INDEX * d + (root.clamp_min(0.0).sqrt() - INDEX * dot)[..., None] * normal        # past 48 deg it would stay inside: grazing
                look = out[..., :2] / out[..., 2:].clamp_min(0.05) * focal + middle
                uv = (look / torch.tensor([w, h], device=dev) * 2 - 1).clamp(-1, 1)
                uv = torch.cat([uv, torch.zeros_like(uv[..., :1])], -1)
                boat = b[q]
                colour = _sample(low, boat, uv[..., :2])                                                # [pairs, count, 3]
                sums.index_add_(0, (boat * gh + gy) * gw + gx, torch.cat([colour * inside[..., None], inside[..., None]], -1).mean(1))
        sums = sums.view(m, gh, gw, 4).permute(0, 3, 1, 2)
        sums = sums / sums[:, 3:].clamp_min(1.0)
        wide = _spread(sums, step, h, w)
        share = wide[:, 3]
        seen = picture * (1 - wide[:, 3:]) + wide[:, :3]
        mist = -torch.expm1(-self.haze[ids])[:, None, None]
        far = F.interpolate(F.adaptive_avg_pool2d(picture, (4, 6)), size=(h, w), mode="bilinear", align_corners=False)
        seen = seen * (1 - mist[:, None]) + far * mist[:, None]
        return seen.permute(0, 2, 3, 1), 1 - (1 - share) * (1 - mist)


def _spread(grid, step, h, w):
    """Values at pixel edges 0, step, 2 step ... -> at every pixel's middle."""
    dev, (gh, gw) = grid.device, grid.shape[-2:]
    x, y = (torch.arange(w, device=dev) + 0.5) / step, (torch.arange(h, device=dev) + 0.5) / step
    at = torch.stack(torch.meshgrid(x / (gw - 1) * 2 - 1, y / (gh - 1) * 2 - 1, indexing="xy"), -1)
    return F.grid_sample(grid, at.expand(grid.shape[0], -1, -1, -1), mode="bilinear", align_corners=True)


def _sample(pictures, boat, uv):
    """pictures [M, 3, h, w]; boat [Q]; uv [Q, S, 2] in -1..1 -> [Q, S, 3], bilinear."""
    m, _, h, w = pictures.shape
    flat = pictures.permute(0, 2, 3, 1).reshape(-1, 3)
    x, y = ((uv[..., 0] + 1) / 2 * w - 0.5).clamp(0, w - 1), ((uv[..., 1] + 1) / 2 * h - 0.5).clamp(0, h - 1)
    x0, y0 = x.floor().long().clamp(max=max(w - 2, 0)), y.floor().long().clamp(max=max(h - 2, 0))
    u, v, start = (x - x0)[..., None], (y - y0)[..., None], (boat * h * w)[:, None]
    pick = lambda i, j: flat[start + j.clamp(max=h - 1) * w + i.clamp(max=w - 1)]
    return (pick(x0, y0) * (1 - u) + pick(x0 + 1, y0) * u) * (1 - v) + (pick(x0, y0 + 1) * (1 - u) + pick(x0 + 1, y0 + 1) * u) * v
