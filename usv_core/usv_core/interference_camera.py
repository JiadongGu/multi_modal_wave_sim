"""Spray in a camera's picture: the cloud of interference.py in front of it, and the water that lands on its lens.

    view = through_spray(rgb, depth, pos, quat, K, cloud, vel)                      # spray in the air only
    glass = LensWater(num_boats, K, (width, height))                                # water on the lens: one state per boat
    glass.step(cloud, pos, quat, vel, dt, wind)                                     # after every cloud.step
    view = through_spray(rgb, depth, pos, quat, K, cloud, vel, glass=glass)
    view.rgb                the degraded pictures; the clean ones stay with the caller
    view.lost, view.wet     the truth per pixel: share of light the spray takes, share of it that came through water on the lens

Pictures as Isaac Lab's camera gives them: rgb [N, H, W, 3] 0-255, distance_to_image_plane [N, H, W, (1)] in metres (inf: sky), K the
intrinsic matrix [3, 3] (or [N, 3, 3]; one lens for all boats). pos [N, 3] and quat [N, 4] (x, y, z, w; x forward, z up) of the camera
in the frame of cloud.pos: subtract the env origins first. vel: the camera's velocity [m/s]. A picture without spray comes back bit for bit.

Light lost. `lost` is what the lidar loses, ray by ray (interference_beams.py): the cloud's own lumps (SprayCloud.balls), depth x chord /
diameter with the one chord formula of interference.py, only in front of the surface. The camera adds no edge and no pattern of its own.
Single drops show like this:
  grain     a pixel holds m = depth x its area / (pi d^2 / 2) drops of diameter d, so its depth scatters by 1 / sqrt(m) (lognormal), in
            cells stretched along the path of the drops, raised so that the mean light lost stays (_even_out). The light of the drops
            scatters as well, by GLINT / sqrt(drops seen).
  near      from NEAR[0] to NEAR[-1] metres drops are drawn one by one, up to EACH in every range of distances; they darken or brighten
            what is behind them, and the smooth part takes that much less. Each is a line as long as its way during
            `exposure`, blurred by the pupil, and wider where it would take more than 0.9 of a pixel's light.
So the light a picture loses scatters around `lost`, and on average is `lost`; what this very picture lost is `drawn`.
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
from types import SimpleNamespace
from typing import NamedTuple

import torch
import torch.nn.functional as F

from .constants import GRAVITY
from .conventions import quat_to_matrix
from .interference import AIR_VISCOSITY, CELL as FOAM_CELL, balls

NEAR = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)                  # [m] along the axis: ranges in which drops are drawn one by one
EACH = 64                                               # at most so many places looked at in each of them
LAYERS, REACH = 8, (0.3, 12.0)                          # [m] the spray is sorted into so many layers, for what hides what
SIDES = torch.tensor([[0.0, 0.0, 1.0]] + [[x * 0.375 ** 0.5, y * 0.375 ** 0.5, 0.5] for x in (-1, 1) for y in (-1, 1)])
                                                        # five directions of the sky; their opposites end in the sea
FAR, NET, ROOM = 25.0, 2.5, FOAM_CELL                      # [m] foam is drawn up to here; size of its pattern; its cells
SPECK, SPECKS = 0.8, 400                                # [px] radius of a ball drawn as one speck, up to 4 x in pictures under 500 wide; most specks of a ball
BROAD = 0.0022                                          # [m] half the breadth of the largest speck: a thick drop or a shred of a sheet
SMOOTH = 3.0                                            # [ball radius^2] light a ball takes at most, specks and all
LOOSE = 0.25                                            # two specks in five lie anywhere in the puff, the others in their piece
THICK = 1.5                                             # deepest a speck is drawn
GRID, CELL = (40, 40, 16), 0.25                         # cells around the camera, and their size [m], for the light from above
GLINT = 0.5                                             # how much the light of single drops differs: each shows sky and sea upside down
G = 0.85                                                # mean cosine of the light scattered by a drop
GAMMA = 2.2                                             # pictures to light and back
CHUNK = {"cuda": 16_000_000, "cpu": 2_000_000}          # pixel-puff pairs looked at together
FINE = 3e-4                                             # [m] smaller drops wet the glass as a haze
MISTED = 0.25                                           # most haze a glass holds: then the fine drops have run together
LANDING = 12                                            # drops a step may add to a lens; more land as larger ones
TENSION, WATER, VISCOSITY = 0.073, 1025.0, 1.07e-3      # [N/m], [kg/m^3], [Pa s] sea water near 18 C
VAPOUR, SPREAD = 0.0128, 2.5e-5                         # [kg/m^3] in saturated air at 15 C, [m^2/s]
INDEX = 1.34                                            # refraction, sea water

LIMITS = {"exposure": (0.0, 0.1), "pupil": (1e-4, 0.05), "glass": (1e-3, 1.0), "sky": (0.1, 4.0), "sea": (0.0, 1.0),
          "advancing": (5.0, 150.0), "receding": (1.0, 150.0), "humidity": (0.0, 1.0), "wiper": (0.0, math.inf)}


_tables: dict = {}


@dataclass
class CameraCfg:
    glint: float = 0.3                                  # how much the light of single specks differs
    exposure: float = 3e-3                              # [s] daylight: 1/4000 in the sun to 1/250 under cloud
    pupil: float = 1e-3                                 # [m] opening of the lens; small cameras 1-3 mm
    glass: float = 0.04                                 # [m] from the pupil to the outer glass of the housing; 5-40 mm
    grain: bool = True                                  # light of single drops: in the pixel, and one by one near the lens
    sky: float = 1.8                                    # mean light of the upper sky / of the sky in the picture: 1 for an even sky,
                                                        # 2.3 under cloud (CIE overcast sky, against its horizon)
    dim: float = 0.07                                   # how fast spray darkens below other spray
    sea: float = 0.35                                   # light from below / from the sky; our range 0.05-0.3 (foam)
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
    lost: torch.Tensor                                  # [N, H, W] share of the light taken by spray in the air, as for the lidar
    wet: torch.Tensor                                   # [N, H, W] share of the light that came through water on the lens
    drawn: torch.Tensor                                 # [N, H, W] `lost` with the single drops of this picture in their places


def _lens(K) -> tuple[float, float, float, float]:
    K = torch.as_tensor(K)
    K = K[0] if K.dim() == 3 else K
    return tuple(float(K[i]) for i in ((0, 0), (1, 1), (0, 2), (1, 2)))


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


def _layer(store, at, distance, depth, light, layers):
    """Add spray to its two nearest layers. store [pixels x layers, 2]: depth, and the light it would give back if thin; at: pixel."""
    a, b = math.log(REACH[0]), math.log(REACH[1])
    q = ((distance.clamp_min(1e-3).log() - a) / (b - a) * (layers - 1)).clamp(0, layers - 1)
    low = q.floor().clamp(max=layers - 2)
    for k, w in ((low, 1 - (q - low)), (low + 1, q - low)):
        store.index_add_(0, at * layers + k.long(), torch.stack([depth * w, light * w], -1))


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
    lost, wet, drawn = (torch.zeros(n, h, w, device=dev) for _ in range(3))
    out = rgb.clone()
    spray = cloud.depth().float()
    spray = torch.where((cloud.radius > 0) & (spray > 0), spray, 0.0)
    damp = glass.wet() if glass is not None else torch.zeros(n, dtype=torch.bool, device=dev)
    frothy = cloud.foam.amax((1, 2)) > 0.02 if getattr(cloud, "foam", None) is not None and cloud.boat is not None else torch.zeros_like(damp)
    busy = (_in_view(cloud.pos - pos[:, None], cloud.radius, spray, quat, lens, h, w) | damp | frothy).nonzero()[:, 0]
    vel = torch.zeros(n, 3, device=dev) if vel is None else vel
    foamy = getattr(cloud, "foam", None) is not None and cloud.boat is not None
    lumps = balls(cloud) if len(busy) else None
    rows = max(1, int(2.4e7 if dev.type == "cuda" else 1e7) // (h * w * (4 if lumps is not None and lumps.specks == 1 else LAYERS)))
    for ids in busy.split(rows) if len(busy) else ():
        clean = (rgb[ids].float() / 255) ** GAMMA
        light = _sky(clean, far[ids]) if sky is None else torch.as_tensor(sky, device=dev, dtype=torch.float32).expand(n, 3)[ids]
        white = _foam(cloud, ids, pos[ids], far[ids], quat_to_matrix(quat[ids].float()), lens) if foamy else None
        if foamy:
            clean = clean + white[..., None] * (cfg.sky * 0.85 * light[:, None, None] - clean)
        through, back = _air(cloud, lumps, ids, pos[ids], vel[ids], far[ids], quat_to_matrix(quat[ids].float()), lens, cfg)
        shade = (back / (1 - through).clamp_min(1e-6) / cfg.sky).clamp(0, 1)[..., None]
        cool = shade + (1 - shade) * torch.tensor([0.72, 0.9, 1.0], device=dev)                 # dim spray is lit through water
        seen = clean * through[..., None] + back[..., None] * light[:, None, None] * cool
        lost[ids] = drawn[ids] = 1 - through
        touched = (drawn[ids] > 0) | (back > 0)
        if foamy:
            touched = touched | (white > 0)
        if bool(damp[ids].any()):
            seen, share = glass._show(seen, ids)
            wet[ids] = share
            touched = touched | (share > 0)
        new = seen.clamp(0, 1) ** (1 / GAMMA) * 255
        new = new.round().to(rgb.dtype) if not rgb.is_floating_point() else new.to(rgb.dtype)
        out[ids] = torch.where(touched[..., None], new, rgb[ids])
    return SprayView(out, lost, wet, drawn)


def _in_view(to, radius, spray, quat, lens, h, w):
    """[N] may any spray be in the picture? The puffs against the four sides of the view."""
    size = radius.float()
    c, (fx, fy, cx, cy) = to.float() @ quat_to_matrix(quat.float()), lens                       # forward, left, up
    size = size * 3                                                                             # pieces reach over the edge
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


def _air(cloud, lumps, ids, eye, move, far, turn, lens, cfg):
    """-> [N, H, W] share of the light that gets through the spray, and the light the spray gives back in units of the sky. Every ball of the
    cloud is drawn as a few specks, more of them the larger it looks, each a short line along its way."""
    (n, h, w), (fx, fy, cx, cy), dev = far.shape, lens, far.device
    f = (fx * fy) ** 0.5
    axes = torch.stack([-turn[..., 1], -turn[..., 2], turn[..., 0]], -1)                        # [N, 3, 3] world from camera: right, down, ahead
    to, size, deep = (lumps.pos[ids] - eye[:, None, None]).float(), lumps.radius[ids].float(), lumps.depth[ids].float()
    here, each = to @ axes[:, None], size.shape[2]
    z = here[..., 2]
    edge = 3 * size + 0.05 * z.abs()
    on = (deep > 0) & (z > 0.03) & (here[..., 0] > (-cx / fx) * z - edge) & (here[..., 0] < (w - cx) / fx * z + edge) \
        & (here[..., 1] > (-cy / fy) * z - edge) & (here[..., 1] < (h - cy) / fy * z + edge)
    b, p, l = on.nonzero(as_tuple=True)
    layers = LAYERS if lumps.specks > 1 else 4
    store = torch.zeros(n * h * w * layers, 2, device=dev)
    if len(b):
        r, to, z = size[b, p, l], to[b, p, l], z[b, p, l]
        speed = (cloud.vel[ids] - move[:, None]).float()[b, p]
        way = cloud.vel[ids].float()[b, p]
        way = way / way.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        area = deep[b, p, l] * 2 / 3 * math.pi * r ** 2                                         # [m^2] of light the ball takes
        one = math.pi / 2 * cloud.drop[ids].float()[b, p] ** 2
        light = _lit(cloud, ids, eye, to, b, cfg)
        kind = cloud.kind[ids][b, p] if hasattr(cloud, "kind") else p
        light = light * torch.exp(cfg.glint * (_dice(dev)[(kind * 31 + l) % 65536, 4] + _dice(dev)[kind * 17 % 65536, 3]) / 3)
        if lumps.specks == 1:                                                                   # for training: every ball one soft spot
            v = (speed[:, None] @ axes[b])[:, 0] * cfg.exposure
            _lines(store, b, (to[:, None] @ axes[b])[:, 0], z, v, 0.7 * r, torch.minimum(area, 1.15 * SMOOTH * r ** 2), light, far, lens, cfg, 2.2)
            b = b[:0]
        many = (r * f / z / (SPECK * min(max(500 / w, 1.0), 4.0))).square().clamp(1, lumps.specks).round().long()
        if lumps.haze:
            many = torch.where(l == 0, 1, many)                                                 # smooth
        for part in _parts(many if len(b) else many[:0], CHUNK.get(dev.type, CHUNK["cpu"]) // 16):
            m = many[part]
            q = torch.repeat_interleave(torch.arange(part.start, part.stop, device=dev), m)
            j = torch.arange(len(q), device=dev) - (m.cumsum(0) - m)[q - part.start]
            key = (cloud.kind[ids][b, p][q] * each + l[q]) * SPECKS + j if hasattr(cloud, "kind") else p[q] * 977 + l[q] * SPECKS + j
            g = _dice(dev)[(key * 7919) % 65536]                                                # the same specks in every picture
            fine = (many[q] > 1) | (l[q] > 0) | (not lumps.haze)
            thread = _dice(dev)[((key // SPECKS) * 104729 + 11) % 65536, :3]                    # a piece is a shred: long one way, thin the others
            u = (0.35 * g[:, :3] + 0.75 * g[:, 4:] * thread / thread.norm(dim=-1, keepdim=True).clamp_min(1e-3)) * fine[:, None]
            off = r[q, None] * (u + (u * way[q]).sum(-1, keepdim=True) * way[q])
            loose = _dice(dev)[(key * 31 + 5) % 65536]                                          # most have left their piece: they fill the puff
            far_ = cloud.radius[ids].float()[b, p][q, None] * 0.35 * (loose[:, :3] + 1.5 * (loose[:, :3] * way[q]).sum(-1, keepdim=True) * way[q])
            off = torch.where((fine & (loose[:, 3] > LOOSE))[:, None], far_, off)
            c = ((to[q] + off)[:, None] @ axes[b[q]])[:, 0]
            uneven = torch.exp((0.8 * g[:, 3] - 0.32) * fine)
            a, zz = area[q] / m[q - part.start] * uneven, c[:, 2].clamp_min(0.03)
            wide = 0.55 * r[q] / m[q - part.start].sqrt() * uneven.sqrt()
            wide = torch.where(fine, torch.minimum(wide, BROAD * zz.clamp(max=1.0) + one[q] ** 0.5 / 3), wide)
            a = torch.minimum(a, THICK * 2 * math.pi * wide ** 2)                               # more hides nothing more
            v = (speed[q][:, None] @ axes[b[q]])[:, 0] * cfg.exposure + 2 * wide[:, None] * (way[q][:, None] @ axes[b[q]])[:, 0]
            _lines(store, b[q], c, zz, v, wide, a, light[q] * torch.exp(cfg.glint * g[:, 4]), far, lens, cfg)
            # what the specks leave open, though the ball would hide it: drops too fine to be seen one by one
            left = torch.minimum(area[part], SMOOTH * r[part] ** 2) - torch.zeros_like(r[part]).index_add_(0, q - part.start, a)
            some = (left > 1e-3 * r[part] ** 2) & ((l[part] > 0) | (not lumps.haze))
            if bool(some.any()):
                k = some.nonzero()[:, 0] + part.start
                c = (to[k][:, None] @ axes[b[k]])[:, 0]
                _lines(store, b[k], c, z[k], (speed[k][:, None] @ axes[b[k]])[:, 0] * cfg.exposure, 0.9 * r[k], left[some], light[k], far, lens, cfg)
    store = store.view(n, h, w, layers, 2)
    clear, back = torch.ones(n, h, w, device=dev), torch.zeros(n, h, w, device=dev)             # a loop: cumsum is slow on the GPU
    for k in range(layers):
        thick, lit = store[:, :, :, k].unbind(-1)
        back = back + clear * lit * torch.where(thick > 1e-6, -torch.expm1(-thick) / thick.clamp_min(1e-6), 1.0)
        clear = clear * torch.exp(-thick)
    return clear, back


def _lace(dev):
    """[1024, 1024] of a pattern that repeats: each value 0-1 equally often, low along the threads of a net, as old foam lies."""
    key = f"lace{dev}"
    if key not in _tables:
        g, size, f = torch.Generator().manual_seed(4), 1024, torch.fft.fftfreq(1024) * 1024
        k, out = torch.hypot(*torch.meshgrid(f, f, indexing="ij")), 0.0
        for waves, high in ((5, 1.0), (12, 0.8), (28, 0.5), (70, 0.25)):
            n = torch.fft.ifft2(torch.fft.fft2(torch.randn(size, size, generator=g)) * torch.exp(-((k / waves).clamp_min(1e-3).log() / 0.4) ** 2)).real
            out = out + high * (n / n.std()).abs()
        rank = torch.empty(size * size)
        rank[out.flatten().argsort()] = torch.arange(size * size) / size ** 2
        _tables[key] = rank.view(size, size).to(dev)
    return _tables[key]


def _foam(cloud, ids, eye, far, turn, lens):
    """[N, H, W] share of each pixel that shows white water: SprayCloud.foam on the surface, never on the boat."""
    (n, h, w), (fx, fy, cx, cy), dev = far.shape, lens, far.device
    y, x = torch.meshgrid((torch.arange(h, device=dev) + 0.5 - cy) / fy, (torch.arange(w, device=dev) + 0.5 - cx) / fx, indexing="ij")
    ray = torch.stack([torch.ones_like(x), -x, -y], -1).view(-1, 3)
    near = far < FAR
    at = (ray[None] @ turn.transpose(1, 2)) * torch.where(near, far, 1.0).view(n, -1, 1) + eye.float()[:, None]                # [N, pixels, 3]
    boat, rows = cloud.boat[0][ids], cloud.boat[1][ids].float()
    off = at - boat.float()[:, None]
    high, (a, b, c, d) = off[..., :2] / 8, cloud.level[ids].float().unbind(-1)
    level = (a + b + c + d)[:, None] / 4 + (a - b)[:, None] * high[..., 0] + (c - d)[:, None] * high[..., 1]
    hull, own = cloud.hull, off @ rows.transpose(1, 2) + off.new_tensor(cloud.hull.com)          # hull frame: z from the still water line
    aboard = (own[..., 0].abs() < hull.length / 2 + 0.02) & (own[..., 1].abs() < hull.breadth(own[..., 0]) / 2 + 0.02) \
        & (own[..., 2] < hull.freeboard + hull.bow_rise(own[..., 0]) + 0.02) & (own[..., 2] > -hull.draft)
    ok = near.view(n, -1) & ~aboard & (off[..., :2].abs().amax(-1) < (cloud.foam.shape[1] / 2 - 5) * ROOM) & ((at[..., 2] - level).abs() < 0.8)
    side, cell = cloud.foam.shape[1], ROOM
    spot = at[..., :2] - cloud.drift[ids].float()[:, None]
    q = spot / cell - 0.5
    low, row, cover = q.floor(), ids[:, None], 0.0
    for i in ((0, 0), (1, 0), (0, 1), (1, 1)):
        c = low + q.new_tensor(i)
        j = torch.remainder(c, side).long().clamp(0, side - 1)
        cover = cover + cloud.foam[row, j[..., 0], j[..., 1]] * (1 - (q - c).abs()).prod(-1)
    lace = _threads(_lace(dev), spot / NET)
    froth = _threads(_lace(dev), spot / (0.31 * NET))                                           # the same net, finer: bubbles
    blur = (0.35 + 20 * far.view(n, -1).clamp(max=FAR) / (fx * NET)).clamp(max=1.5)              # far off its threads run together
    share = -torch.expm1(-cover)
    alpha = ((share * (1 + blur / 2) - 0.75 * lace - 0.25 * froth) / blur + 0.3).clamp(0, 1) * (share / 0.1).clamp(max=1.0) * ok
    return (alpha * (0.95 - 0.35 * froth)).view(n, h, w)


def _threads(net, at):
    """The pattern at `at` [.., 2], one repeat long 1; smooth between its points."""
    size = net.shape[0]
    q = at * size - 0.5
    low, out = q.floor(), 0.0
    for i in ((0, 0), (1, 0), (0, 1), (1, 1)):
        c = low + q.new_tensor(i)
        j = torch.remainder(c, size).long().clamp(0, size - 1)
        out = out + net[j[..., 0], j[..., 1]] * (1 - (q - c).abs()).prod(-1)
    return out


def _dice(dev):
    key = f"dice{dev}"
    if key not in _tables:
        _tables[key] = torch.randn(65536, 5, generator=torch.Generator().manual_seed(3)).clamp(-2.5, 2.5).to(dev)
    return _tables[key]


def _lit(cloud, ids, eye, to, b, cfg):
    """Light of the spray at the points `to` [M, 3] from the eyes of the boats b, the sky of the picture = 1: less the more spray lies above."""
    m, dev = len(ids), eye.device
    cells = torch.tensor(GRID, device=dev)
    low = torch.tensor([-GRID[0] * CELL / 2, -GRID[1] * CELL / 2, -2.5], device=dev)
    at = ((cloud.pos[ids] - eye[:, None]).float() - low) / CELL - 0.5
    shade = cloud.depth()[ids].float() * 2 / 3 * math.pi * cloud.radius[ids].float() ** 2 / CELL ** 2                  # [N, P] depth over one cell
    grid = torch.zeros(m * GRID[0] * GRID[1] * GRID[2], device=dev)
    base, row = at.floor(), torch.arange(m, device=dev)[:, None].expand(shade.shape)
    for corner in range(8):
        k = torch.tensor([corner & 1, corner >> 1 & 1, corner >> 2 & 1], device=dev)
        i = base + k
        weight = (1 - (at - i).abs()).prod(-1) * ((i >= 0) & (i < cells)).all(-1) * shade
        i = torch.minimum(i.clamp_min(0), cells - 1).long()
        grid.index_add_(0, (((row * GRID[0] + i[..., 0]) * GRID[1] + i[..., 1]) * GRID[2] + i[..., 2]).flatten(), weight.flatten())
    grid = grid.view(m, *GRID)
    total = grid.sum(-1, keepdim=True)
    below = grid.cumsum(-1) - grid / 2
    pair = torch.stack([total - below, below], 1)                                               # [N, 2, X, Y, Z]
    out = torch.zeros(len(to), 2, device=dev)
    where = ((to - low) / CELL / cells * 2 - 1)
    # one volume per boat: sampled boat by boat in one go, by laying the boats end to end
    x = ((where[:, 0] + 1) / 2 * GRID[0]).clamp(0.5, GRID[0] - 0.5) + b * GRID[0]
    flat = pair.permute(1, 0, 2, 3, 4).reshape(1, 2, m * GRID[0], GRID[1], GRID[2])
    spot = torch.stack([where[:, 2], where[:, 1], x / (m * GRID[0]) * 2 - 1], -1)
    out = F.grid_sample(flat, spot[None, None, None], align_corners=False, padding_mode="border")[0, :, 0, 0]
    return cfg.sky * (cfg.sea + (1 - cfg.sea) / (1 + cfg.dim * out[0]))


def _lines(store, b, c, z, v, wide, area, light, far, lens, cfg, out=3.0):
    """Draw specks: at c [M, 3], as wide as `wide` [m], moving v [m] while the shutter is open, taking `area` [m^2] of light each."""
    fx, fy, cx, cy = lens
    (h, w), dev, f = far.shape[1:], far.device, (fx * fy) ** 0.5
    x, y = c[:, 0] / z * fx + cx, c[:, 1] / z * fy + cy
    dx = torch.stack([(v[:, 0] - c[:, 0] / z * v[:, 2]) * fx, (v[:, 1] - c[:, 1] / z * v[:, 2]) * fy], -1) / z[:, None]
    long_ = dx.norm(dim=-1)
    e = dx / long_.clamp_min(1e-6)[:, None]
    long_ = long_.clamp(1e-3, 0.25 * w)
    s = (0.35 ** 2 + (f / z * wide) ** 2 + (f / z * cfg.pupil / 4) ** 2).sqrt()                  # [px] pixel, speck and focus together
    reach = (e.abs() * long_[:, None] / 2 + out * s[:, None]).ceil()
    mid, full = torch.stack([x, y], -1), torch.tensor([w, h], device=dev)
    lo = torch.minimum((mid - reach).floor().clamp_min(0), full).long()
    hi = torch.minimum((mid + reach + 1).ceil().clamp_min(0), full).long()
    count = (hi - lo).clamp_min(0).prod(-1)
    for part in _parts(count, CHUNK.get(dev.type, CHUNK["cpu"])):
        k, px, py = _boxes(lo[part], hi[part])
        k = k + part.start
        front = z[k] < far[b[k], py, px]
        k, px, py = k[front], px[front], py[front]
        rx, ry = px + 0.5 - x[k], py + 0.5 - y[k]
        a, across, l, t = rx * e[k, 0] + ry * e[k, 1], ry * e[k, 0] - rx * e[k, 1], long_[k], s[k] * 2 ** 0.5
        line = (torch.erf((a + l / 2) / t) - torch.erf((a - l / 2) / t)) / (2 * l)
        depth = area[k] * (f / z[k]) ** 2 * line * torch.exp(-(across / t) ** 2) / (t * math.sqrt(math.pi))
        _layer(store, (b[k] * h + py) * w + px, z[k], depth, depth * light[k], store.shape[0] // far.numel())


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
        self.haze = (self.haze + cover).clamp(max=MISTED)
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
            count = 24 if w >= 400 else 8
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
        far = picture.mean((2, 3), keepdim=True)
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
