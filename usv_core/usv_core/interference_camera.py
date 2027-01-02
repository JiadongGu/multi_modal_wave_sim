"""Spray in a camera's picture: the cloud of interference.py in front of it, and the water that lands on its lens.

    view = through_spray(rgb, depth, pos, quat, K, cloud, vel)                      # spray in the air only
    glass = LensWater(num_boats, K, (width, height))                                # water on the lens: one state per boat
    glass.step(cloud, pos, quat, vel, dt, wind)                                     # after every cloud.step; rain=10: mm/h on level ground
    view = through_spray(rgb, depth, pos, quat, K, cloud, vel, glass=glass)
    LensWater(..., CameraCfg.weather("tracked"))                                    # rain, wind on the drops, softer light: videos ("noise": training)
    view.rgb                the degraded pictures; the clean ones stay with the caller
    view.lost, view.wet     the truth per pixel: share of light the spray takes, share of it that came through water on the lens

Pictures as Isaac Lab's camera gives them: rgb [N, H, W, 3] 0-255, distance_to_image_plane [N, H, W, (1)] in metres (inf: sky), K the
intrinsic matrix [3, 3] (or [N, 3, 3]; one lens for all boats). pos [N, 3] and quat [N, 4] (x, y, z, w; x forward, z up) of the camera
in the frame of cloud.pos: subtract the env origins first. vel: the camera's own velocity [m/s], with what the boat's turning adds to it
(lin_vel + ang_vel x arm): a camera 1.6 m above a boat that pitches at 20 deg/s moves at 0.6 m/s. A picture without spray comes back bit for bit.

The aim is a picture that looks like spray; it was set by eye against clips from boats, not measured.
Pieces. Every ball of the cloud (SprayCloud.balls, what the lidar sees too) is drawn as specks: more of them the larger it looks (SPECK), at
most as broad as a thick drop (BROAD), each a line along its way while the shutter is open (`exposure`). Some lie in their piece, drawn out
like a shred, some anywhere in the puff (LOOSE). What a ball hides beyond its specks is a smooth spot: drops too fine to be seen one by one.
The places are fixed numbers of each puff, so a speck flies on from picture to picture and the same cloud always gives the same picture.
`lost` is what this picture loses. It agrees with the lidar's loss on the same rays within about 20 % of the whole picture, not ray by ray
(source "beams"; with "wedge" the camera loses 1.23-1.40 times as much).
Balls are cut by a surface at their middle, not through it. With `specks` = 1 in the cloud (SprayCfg.light) each ball is one smooth spot.
Light. Spray is white: `sky` times the sky of the picture, less the more spray lies above it (`dim`, never under `sea`), and bluer there.
White water. Where the cloud keeps it (SprayCloud.foam) it is painted on the water: only on points of the picture that lie near the surface and
not on the boat, in the pattern of a net that wears away as the cover falls. The lidar does not know of it.

Water on the lens. A puff that sweeps over the glass leaves there the drops that were in its path: drops per m^3 x area x way, drawn at
random. Drops from FINE up are kept one by one as caps of a sphere; finer ones wet the glass as a haze. Caps that touch merge. Then
  run       a cap holds while rho g V sin(tilt) < surface tension x width x (cos receding - cos advancing) (Furmidge; the factor is 1 in [1]),
            beyond that it runs at 0.009 (surface tension / viscosity) (Bo - Bo at the limit), Bo = rho g sin(tilt) V^(2/3) / tension [2]
  dry       rho dV/dt = -pi a D (1 - humidity) c (0.27 theta^2 + 1.30) x ventilation, a: base radius (Hu & Larson 2002, seen only quoted),
            ventilation 1 + 0.3 sqrt(Re) Sc^(1/3) as for a drop in the open (Ranz & Marshall)
  seen      the pupil looks at a distant point through a disc of glass as wide as itself. The share of it under water shows the scene
            through the curved surface (Snell), turned by up to 13 deg (42 if coated) at the rim: soft if the glass is near the pupil,
            sharper further off (default: 1 mm and 40 mm, both by eye, within the range of small cameras).
Rain. Sizes exp(-4.1 R^-0.21 D) at R mm/h (Marshall & Palmer), fall 9.65 - 10.3 exp(-0.6 D) m/s (Atlas; D in mm), scaled so that R lands on
level ground; it moves with the wind. It lands like spray does: as fast as it flies into the glass, seen from the camera, nothing from behind.
A glass sees 100 drops a second in heavy rain, so drops under BIG = 1.5 mm are a depth of water per cell (`film`) and are drawn as a pattern: 16
stages of a glass that fills with random drops which merge, worked out once (_stages). When it is full (0.08 mm, 37 % covered), drops start to run
from there. How much lands, stays and leaves is alike for the two ways to draw it (CameraCfg.drops):
  tracked   larger drops one by one: they merge, run, take the small ones on their way along and leave a trail
  noise     fixed random numbers per boat: the pattern, and one big drop per 200 mm^2 that sits for some seconds and slides when water runs off.
            Size, softness and cover differ from boat to boat (`vary`). Nothing is searched or merged; what weight and wind together move goes,
            the largest first, and wipes small ones. Over 20 % more cover than `tracked` in 13-18 m/s from 30-60 deg off the bow in heavy rain
            and on a full glass when the wind turns (up to 1.65 x); see docs/PERCEPTION_SPRAY_CAMERA.md
A hit renews the glass where it lands (`renew`, with `drops` only). A hit is, for each cell of 2.5 mm, FLOOD = 0.02 mm of the spray's water within
AT_ONCE = 0.1 s, or the splat of one drop from BIG up, of rain too: half as wide as it spreads, drop x We^(1/4) / 2. Such a cell is under a sheet of
water at once: `_veiled`, the formula that was set for a wave over the camera, less strong: FULL = 0.15 mm thick, thinning as the root of time, open
where it is under OPENS, the upper edge first, gone after some 0.4 to 1.5 s (a splat 0.2 s). Waves run down it and turn the light, thick water blurs
(noise: always, and one set of waves in place of two), so edges wobble and smear and a bow is still a bow; always straight down the picture, also if
the boat rolls. What shows then are other drops: another part of the pattern, the large ones elsewhere in what was hit. A large drop is swept away
only if the sheet hides all of it, and only to a place where it is hidden too, so none is seen to jump or to appear: after a strong hit nearly all
of them are elsewhere, after one that takes 0.6 of the glass a sixth; in rain, whose splats are small, nearly none: there they go and come by running,
merging and growing. Cells that were not hit keep theirs. No water is won or lost, and once the sheet is gone as much is covered as without. Which
cells: a random field per burst (0.4 to 1.6 x the mean, some 2 cm from one shred to the next), so a weak hit takes a part of the glass and a strong
one all of it. Random numbers hang on the boat and its own steps alone. All by eye. Rain from ahead at 13 m/s renews
the small drops of 0.8 of a glass in 10 s at 50 mm/h, of 0.6 in 30 s at 10, of 0.1 in 30 s at 2.
Wind on the drops (`drag`): drag 1/2 rho C S a^2 u^2 on the front S a^2 of a cap, together with gravity along the glass. C = 0.36: from [1], whose
fitted force for wind-driven drops is 0.125 rho u^2 x width x height at 51 deg. It equals the weight of the largest drop that holds at 12 m/s.
Light (`veil`): a curved drop also gathers light from all around: a share of the picture's mean light, the sun not counted. By eye.
Sun. Given light instead of a picture (through_spray(light=True)), a drop that bends the way towards the sun or its path shows it: a white blob near
them, now and then a second sun, grey further off, and no veil over the rest, as in five clips from small boats.
Pupil, glass distance, humidity and angles are settings. Contact angles: 40 / 10 deg by default (16-67 advancing read for glass; receding
8 on aluminium [1]: our range 5-30), a drop at rest 0.8 of the first [1]; `coated` 109 / 88 (a silanised slide, seen quoted). `wiper`: the
glass is dry again every so many seconds.

Read, the parts used: [1] White & Schmucker 2020, arXiv 2009.04059. [2] Le Grand et al. 2005, J. Fluid Mech. 541 (slopes 0.0067-0.011, oils;
water is our extrapolation). From memory, not looked up: the rain formulas. Seen quoted only: Raindrop Clarity, 2407.16957 (drops are blurred when the background is sharp).
NOT modelled: sparkle of the spray in the sun, rainbows; the clear sheet at the hull before it breaks; drops turning the scene upside down in
the air; blur by the boat's own turning; splashing on the glass, salt left behind and washed off; water falling from the rim; a housing that air
and mist flow around, so also the wind that a glass facing it sends to its edges, and lee behind the boat's own house; how a sheet of water on
the glass flows (it only breaks up); drops pushed ahead of a hit; pinning against wind that is 1.8 times that against weight [1]; what lies outside the picture (the edge is repeated). Without
CameraCfg.weather: also wind pushing drops, uneven outlines, light from all around. Rain in the air: interference_air.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F

from .constants import GRAVITY
from .conventions import quat_to_matrix
from .interference import AIR_VISCOSITY, CELL as FOAM_CELL, balls, outline

LAYERS, REACH = 8, (0.3, 12.0)                          # [m] the spray is sorted into so many layers, for what hides what
FAR, NET = 25.0, 2.5                                    # [m] foam is drawn up to here; size of its pattern
SPECK, SPECKS = 0.8, 400                                # [px] radius of a ball drawn as one speck, up to 4 x in pictures under 500 wide; most specks of a ball
BROAD = 0.0015                                          # [m] half the breadth of the largest speck: a thick drop or a shred of a sheet
SMOOTH = 3.0                                            # [ball radius^2] light a ball takes at most, specks and all
LOOSE = 0.25                                            # two specks in five lie anywhere in the puff, the others in their piece
THICK = 1.1                                             # deepest a speck is drawn
PATH = 8.0                                              # brightest the sun's path is in a drop, if the sun is given apart
GRID, CELL = (40, 40, 16), 0.25                         # cells around the camera, and their size [m], for the light from above
GAMMA = 2.2                                             # pictures to light and back
WHITE, SOFT = 1.0, math.radians(2.5)                    # light: more than this is the sun or its mirror image, which drops show no sharper than SOFT
CHUNK = {"cuda": 16_000_000, "cpu": 2_000_000}          # pixel-puff pairs looked at together
FINE = 3e-4                                             # [m] smaller drops wet the glass as a haze
MISTED = 0.25                                           # most haze a glass holds: then the fine drops have run together
LANDING = 12                                            # drops a step may add to a lens; more land as larger ones
TENSION, WATER, VISCOSITY = 0.073, 1025.0, 1.07e-3      # [N/m], [kg/m^3], [Pa s] sea water near 18 C
VAPOUR, SPREAD = 0.0128, 2.5e-5                         # [kg/m^3] in saturated air at 15 C, [m^2/s]
INDEX = 1.34                                            # refraction, sea water
AIR = 1.2                                               # [kg/m^3]
BIG = 1.5e-3                                            # [m] rain drops from here up are kept one by one, smaller ones as a pattern
HEAVY, WIPE, CROWD = 0.3, 1.1, 0.3                      # noise: water the big drops hold / the small ones; part of the glass's height a drop that
                                                        # runs off has wiped, as wide as it is; water on its way down / full, where running drops
                                                        # begin to join: all three set so that it covers what `tracked` does
COARSE, PARTS = 2, 1                                    # noise, to be cheap: nodes as wide as the opening of the lens / this, big drops looked through by so many parts
CLASSES = 12                                            # noise: sizes the big drops are sorted in: a rising wind takes the largest first
SLIDE = 0.8                                             # noise: a big drop sits for this part of its round, then slides
TRAIL = 0.15                                            # share of the small drops' water that stays behind one that runs over them
BLURS = (0.5, 0.75, 1.0, 1.25, 1.5)                     # noise: the pattern is ready for these openings of the lens (x pupil)
PATCH, TILE, LEVELS = 2.5e-3, (0.064, 0.048), 16        # [m] cells of the pattern's water; [m] its picture, repeated; stages of filling
FLOOD, AT_ONCE = 2e-5, 0.1                              # a hit: this much water on a cell [m] within about so long [s]. By eye; 50 mm/h of rain: 1.4e-6
FULL, THINS, SPLAT = 0.15, 400.0, 8.0                   # [mm] a sheet at the hit; [1/mm^2/s] how fast a sheet thins: 1/h^2 grows evenly (the film's law gives 470 for 2 cm of
                                                        # glass); that of one large drop so many times faster
OPENS, DRY = 0.05, 0.04                                 # [mm] a sheet thinner than this is open; and then gone
TRIES = 4                                               # places looked at for a large drop that is swept away
AGAIN = 0.07                                            # [mm] a thinner sheet has broken up so far that a new hit makes new drops
BEND = 0.4                                              # light turned by a sheet / (its thickness [mm] x slope of its waves [1/mm]), by eye: more reads as marbled paper
BLURS_AT = 0.15                                         # [mm] a sheet of 0.85 x this is as blurred as it gets
RUNS = 0.1                                              # [m/s] its waves run down the glass

LIMITS = {"exposure": (0.0, 0.1), "pupil": (1e-4, 0.05), "glass": (1e-3, 1.0), "sky": (0.1, 4.0), "sea": (0.0, 1.0), "dim": (0.0, 10.0), "glint": (0.0, 1.0),
          "advancing": (5.0, 150.0), "receding": (1.0, 150.0), "humidity": (0.0, 1.0), "wiper": (0.0, math.inf),
          "drag": (0.0, 2.0), "veil": (0.0, 1.0), "uneven": (0.0, 0.2), "vary": (0.0, 0.5)}


_tables: dict = {}


@dataclass
class CameraCfg:
    glint: float = 0.2                                  # how much the light of single specks differs
    exposure: float = 3e-3                              # [s] daylight: 1/4000 in the sun to 1/250 under cloud
    pupil: float = 1e-3                                 # [m] opening of the lens; small cameras 1-3 mm
    glass: float = 0.04                                 # [m] from the pupil to the outer glass of the housing; 5-40 mm
    sky: float = 1.0                                    # light of white spray / of the sky in the picture: by eye (mean upper sky:
                                                        # 1 for an even sky, 2.3 under cloud, CIE overcast against its horizon)
    dim: float = 0.04                                   # how fast spray darkens below other spray
    sea: float = 0.35                                   # least light left deep under other spray, by eye
    advancing: float = 40.0                             # [deg] contact angles of water on the glass
    receding: float = 10.0
    coated: bool = False                                # water-repellent: 109 / 88 deg instead
    humidity: float = 0.8
    wiper: float = 0.0                                  # [s] between wipes; 0: none
    slots: int = 32                                     # drops kept on each lens
    drag: float = 0.0                                   # wind pushing drops along the glass: drag coefficient on their front; 0: off
    veil: float = 0.0                                   # light from all around in a drop, as a share; 0: off
    drops: str | None = None                            # "tracked": large ones one by one, small ones as a pattern, for videos; "noise": fixed
                                                        # random drops that fill, dry and now and then slide, for training; None: all one by
                                                        # one (32), and "tracked" from the first rain on
    vary: float = 0.3                                   # noise: how far size, softness and cover differ from boat to boat (1 +- this)
    uneven: float = 0.0                                 # how far the outline of a drop is from a circle; 0: a circle
    renew: bool = True                                  # with `drops`: a hit sweeps the drops away and leaves others; False: the same ones again

    def __post_init__(self) -> None:
        if self.coated:
            self.advancing, self.receding = 109.0, 88.0
        for name, (lo, hi) in LIMITS.items():
            if not lo <= getattr(self, name) <= hi:
                raise ValueError(f"{name} must be within {lo:g} to {hi:g}, got {getattr(self, name)}")
        if self.receding > self.advancing or self.slots < LANDING:
            raise ValueError(f"receding must not exceed advancing, and slots must be at least {LANDING}")

        if self.drops not in (None, "tracked", "noise"):
            raise ValueError(f'drops must be "tracked", "noise" or None, got {self.drops!r}')

    @classmethod
    def weather(cls, drops: str = "tracked", **kw) -> "CameraCfg":
        """With all that rain and wind do to the drops. drops: "tracked" for videos, "noise" for training."""
        return cls(drops=drops, **{"drag": 0.36, "veil": 0.25, "uneven": 0.1, **kw})


class SprayView(NamedTuple):
    rgb: torch.Tensor                                   # [N, H, W, 3], type as given
    lost: torch.Tensor                                  # [N, H, W] share of the light taken by spray in the air, as for the lidar
    wet: torch.Tensor                                   # [N, H, W] share of the light that came through water on the lens


def _lens(K) -> tuple[float, float, float, float]:
    K = torch.as_tensor(K)
    K = K[0] if K.dim() == 3 else K
    return tuple(float(K[i]) for i in ((0, 0), (1, 1), (0, 2), (1, 2)))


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
def through_spray(rgb, depth, pos, quat, K, cloud, vel=None, cfg: CameraCfg | None = None, glass: "LensWater | None" = None,
                  sky=None, light: bool = False, sun=None, sea=None) -> SprayView:
    """See the top of the file. light: rgb is not a picture but light, linear, 1 about white and the sun far over it, and comes back as such. sun:
    the way to it [N, 3] and its light on a square metre facing it [N, 3], for the drops on the glass, which also show it from outside the picture.
    sea [N, H, W]: where the picture shows water, for the white water on it; None: near the surface and not in the hull, which paints a deck house. sky: light of the sky, linear rgb 0-1, [3] or [N, 3]; None: taken from the picture (its sky, or where it is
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
    frothy = cloud.foam.amax((1, 2)) > 0.02 if getattr(cloud, "foam", None) is not None else torch.zeros_like(damp)
    airy = _in_view(cloud.pos - pos[:, None], cloud.radius, spray, quat, lens, h, w) | frothy
    busy = airy.nonzero()[:, 0]
    vel = torch.zeros(n, 3, device=dev) if vel is None else vel
    if sun is not None:                                                                         # as the camera sees it: right, down, ahead
        to = (sun[0].float()[:, None] @ quat_to_matrix(quat.float()))[:, 0]
        sun = torch.stack([-to[:, 1], -to[:, 2], to[:, 0]], -1), sun[1].float()
    foamy = getattr(cloud, "foam", None) is not None
    lumps = balls(cloud) if len(busy) else None
    rows = max(1, int(2.4e7 if dev.type == "cuda" else 1e7) // (h * w * (4 if lumps is not None and lumps.specks == 1 else LAYERS)))
    for ids in busy.split(rows) if len(busy) else ():
        clean = rgb[ids].float() if light else (rgb[ids].float() / 255) ** GAMMA
        bright = _sky(clean.clamp(max=WHITE), far[ids]) if sky is None else torch.as_tensor(sky, device=dev, dtype=torch.float32).expand(n, 3)[ids]
        white = _foam(cloud, ids, pos[ids], far[ids], quat_to_matrix(quat[ids].float()), lens, None if sea is None else sea[ids]) if foamy else None
        if foamy:
            clean = clean + white[..., None] * (cfg.sky * 0.85 * bright[:, None, None] - clean)
        through, back = _air(cloud, lumps, ids, pos[ids], vel[ids], far[ids], quat_to_matrix(quat[ids].float()), lens, cfg)
        shade = (back / (1 - through).clamp_min(1e-6) / cfg.sky).clamp(0, 1)[..., None]
        cool = shade + (1 - shade) * torch.tensor([0.9, 0.97, 1.0], device=dev)                 # dim spray is lit through water
        seen = clean * through[..., None] + back[..., None] * bright[:, None, None] * cool
        lost[ids] = 1 - through
        touched = (lost[ids] > 0) | (back > 0)
        if foamy:
            touched = touched | (white > 0)
        if bool(damp[ids].any()):
            seen, share = glass._show(seen, ids, sun)
            wet[ids] = share
            touched = touched | (share > 0)
        out[ids] = torch.where(touched[..., None], seen.to(rgb.dtype), rgb[ids]) if light else _paint(seen, touched, rgb[ids])
    only = (damp & ~airy).nonzero()[:, 0]                                                       # water on the lens and none in the air: most boats in rain
    for ids in only.split(max(1, 4 * rows)) if len(only) else ():
        here = rgb[ids]
        if light:
            seen, share = glass._show(here if glass.noise and dev.type == "cuda" else here.float(), ids, sun)
            wet[ids], out[ids] = share.float(), seen.to(rgb.dtype)
            continue
        if glass.noise:                                                                         # squares and half floats: much cheaper, 8 bits all the same
            half = here.half() if dev.type == "cuda" and not here.is_floating_point() else here.float()
            seen, share = glass._show((half / 255).square(), ids)
        else:
            seen, share = glass._show((here.float() / 255) ** GAMMA, ids)
        wet[ids], out[ids] = share.float(), _paint(seen, share > 0, here, 2 if glass.noise else GAMMA)
    return SprayView(out, lost, wet)


def _paint(seen, touched, rgb, gamma=GAMMA):
    new = (seen.clamp(0, 1).sqrt() if gamma == 2 else seen.clamp(0, 1) ** (1 / gamma)) * 255
    new = new.round().to(rgb.dtype) if not rgb.is_floating_point() else new.to(rgb.dtype)
    return torch.where(touched[..., None], new, rgb)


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
    """[N, 3] light of the sky in each picture: as bright as its open sky on average, in the colour of the brightest part of it, where the sun is or
    shines through; without sky, the brightest of 8 x 8 blocks."""
    open_ = (far >= 1e3).float()[..., None]
    count = open_.sum((1, 2))
    blocks = F.adaptive_avg_pool2d(clean.permute(0, 3, 1, 2), 8).flatten(2)
    bright = blocks.gather(2, blocks.mean(1, keepdim=True).argmax(2, keepdim=True).expand(-1, 3, 1))[..., 0]
    gray = clean.mean(-1, keepdim=True)
    near = open_ * (gray / (gray * open_).amax((1, 2), keepdim=True).clamp_min(1e-3)).clamp(max=1.0) ** 12
    tint = ((clean * near).sum((1, 2)) / (gray * near).sum((1, 2)).clamp_min(1e-9)) ** 0.5      # half way to white, as in two clips
    return torch.where(count >= 0.005 * far[0].numel(), (gray * open_).sum((1, 2)) / count.clamp_min(1.0) * tint, bright)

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
        light = _lit(cloud, ids, eye, to, b, cfg, 1 if lumps.specks > 1 else 2)
        kind = cloud.kind[ids][b, p] if hasattr(cloud, "kind") else p
        light = light * torch.exp(cfg.glint * (_dice(dev)[(kind * 31 + l) % 65536, 4] + _dice(dev)[kind * 17 % 65536, 3]) / 3)
        if lumps.specks == 1:                                                                   # for training: every ball one soft spot
            v = (speed[:, None] @ axes[b])[:, 0] * cfg.exposure
            _lines(store, b, (to[:, None] @ axes[b])[:, 0], z, v, 0.7 * r, torch.minimum(area, 1.35 * SMOOTH * r ** 2), light, far, lens, cfg, 2.2)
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
            at = to[q] + off
            if hasattr(cloud, "keep_out"):                                                      # nor do they show inside the boat
                at = (cloud.keep_out(ids[b[q]], p[q], at + eye[b[q]].float(), torch.zeros_like(r[q])) - eye[b[q]]).float()
            c = (at[:, None] @ axes[b[q]])[:, 0]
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


def _foam(cloud, ids, eye, far, turn, lens, sea=None):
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
    half, deck = outline(hull, own[..., 0], own[..., 2] - 0.02)
    aboard = (own[..., 1].abs() < half + 0.02) & (own[..., 2] < deck + 0.14)                             # hatch and bollards stand on the deck
    ok = near.view(n, -1) & (~aboard if sea is None else sea.reshape(n, -1)) & (off[..., :2].abs().amax(-1) < (cloud.foam.shape[1] / 2 - 5) * FOAM_CELL) & ((at[..., 2] - level).abs() < 0.8)
    side, cell = cloud.foam.shape[1], FOAM_CELL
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


def _lit(cloud, ids, eye, to, b, cfg, coarse=1):
    """Light of the spray at the points `to` [M, 3] from the eyes of the boats b, the sky of the picture = 1: less the more spray lies above it."""
    m, dev, cell, room = len(ids), eye.device, CELL * coarse, [v // coarse for v in GRID]
    cells = torch.tensor(room, device=dev)
    low = torch.tensor([-room[0] * cell / 2, -room[1] * cell / 2, -2.5], device=dev)
    at = ((cloud.pos[ids] - eye[:, None]).float() - low) / cell - 0.5
    shade = cloud.depth()[ids].float() * 2 / 3 * math.pi * cloud.radius[ids].float() ** 2 / cell ** 2                  # [N, P] depth over one cell
    grid = torch.zeros(m * room[0] * room[1] * room[2], device=dev)
    base, row = at.floor(), torch.arange(m, device=dev)[:, None].expand(shade.shape)
    for corner in range(8):
        k = torch.tensor([corner & 1, corner >> 1 & 1, corner >> 2 & 1], device=dev)
        i = base + k
        weight = (1 - (at - i).abs()).prod(-1) * ((i >= 0) & (i < cells)).all(-1) * shade
        i = torch.minimum(i.clamp_min(0), cells - 1).long()
        grid.index_add_(0, (((row * room[0] + i[..., 0]) * room[1] + i[..., 1]) * room[2] + i[..., 2]).flatten(), weight.flatten())
    over = torch.tril(torch.ones(room[2], room[2], device=dev)) - 0.5 * torch.eye(room[2], device=dev)                # what lies above, and half of its own
    above = grid.view(-1, room[2]) @ over
    # one volume for all: the boats laid end to end
    where = (to - low) / cell / cells * 2 - 1
    x = ((where[:, 0] + 1) / 2 * room[0]).clamp(0.5, room[0] - 0.5) + b * room[0]
    spot = torch.stack([where[:, 2], where[:, 1], x / (m * room[0]) * 2 - 1], -1)
    out = F.grid_sample(above.view(1, 1, m * room[0], room[1], room[2]), spot[None, None, None], align_corners=False, padding_mode="border")[0, 0, 0, 0]
    return cfg.sky * (cfg.sea + (1 - cfg.sea) / (1 + cfg.dim * out))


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


def rain_drops(rate):
    """rate [N] mm/h -> diameters [B] m, fall speeds [B] m/s, drops per m^3 of air [N, B]: Marshall & Palmer's sizes, Atlas's fall speeds in the
    form of a formula, scaled so that the water adds up to the rate."""
    d = 0.2 + 0.2 * torch.arange(30, device=rate.device)                                        # [mm] up to 6
    fall = 9.65 - 10.3 * torch.exp(-0.6 * d)
    many = torch.exp(-4.1 * rate.clamp_min(1e-3)[:, None] ** -0.21 * d)
    water = (many * fall * math.pi / 6 * (1e-3 * d) ** 3).sum(-1)                               # [m/s] on level ground
    return 1e-3 * d, fall, many * (rate / 3.6e6 / water)[:, None]


def _stages(angle, bulk, largest):
    """How a clean glass fills with small rain drops, worked out once: they land at random on a piece of glass TILE that repeats, those that touch
    merge, until the first is too large to hold. -> [m] water per area then, [LEVELS] base radii per area, and the drops at each of LEVELS even
    stages from nothing to there: radius [n], place [n, 2], outline [n, 4] (_through): random, and longer where two have merged."""
    key = f"stages{angle:.5f}{largest:.6f}"
    if key not in _tables:
        g, size = torch.Generator().manual_seed(6), torch.tensor(TILE)
        d, _, many = rain_drops(torch.tensor([10.0]))
        d, many = d[d < BIG], many[0, d < BIG]
        volume, place, shape, shots = torch.zeros(0), torch.zeros(0, 2), torch.zeros(0, 4), []
        while len(shots) < 2000:
            v = (math.pi / 6 * d[torch.multinomial(many, 1, generator=g)] ** 3) * 1e9                   # [mm^3], for float32
            at, form = torch.rand(1, 2, generator=g) * size, torch.randn(1, 4, generator=g).clamp(-1.5, 1.5) * 0.7
            while len(volume):
                off = torch.remainder(place - at + size / 2, size) - size / 2
                hit = off.norm(dim=-1) < 1e-3 * ((volume / bulk) ** (1 / 3) + (v / bulk) ** (1 / 3))
                if not bool(hit.any()):
                    break
                both = v + volume[hit].sum()
                largest_ = volume[hit].argmax()
                x, y = off[hit][largest_] / off[hit][largest_].norm().clamp_min(1e-9)
                ratio = float((torch.minimum(volume[hit][largest_], v) / torch.maximum(volume[hit][largest_], v)) ** (1 / 3))
                form = form * (1 - 0.6 * ratio) + 2 * ratio * torch.tensor([[-(x * x - y * y), -2 * x * y, 0.0, 0.0]])    # wider along the line between them
                at, v = torch.remainder(at + (off[hit] * volume[hit, None]).sum(0) / both, size), both
                volume, place, shape = volume[~hit], place[~hit], shape[~hit]
            volume, place, shape = torch.cat([volume, v]), torch.cat([place, at]), torch.cat([shape, form])
            shots.append((1e-3 * (volume / bulk) ** (1 / 3), place, shape))
            if float(shots[-1][0].max()) > largest:
                break
        water = torch.stack([bulk * (a ** 3).sum() for a, *_ in shots]) / size.prod()
        full = float(water[-1])
        pick = [int((water - full * j / (LEVELS - 1)).abs().argmin()) for j in range(1, LEVELS)]
        shots = [(torch.zeros(0), torch.zeros(0, 2), torch.zeros(0, 4))] + [shots[i] for i in pick]
        _tables[key] = full, torch.stack([a.sum() for a, *_ in shots]) / size.prod(), shots
    return _tables[key]


class LensWater:
    """Water on the glass in front of each boat's camera. Drops [N, slots]: place [.., 2] (right, down from the axis, m), volume [m^3] (0:
    none); with rain or CameraCfg.drops also film [N, rows, columns] of the glass: depth of the water in small drops [m]. haze [N]: glass
    covered by fine drops, as an optical depth. Counted [N]: landed, left (ran off the glass) [kg], arrivals (drops). wet of SprayView is the
    truth beside each picture."""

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
        x0, x1, y0, y1 = self.window
        self.cells = (math.ceil((x1 - x0) / PATCH), math.ceil((y1 - y0) / PATCH))
        self.patch = self.area / (self.cells[0] * self.cells[1])
        self.film = torch.zeros(num_boats, self.cells[1], self.cells[0], device=self.device)    # [m] water in the small drops
        self.left = torch.zeros(num_boats, device=self.device, dtype=torch.float64)
        self._nodes = None
        self.rained, self._tile, self.noise = False, None, c.drops == "noise"                   # rained: small drops are a pattern from now on
        self.drift = torch.zeros(num_boats, 2, device=self.device)                              # each lens sees another part of the pattern
        self.look = torch.ones(num_boats, 3, device=self.device)                                # size, softness and cover of each boat's drops
        self.ease = torch.ones(num_boats, device=self.device)                                   # how much less the glass holds in wind
        self.largest = max((self.hold / (WATER * GRAVITY * self.bulk)) ** 0.5, 3e-4)            # base radius of the largest that holds, upright
        if self.noise:                                                                          # the few big ones: one per 200 mm^2, 3 to 12
            n = min(max(3, round(self.area / 2e-4)), 12)
            self.volume, self.place = self.volume[:, :n], self.place[:, :n]
            self.heavy = torch.zeros(num_boats, CLASSES, device=self.device)                    # [m] water in them, by base radius / largest, 0 to 1
            self.passing = torch.zeros(num_boats, device=self.device)                           # [m] water on its way off the glass
            self.most, self.chord = torch.ones(num_boats, device=self.device), torch.ones(num_boats, device=self.device)    # see _hold
            self.phase, self.seed = torch.zeros(num_boats, n, device=self.device), torch.zeros(num_boats, dtype=torch.long, device=self.device)
        self.fresh = bool(c.renew and c.drops)
        if self.fresh:                                                                          # per cell of the glass, see _renew
            self.batch = torch.zeros_like(self.film, dtype=torch.long)                          # which set of small drops it shows; 0: the first
            self.sheet, self.fade, self.load = (torch.zeros_like(self.film) for _ in range(3))  # [mm] sheet of water; how fast it thins; [m] water of late
            self.turns, self.burst = (torch.zeros(num_boats, dtype=torch.long, device=self.device) for _ in range(2))
            nx, ny = self.cells
            self._centres = (x0 + (torch.arange(nx, device=self.device) + 0.5) * (x1 - x0) / nx,
                             y0 + (torch.arange(ny, device=self.device) + 0.5) * (y1 - y0) / ny)
            self.run = torch.zeros(num_boats, device=self.device)                              # [m] waves on the sheets have run
            self._own = torch.arange(num_boats, device=self.device) * 1237 + seed * 31
        if c.drops:
            self._start()
        self.reset()

    def _start(self):
        full, rims, shots = _stages(self.angle, self.bulk, self.largest)
        self.rained, self.stages = True, (full, rims.to(self.device), shots)
        self.drift = torch.rand(self.num_boats, 2, device=self.device, generator=self._gen)

    def cover(self, share, ids=None) -> None:
        """Set the share of the glass under drops, a number or one for each of `ids`, whatever was there; at most what small drops cover before
        they run (0.37 at default angles). For water that comes from elsewhere, as when a wave leaves the glass."""
        if not self.rained:
            self._start()
        ids = torch.arange(self.num_boats, device=self.device) if ids is None else torch.as_tensor(ids, device=self.device)
        known = torch.tensor([float((math.pi * a ** 2).sum()) for a, *_ in self.stages[2]], device=self.device) / (TILE[0] * TILE[1])
        share = torch.as_tensor(share, device=self.device, dtype=torch.float32).expand(len(ids)).contiguous().clamp(0, float(known[-1]))
        high = torch.searchsorted(known, share).clamp(1, LEVELS - 1)
        stage = high - 1 + (share - known[high - 1]) / (known[high] - known[high - 1])
        self.wipe(ids)
        self.film[ids] = (stage / (LEVELS - 1) * self.stages[0] * (self.look[ids, 0] / self.look[ids, 2] if self.noise else 1.0))[:, None, None]
        if self.noise:
            self._sit(torch.zeros(self.num_boats, 2, device=self.device))

    def base(self) -> torch.Tensor:
        """[N, slots] radius of the wetted circle under each drop [m]."""
        return (self.volume / self.bulk) ** (1 / 3)

    def water(self) -> torch.Tensor:
        """[N] kg in the drops on the glass, without the haze. landed = this + left (over the edge) + what dried + the haze's."""
        return WATER * (self.film.double().sum((1, 2)) * self.patch + ((self.heavy.sum(-1) + self.passing) * self.area if self.noise else self.volume.double().sum(-1)))

    def wet(self) -> torch.Tensor:
        out = ((self.heavy if self.noise else self.volume).amax(-1) > 0) | (self.haze > 0)
        return out | (self.film > 0).any(-1).any(-1) if self.rained else out

    def wipe(self, ids=None) -> None:
        ids = slice(None) if ids is None else ids
        self.volume[ids] = self.haze[ids] = self.film[ids] = 0
        if self.fresh:
            self.sheet[ids] = self.load[ids] = 0
        if self.noise:
            self.heavy[ids] = self.passing[ids] = 0

    def reset(self, ids=None) -> None:
        ids = torch.arange(self.num_boats, device=self.device) if ids is None else torch.as_tensor(ids, device=self.device)
        self.wipe(ids)
        self.landed[ids] = self.arrivals[ids] = self.left[ids] = 0
        if self.fresh:
            self.batch[ids] = 0
        self._wiped[ids] = torch.rand(len(self._wiped[ids]), device=self.device, generator=self._gen) * min(self.cfg.wiper, 1e6)
        if self.noise:                                                                          # another glass, other drops
            n = len(ids)
            v = max(self.cfg.vary, 1e-6)
            self.look[ids] = 1 + v * (2 * torch.rand(n, 3, device=self.device, generator=self._gen) - 1)
            self.look[ids, 2] /= math.log((1 + v) / (1 - v)) / (2 * v)                          # larger drops cover less: the same on average
            self.drift[ids] = torch.rand(n, 2, device=self.device, generator=self._gen)
            self.phase[ids] = torch.rand(n, self.phase.shape[1], device=self.device, generator=self._gen) * SLIDE
            self.seed[ids] = torch.randint(65536, (n,), device=self.device, generator=self._gen)

    @torch.no_grad()
    def step(self, cloud, pos, quat, vel, dt: float, wind=None, rain=None) -> None:
        """dt seconds pass, ending now: the cloud and the camera (pos, quat, vel) as they are now. vel: of the camera itself, with what the
        boat's turning adds (lin_vel + ang_vel x arm). wind: [N, 2 or 3] at the camera. rain: mm/h on level ground, a number or [N]."""
        if not 0 < dt < math.inf:
            raise ValueError(f"dt must be positive, got {dt!r}")
        turn = quat_to_matrix(quat.float())
        air = torch.zeros(self.num_boats, 3, device=self.device)
        if wind is not None:
            wind = torch.as_tensor(wind, device=self.device, dtype=torch.float32)
            air[:, :wind.shape[-1]] = wind
        falling = None
        if rain is not None:
            rain = torch.as_tensor(rain, device=self.device, dtype=torch.float32).expand(self.num_boats)
            if not bool(((rain >= 0) & (rain < 1000)).all()):
                raise ValueError("rain must be 0 to 1000 mm/h")
            if bool((rain > 0).any()):
                if not self.rained:
                    self._start()
                falling = self._rain(rain, air - vel, turn, dt)
        hits, water, splat = self._land(cloud, pos, turn, vel, dt, falling)
        if self.noise:
            if self.fresh:
                self._renew(*self._splats(hits, splat), dt)
            self._settle(self._forces(turn, air - vel), dt)
        else:
            spots = self._keep(hits, water, splat)
            if self.fresh:
                self._renew(*spots, dt)
            self._merge()
            self._run(turn, dt, air - vel)
            if self.rained:
                self._overflow()
        self._dry((air - vel).norm(dim=-1), dt)
        if self.cfg.wiper > 0:
            self._wiped += dt
            due = self._wiped >= self.cfg.wiper
            self.volume, self.haze = torch.where(due[:, None], 0.0, self.volume), torch.where(due, 0.0, self.haze)
            if self.noise:
                self.heavy, self.passing = torch.where(due[:, None], 0.0, self.heavy), torch.where(due, 0.0, self.passing)
            self.film = torch.where(due[:, None, None], 0.0, self.film)
            if self.fresh:
                self.sheet, self.batch = torch.where(due[:, None, None], 0.0, self.sheet), torch.where(due[:, None, None], self.turns[:, None, None], self.batch)
            self._wiped = torch.where(due, self._wiped % self.cfg.wiper, self._wiped)

    def _rain(self, rate, wind, turn, dt):
        """-> drops [N, B] of each size that hit the glass on average, their diameters [B] and speeds into the glass. wind: seen from the camera."""
        size, fall, many = rain_drops(rate)
        into = -(wind * turn[:, :, 0]).sum(-1, keepdim=True) + fall * turn[:, 2, 0, None]                  # speed into the glass
        return many * into.clamp_min(0.0) * self.area * dt, size, into.clamp_min(0.0)

    def _cell(self, place):
        """Number of the pattern's cell at place [.., 2]."""
        x0, x1, y0, y1 = self.window
        (nx, ny), (x, y) = self.cells, place.unbind(-1)
        return ((y - y0) / (y1 - y0) * ny).long().clamp(0, ny - 1) * nx + ((x - x0) / (x1 - x0) * nx).long().clamp(0, nx - 1)

    def _put(self, add, spot):
        """New drops [N, LANDING] (0: none): into empty slots first, then in the place of the smallest, whose water joins the pattern."""
        slot = self.volume.topk(LANDING, largest=False).indices
        old = self.volume.gather(1, slot)
        new = add > 0
        if self.rained:
            back = torch.where(new, old, 0.0)
            self.film.view(self.num_boats, -1).scatter_add_(1, self._cell(self.place.gather(1, slot[..., None].expand(-1, -1, 2))), back / self.patch)
            old = old - back
        self.volume = self.volume.scatter(1, slot, torch.where(new, add + old, old))                    # what was there is swept along
        slot = slot[..., None].expand(-1, -1, 2)
        self.place = self.place.scatter(1, slot, torch.where(new[..., None], spot, self.place.gather(1, slot)))

    def _sweep(self, start, a, moved):
        """Drops [N, S] of base radius a take up the small ones on their way from `start` to where they are, and leave a few behind."""
        n, dev = self.num_boats, self.device
        along = (torch.arange(12, device=dev) + 0.5) / 12
        across = torch.tensor([-2 / 3, 0.0, 2 / 3], device=dev)
        length = moved.norm(dim=-1)
        way = moved / length.clamp_min(1e-12)[..., None]
        side = torch.stack([-way[..., 1], way[..., 0]], -1)
        at = start[:, :, None, None] + moved[:, :, None, None] * along[:, None, None] + side[:, :, None, None] * (across[:, None] * a[:, :, None, None, None])
        cell = self._cell(at).view(n, -1)
        ask = (2 * a * length / 36 / self.patch)[:, :, None].expand(-1, -1, 36).reshape(n, -1)
        film = self.film.view(n, -1)
        total = torch.zeros_like(film).scatter_add(1, cell, ask)
        got = film.gather(1, cell) * ask / total.gather(1, cell).clamp_min(1.0) * self.patch * (1 - TRAIL)
        self.film = (film * (1 - (1 - TRAIL) * total.clamp(max=1.0))).view_as(self.film)
        self.volume = self.volume + got.view(n, -1, 36).sum(-1)

    def _overflow(self):
        """Where the small drops have grown until they no longer hold, drops start to run."""
        n, full = self.num_boats, self.stages[0] * self.ease[:, None]
        over = (self.film.view(n, -1) - full).clamp_min(0.0)
        drop = 1.2 * self.bulk * (self.largest * self.ease) ** 3
        sum_ = over.sum(-1) * self.patch
        count = (sum_ / drop).floor().clamp(max=LANDING)
        if bool((count > 0).any()):
            at = torch.multinomial(torch.where((count > 0)[:, None], over, 1.0), LANDING, replacement=True, generator=self._gen)
            x0, x1, y0, y1 = self.window
            u = torch.rand(n, LANDING, 2, device=self.device, generator=self._gen)
            spot = torch.stack([x0 + (at % self.cells[0] + u[..., 0]) * (x1 - x0) / self.cells[0],
                                y0 + (torch.div(at, self.cells[0], rounding_mode="floor") + u[..., 1]) * (y1 - y0) / self.cells[1]], -1)
            self.film = (self.film.view(n, -1) - over * (count * drop / sum_.clamp_min(1e-30))[:, None]).view_as(self.film)
            self._put(drop[:, None] * (torch.arange(LANDING, device=self.device) < count[:, None]), spot)
        spill = (self.film - 2 * self.stages[0]).clamp_min(0.0)                                         # more than it can hold: over the rim
        self.film = self.film - spill
        self.left += WATER * self.patch * spill.sum((1, 2))

    def _land(self, cloud, pos, turn, vel, dt, falling=None):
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
        self.landed += WATER * (mist * water).sum(-1)
        hits, sizes = torch.where(fine, 0.0, hits), drop
        splat = _splat(drop, speed * facing) if self.fresh else None
        self._fall = (hits * water).sum(-1) / self.area                                                 # [m] of water that came with the spray
        if falling is not None:
            many, size, into = falling
            if self.fresh:
                splat = torch.cat([splat, _splat(size, into)], 1)
            hits, water = torch.cat([hits, many], 1), torch.cat([water, (math.pi / 6 * size ** 3).expand(self.num_boats, -1)], 1)
            sizes = torch.cat([sizes, size.expand(self.num_boats, -1)], 1)
        if self.rained:
            small = hits * (sizes < BIG)
            self.arrivals += small.sum(-1)
            fall = (small * water).sum(-1) / self.area                                                  # [m] of water
            self.landed += WATER * self.area * fall
            under = math.pi * self.base() ** 2                                                          # what falls on the kept drops joins them
            under = under * (0.9 * self.area / under.sum(-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0) * (not self.noise)
            self.volume = self.volume + fall[:, None] * under
            self.film = self.film + (fall * (1 - under.sum(-1) / self.area))[:, None, None]
            hits = hits - small
            if self.noise:
                fall, size = hits * water / self.area, (water / self.bulk) ** (1 / 3) / self.largest
                self.heavy = self.heavy.scatter_add(1, (size * CLASSES).long().clamp(max=CLASSES - 1), fall * (size < 1))
                self.passing, fall = self.passing + (fall * (size >= 1)).sum(-1), fall.sum(-1)
                self.arrivals += hits.sum(-1)
                self.landed += WATER * self.area * fall
        return hits, water, splat

    def _luck(self, turns, k=0, ids=slice(None)):
        """[N, .., 5] random numbers 0-1 of each boat for its step `turns` [N, ..]: they depend on no other boat and touch no generator."""
        own = self._own[ids].view(-1, *[1] * (turns.dim() - 1))
        return torch.special.ndtr(_dice(self.device)[(own + 7919 * turns + 977 * k) % 65536])

    def _shreds(self, ids):
        """[M, rows, columns] how much of the spray's water strikes each cell of the boats `ids`, 1 on average: the same from the start of a burst to its end. Only for
        what counts as a hit: the drops it leaves are spread evenly, or tracked glasses would be covered up to a fifth less than before."""
        (nx, ny), u = self.cells, self._luck(self.burst[ids], 0, ids)
        field = _swell(self.device)[1]
        row = (torch.arange(ny, device=self.device) + (u[:, :1] * 128).long()) % 128
        column = (torch.arange(nx, device=self.device) + (u[:, 1:2] * 128).long()) % 128
        share = field[row[:, :, None], column[:, None]]
        return share / share.mean((1, 2), keepdim=True)

    def _splats(self, hits, splat):
        """Noise: where the drops from BIG up land in this step, at most 4 a boat: places [N, 4, 2], radii (0: none)."""
        many = hits.sum(-1)
        wide = (hits * splat).sum(-1) / many.clamp_min(1e-12) * (many / 4).clamp_min(1.0)
        u = self._luck(self.turns[:, None].expand(-1, 5), torch.arange(5, device=self.device))
        x0, x1, y0, y1 = self.window
        spot = torch.stack([x0 + (x1 - x0) * u[:, :4, 0], y0 + (y1 - y0) * u[:, :4, 1]], -1)
        return spot, (wide / math.pi).sqrt()[:, None] * (torch.arange(4, device=self.device) < (many + u[:, 4, 2]).floor()[:, None])

    def _renew(self, spot, reach, dt):
        """A hit renews the glass where it lands: a cell on which FLOOD of water arrives at once, or that lies under the splat of a large drop (spot
        [N, any, 2], reach: its radius), is under a sheet of water at once. The drops that were there are gone in it: another part of the pattern
        shows when it breaks up, and the large ones come to rest elsewhere in what was hit, but only from and to places where the sheet hides all of
        them: the others stay, so that no drop is seen to jump or to appear. No water is lost or won."""
        self.turns = self.turns + 1
        self.run = (self.run + RUNS * dt) % (2 * TILE[0])
        self.sheet = self.sheet / (1 + self.sheet ** 2 * self.fade * dt).sqrt()
        self.sheet = torch.where(self.sheet > DRY, self.sheet, 0.0)
        self.load = self.load * math.exp(-dt / AT_ONCE)
        self.burst = torch.where((self.load.amax((1, 2)) < 0.1 * FLOOD) & (self._fall > 0), self.turns, self.burst)
        some = (self._fall > 0).nonzero()[:, 0]
        if len(some):
            self.load = self.load.index_add(0, some, self._fall[some, None, None] * self._shreds(some))
        flood = self.load > FLOOD
        (nx, ny), (x0, x1, y0, y1) = self.cells, self.window
        x, y = self._centres
        under = flood
        if bool((reach > 0).any()):
            under = flood | (((x - spot[..., :1]).square()[:, :, None] + (y - spot[..., 1:]).square()[..., None]) < reach.square()[..., None, None]).any(1)
        new = under & (self.sheet < AGAIN)
        self.fade = torch.where(flood, THINS, torch.where(new & (self.sheet <= 0), THINS * SPLAT, self.fade))
        self.sheet = torch.where(flood | new, FULL, self.sheet)
        if not bool(new.any()):
            return
        self.batch = torch.where(new, self.turns[:, None, None], self.batch)
        # the large drops. Only those the sheet hides all of, and only to a place where it hides them too: of TRIES the first that does
        wide, inside = self.base(), new.view(self.num_boats, -1).gather(1, self._cell(self.place))
        if self.noise:
            inside = inside & (torch.remainder(self.phase, 1.0) < SLIDE)                                # one that slides is leaving already
        rows = (inside & (wide > 0)).any(-1).nonzero()[:, 0]
        if len(rows) == 0:
            return
        place, wide, inside, bare = self.place[rows], wide[rows], inside[rows] & (wide[rows] > 0), self.sheet[rows] < FULL
        swept = inside & self._hidden(place[:, :, None], wide, bare)[..., 0]
        k = torch.arange(1, TRIES + 1, device=self.device)
        if self.noise:                                                                                  # on to a later one of its rounds
            there = self._spots(self._chance(self.phase[rows].floor()[..., None] + k, rows))            # [M, S, TRIES, 2]
        else:                                                                                           # all turned over and moved by one step, round the edges: no nearer to each other than they were, or they would merge into fewer
            one = self._luck(self.turns[rows, None].expand(-1, TRIES), 7 + k, rows)[:, None]            # [M, 1, TRIES, 5]
            low, size = x.new_tensor([x0, y0]), x.new_tensor([x1 - x0, y1 - y0])
            there = low + torch.remainder((place - low)[:, :, None] * torch.where(one[..., 2:4] > 0.5, 1.0, -1.0) + one[..., :2] * size, size)
        fits = self._hidden(there, wide, bare)
        if not self.noise:                                                                              # nor onto a drop that is there
            fits &= ~((there[:, :, :, None] - place[:, None, None]).norm(dim=-1) < (wide[:, :, None] + wide[:, None])[:, :, None] * (wide > 0)[:, None, None]).any(-1)
        which, swept = fits.float().argmax(-1), swept & fits.any(-1)
        if self.noise:
            self.phase[rows] = self.phase[rows] + swept * k[which]
        else:
            self.place[rows] = torch.where(swept[..., None], there.gather(2, which[..., None, None].expand(-1, -1, 1, 2))[:, :, 0], place)

    def _hidden(self, place, wide, bare):
        """[M, S, T] is a drop of base radius wide [M, S] at place [M, S, T, 2] further than that from every bare cell [M, rows, columns]?"""
        (nx, ny), (x0, x1, y0, y1), (x, y) = self.cells, self.window, self._centres
        dx = ((place[..., 0, None] - x).abs() - (x1 - x0) / nx / 2).clamp_min(0).square()[..., None, :]
        dy = ((place[..., 1, None] - y).abs() - (y1 - y0) / ny / 2).clamp_min(0).square()[..., None]
        return ~((dx + dy <= wide[:, :, None, None, None] ** 2) & bare[:, None, None]).any(-1).any(-1)

    def _keep(self, hits, water, splat=None):
        """Of the drops that hit the glass on average, hits [N, any] of `water` [m^3] each, draw how many do and give each a slot. -> where they
        landed and how far each splashed (0: none)."""
        mean = hits.sum(-1)
        count = torch.poisson(mean.clamp(max=1e7), generator=self._gen)
        self.arrivals += count
        if not bool((count > 0).any()):
            return self.place[:, :1], torch.zeros_like(self.volume[:, :1])
        kept = count.clamp(max=LANDING)
        from_ = torch.multinomial(torch.where(mean[:, None] > 0, hits, 1.0), LANDING, replacement=True, generator=self._gen)
        add = water.gather(1, from_) * (count / kept.clamp_min(1.0))[:, None] * (torch.arange(LANDING, device=self.device) < kept[:, None])
        self.landed += WATER * add.sum(-1)
        u = torch.rand(self.num_boats, LANDING, 2, device=self.device, generator=self._gen)
        x0, x1, y0, y1 = self.window
        spot = torch.stack([x0 + (x1 - x0) * u[..., 0], y0 + (y1 - y0) * u[..., 1]], -1)
        self._put(add, spot)
        return spot, None if splat is None else ((add > 0) * splat.gather(1, from_) * (count / kept.clamp_min(1.0))[:, None] / math.pi).sqrt()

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

    def _forces(self, turn, wind):
        """On water on the glass, per kg, [N, 2] right and down: gravity, and the wind (seen from the camera) x base radius of the drop."""
        pull = torch.stack([turn[:, 2, 1], turn[:, 2, 2]], -1) * GRAVITY
        if self.cfg.drag == 0:
            return pull, None
        along, t = -(wind[:, None] @ turn)[:, 0, 1:], self.angle                                        # wind along the glass
        push = AIR * self.cfg.drag * (t - math.sin(t) * math.cos(t)) / math.sin(t) ** 2 / (2 * WATER * self.bulk) * along.norm(dim=-1, keepdim=True) * along
        self.ease = (GRAVITY / (pull + push / self.largest).norm(dim=-1).clamp_min(1e-9)).sqrt().clamp(0.2, 1.0)
        return pull, push

    def _hold(self, pull, push):
        """Noise: `most`, the base radius of the largest drop that holds against weight and wind together / `largest`, by the rule of _run
        (weight grows with a^3, wind with a^2, the hold with a); `chord` [m], the mean way across the glass where such drops go."""
        push = torch.zeros_like(pull) if push is None else push / self.largest
        most = torch.ones(self.num_boats, 1, device=self.device)
        for _ in range(8):
            most = (GRAVITY / (pull + push / most).norm(dim=-1, keepdim=True).clamp_min(1e-9)).sqrt().clamp(0.1, 1.0)
        way = pull + push / most
        way = (way / way.norm(dim=-1, keepdim=True).clamp_min(1e-9)).abs()
        x0, x1, y0, y1 = self.window
        self.most, self.chord = most[:, 0], self.area / ((x1 - x0) * way[:, 1] + (y1 - y0) * way[:, 0]).clamp_min(1e-9)

    def _settle(self, forces, dt):
        """Noise: what the glass does not hold, small drops or big ones, runs off and wipes small ones on its way."""
        self._hold(*forces)
        full, film = self.stages[0] * self.ease * self.look[:, 0], self.film[:, 0, 0]
        more, was = (film - full).clamp_min(0.0), self.heavy.sum(-1)
        low = torch.arange(CLASSES, device=self.device) / CLASSES
        held = self.heavy * ((self.most[:, None] - low) * CLASSES).clamp(0, 1)                          # drops larger than what holds go
        held = held * (HEAVY * full * self.most / held.sum(-1).clamp_min(1e-12)).clamp(max=1.0)[:, None]
        self.heavy, down = held, self.passing + more + was - held.sum(-1)
        off = down * -math.expm1(-dt / 0.3)                                                             # [s] to run down the glass
        self.passing = down - off
        alone = off / (1 + down / (CROWD * full))                                                       # many at once run together and wipe less
        size = (self.largest * self.most).clamp_min((math.pi / 6 * BIG ** 3 / self.bulk) ** (1 / 3))    # smaller ones are not followed, tracked or not
        wiped = -torch.expm1(-WIPE * self.chord / (self.bulk * size ** 2) * alone)                      # share of the glass they went over
        gone, taken = (film - more) * (1 - TRAIL) * wiped, self.heavy.sum(-1) * wiped
        self.heavy = self.heavy * (1 - wiped)[:, None]
        self.left += WATER * self.area * (off + gone + taken)
        self.film = (film - more - gone)[:, None, None].expand_as(self.film).clone()
        slides = off * self.area / (self.bulk * (self.largest * self.most) ** 3 * self.phase.shape[1])
        going = torch.remainder(self.phase, 1.0) > SLIDE
        self.phase = self.phase + torch.where(going, dt * (1 - SLIDE) / 0.6, slides[:, None].clamp(max=0.2))                   # 0.6 s from sitting to gone
        self._sit(forces[0] if forces[1] is None else forces[0] + forces[1] / self.largest)

    def _chance(self, rounds, ids=slice(None)):
        """[N, k, any, 5] the random numbers 0-1 of the big drops in these of their rounds [N, k, any]."""
        key = self.seed[ids, None, None] + 977 * torch.arange(rounds.shape[1], device=self.device)[:, None] + 31 * rounds.long()
        return torch.special.ndtr(_dice(self.device)[key % 65536])

    def _spots(self, u):
        x0, x1, y0, y1 = self.window
        return torch.stack([x0 + (x1 - x0) * u[..., 0], y0 + (y1 - y0) * u[..., 1]], -1)

    def _sit(self, pull):
        """Noise: place and size of the big drops, from the water on the glass, their rounds and fixed random numbers."""
        part, u = torch.remainder(self.phase, 1.0), self._chance(self.phase.floor()[..., None])[:, :, 0]
        heavy = self.heavy.sum(-1)
        level = heavy / (HEAVY * self.stages[0] * self.look[:, 0] * self.most)
        size = (0.5 + 0.5 * u[..., 2]) * self.look[:, :1] * ((level[:, None] - 0.6 * u[..., 3]) / 0.2).clamp(0, 1) ** (1 / 3) * (part / 0.1).clamp(max=1.0) ** (1 / 3)
        volume = self.bulk * (torch.where(size > 0.3, size, 0.0) * self.largest * self.most[:, None]) ** 3                   # smaller ones are in the pattern
        self.volume = volume * (heavy * self.area / volume.sum(-1).clamp_min(1e-15)).clamp(max=1.5)[:, None]
        x0, x1, y0, y1 = self.window
        spot = self._spots(u)
        slid = ((part - SLIDE) / (1 - SLIDE)).clamp_min(0.0) ** 2 * 1.3 * math.hypot(x1 - x0, y1 - y0)
        self.place = spot + (pull / pull.norm(dim=-1, keepdim=True).clamp_min(1e-9))[:, None] * slid[..., None]

    def _run(self, turn, dt, wind):
        a = self.base()
        pull, push = self._forces(turn, wind)
        pull = pull[:, None] if push is None else pull[:, None] + push[:, None] / a.clamp_min(1e-4)[..., None]                  # per kg of drop
        g = pull.norm(dim=-1)
        bond = WATER * g * self.volume ** (2 / 3) / TENSION
        limit = bond * (self.hold * a / (WATER * g * self.volume).clamp_min(1e-20)).clamp(max=1e6) ** (2 / 3)   # Bo of the largest that holds
        speed = 0.009 * TENSION / VISCOSITY * (bond - limit).clamp(0.0, 10.0)
        start = self.place
        self.place = self.place + (pull / g.clamp_min(1e-9)[..., None]) * (speed * dt)[..., None]
        if self.rained:
            self._sweep(start, a, self.place - start)
        x, y = self.place.unbind(-1)
        x0, x1, y0, y1 = self.window
        gone = (x + a < x0) | (x - a > x1) | (y + a < y0) | (y - a > y1)
        self.left += WATER * (self.volume * gone).sum(-1)
        self.volume = torch.where(gone, 0.0, self.volume)

    def _dry(self, wind, dt):
        rate = math.pi * SPREAD * (1 - self.cfg.humidity) * VAPOUR / WATER * (0.27 * self.angle ** 2 + 1.30)    # [m^2/s] x base radius

        def vent(a):
            return 1 + 0.3 * (2 * a * wind.reshape(-1, *[1] * (a.dim() - 1)) / AIR_VISCOSITY).sqrt() * (AIR_VISCOSITY / SPREAD) ** (1 / 3)

        a = self.base()
        if self.noise:
            lost = rate * (a * vent(a)).sum(-1) / self.area * dt
            self.heavy = self.heavy * (1 - lost / self.heavy.sum(-1).clamp_min(1e-12)).clamp_min(0.0)[:, None]
        else:
            left = (a ** 2 - 2 * rate * vent(a) * dt / (3 * self.bulk)).clamp_min(0.0)                  # exact: a^2 falls evenly
            self.volume = torch.where(left > 1e-10, self.bulk * left ** 1.5, 0.0)                       # under 10 um: dry
        life = 3 * self.bulk * self._bead ** 2 / (2 * max(rate, 1e-30) * vent(self._bead))
        self.haze = self.haze * torch.exp(-dt / life.clamp_min(1e-6))
        self.haze = torch.where(self.haze > 1e-4, self.haze, 0.0)
        if self.rained:
            full, rims, _ = self.stages                                                                 # [1/m] base radii per area
            size = self.look[:, 0, None, None]
            stage = (self.film / (full * size) * (LEVELS - 1)).clamp(0, LEVELS - 1)
            low = stage.floor().clamp(max=LEVELS - 2).long()
            edge = torch.lerp(rims[low], rims[low + 1], stage - low)
            self.film = (self.film - rate * vent(torch.full((self.num_boats, 1, 1), 8e-4, device=self.device)) * edge / size * dt).clamp_min(0.0)

    def _show(self, scene, ids, sun=None):
        """scene [M, H, W, 3] linear light of the boats `ids`, sun of all boats (way in the camera's frame, light) -> the scene through the wet glass, and the share of light that met water."""
        c, (fx, fy, cx, cy) = self.cfg, self.lens
        m, h, w = scene.shape[:3]
        dev = scene.device
        picture = scene.permute(0, 3, 1, 2)
        step = max(1, min(8, round(c.pupil / c.glass * min(fx, fy) / (COARSE if self.noise else 5))))   # the veil is soft: a coarser grid does
        gw, gh = -(-w // step) + 1, -(-h // step) + 1                                                   # nodes at pixel edges 0, step, 2 step
        few = 8 if self.noise else 4                                                                    # one look through a drop: at a blurred picture
        low = F.adaptive_avg_pool2d(picture, (max(1, h // few), max(1, w // few))).float()
        b, j = (self.volume[ids] > 0).nonzero(as_tuple=True)
        sums = torch.zeros(m * gh * gw, 4, device=dev)
        sun = None if sun is None else (sun[0][ids], sun[1][ids])
        low = _soften(low if sun is None else low.clamp(max=PATH), min(fx, fy) * SOFT / few)
        around = (low if self.noise else picture).clamp(max=WHITE).mean((2, 3))                         # the sun is not all around: far from it drops stay grey
        count = 24 if w >= 400 else PARTS if self.noise else 8
        disc, soft = _disc(count, c.pupil, dev)
        if len(b):
            a, at = self.base()[ids][b, j], self.place[ids][b, j]
            reach = a * (1 + 4 * c.uneven) + c.pupil / 2 * (1 + c.vary * self.noise)
            form = _dice(dev)[(ids[b] * 977 + j * 31) % 65536, :4].clamp(-1.5, 1.5)                     # each its own outline
            focal, middle = torch.tensor([fx, fy], device=dev), torch.tensor([cx, cy], device=dev)
            lo, hi = (((at + k * reach[:, None]) / c.glass * focal + middle) / step for k in (-1, 1))
            full = torch.tensor([gw, gh], device=dev)
            lo, hi = torch.minimum(lo.ceil().clamp_min(0), full).long(), torch.minimum((hi.floor() + 1).clamp_min(0), full).long()
            for part in _parts((hi - lo).clamp_min(0).prod(-1), CHUNK.get(dev.type, CHUNK["cpu"]) // count):
                q, gx, gy = _boxes(lo[part], hi[part])
                q = q + part.start
                ray = torch.stack([(gx * step - cx) / fx, (gy * step - cy) / fy], -1)
                off = ray[:, None] * c.glass + (disc * self.look[ids[b[q]], 1, None, None] if self.noise else disc) - at[q][:, None]     # where each part of the pupil looks
                inside, bent = self._through(ray, off, a[q], soft, form[q])
                look = bent * focal + middle
                uv = (look / torch.tensor([w, h], device=dev) * 2 - 1).clamp(-1, 1)
                uv = torch.cat([uv, torch.zeros_like(uv[..., :1])], -1)
                boat = b[q]
                colour = _sample(low, boat, uv[..., :2])                                                # [pairs, count, 3]
                if sun is not None:
                    colour = colour + _shine(bent, sun[0][boat][:, None], sun[1][boat][:, None], SOFT)
                if c.veil > 0:
                    colour = torch.lerp(colour, around[boat][:, None], c.veil)
                sums.index_add_(0, (boat * gh + gy) * gw + gx, torch.cat([colour * inside[..., None], inside[..., None]], -1).mean(1))
        sums = sums.view(m, gh, gw, 4).permute(0, 3, 1, 2)
        sums = sums / sums[:, 3:].clamp_min(1.0)
        if self.rained and bool((self.film[ids] > 0).any()):
            sums = sums + (1 - sums[:, 3:]) * self._pattern(ids, low if self.noise else picture, (h, w), around, step, (gh, gw), sun)
        if self.fresh:
            sums = self._veiled(sums, ids, low if self.noise else picture, (h, w), around, step, sun)
        if self.noise and step % 2 == 0:                                                                # the same as _spread, but faster
            wide = F.interpolate(sums.to(picture.dtype), scale_factor=step, mode="bilinear")[:, :, step // 2:step // 2 + h, step // 2:step // 2 + w]
        else:
            wide = _spread(sums, step, h, w).to(picture.dtype)
        share = wide[:, 3]
        seen = picture * (1 - wide[:, 3:]) + wide[:, :3]
        if self.noise and not bool((self.haze[ids] > 0).any()):
            return seen.permute(0, 2, 3, 1), share
        mist = -torch.expm1(-self.haze[ids])[:, None, None]
        far = picture.clamp(max=WHITE).mean((2, 3), keepdim=True)
        seen = seen * (1 - mist[:, None]) + far * mist[:, None]
        return seen.permute(0, 2, 3, 1), 1 - (1 - share) * (1 - mist)

    def _through(self, ray, off, a, soft, form):
        """Lines of sight `ray` [Q, 2] (tangents), through the glass at off [Q, S, 2] from the middle of a drop of base radius a [Q] -> share of
        each that is under water, where it goes from there (tangents). form [Q, 4]: how much of an oval and of a rounded triangle it is."""
        r = off.norm(dim=-1)
        if self.cfg.uneven > 0:
            x, y = (off / r.clamp_min(1e-12)[..., None]).unbind(-1)
            e = form[:, :, None] * self.cfg.uneven
            r = r / (1 + e[:, 0] * (x * x - y * y) + e[:, 1] * 2 * x * y + 0.6 * e[:, 2] * x * (4 * x * x - 3) + 0.6 * e[:, 3] * y * (3 - 4 * y * y)).clamp_min(0.5)
        inside = ((a[:, None] - r) / soft + 0.5).clamp(0, 1)
        tilt = (r / a[:, None]).clamp(max=1.0) * math.sin(self.angle)
        normal = torch.cat([off / off.norm(dim=-1, keepdim=True).clamp_min(1e-12) * tilt[..., None], (1 - tilt ** 2).sqrt()[..., None]], -1)
        d = ray / (1 + ray.square().sum(-1, keepdim=True)).sqrt() / INDEX                       # inside the water
        d = torch.cat([d, (1 - d.square().sum(-1, keepdim=True)).sqrt()], -1)[:, None]
        dot = (d * normal).sum(-1)
        root = 1 - INDEX ** 2 * (1 - dot ** 2)
        out = INDEX * d + (root.clamp_min(0.0).sqrt() - INDEX * dot)[..., None] * normal        # past 48 deg it would stay inside: grazing
        return inside, out[..., :2] / out[..., 2:].clamp_min(0.05)

    def _picture(self, step, dev):
        """[1, 3, stages, rows + 1, columns + 1] what the LEVELS stages of _stages do to this lens, at its nodes (noise: for one opening of the
        lens of BLURS after another); the last row and column are the first again. Channels: way the light is turned right and down, each x share; share under water."""
        if self._tile is None:
            (fx, fy, _, _), (disc, soft) = self.lens, _disc(24 if self.size[0] >= 400 else 16, self.cfg.pupil, dev)
            space = torch.tensor([step * self.cfg.glass / fx, step * self.cfg.glass / fy], device=dev)
            space = space.clamp_min(max(self.cfg.pupil / 12, 1e-4))                                     # finer than what the lens blurs is wasted
            tw, th = (max(4, round(side / float(s))) for side, s in zip(TILE, space))
            size = torch.tensor(TILE, device=dev)
            space, blurs = size / torch.tensor([tw, th], device=dev), BLURS if self.noise else (1.0,)
            out = torch.zeros(len(blurs) * LEVELS, th * tw, 3, device=dev)
            for level, (wide, (a, at, form)) in enumerate((v, shot) for v in blurs for shot in self.stages[2]):
                a, at, form = a.to(dev), at.to(dev), form.to(dev)
                reach = a * (1 + 4 * self.cfg.uneven) + self.cfg.pupil / 2 * wide
                lo, hi = ((at - reach[:, None]) / space).ceil().long(), ((at + reach[:, None]) / space).floor().long() + 1
                for part in _parts((hi - lo).clamp_min(0).prod(-1), CHUNK.get(dev.type, CHUNK["cpu"]) // len(disc)):
                    q, gx, gy = _boxes(lo[part], hi[part])
                    q = q + part.start
                    off = (torch.stack([gx, gy], -1) * space - at[q])[:, None] + disc * wide
                    inside, bent = self._through(torch.zeros(len(q), 2, device=dev), off, a[q], soft * wide, form[q])
                    out[level].index_add_(0, (gy % th) * tw + gx % tw, torch.cat([bent * inside[..., None], inside[..., None]], -1).mean(1))
            out = (out / out[..., 2:].clamp_min(1.0)).view(-1, th, tw, 3)
            out = torch.cat([out, out[:, :1]], 1)
            self._tile = torch.cat([out, out[:, :, :1]], 2).permute(3, 0, 1, 2)[None]
        return self._tile

    def _veiled(self, sums, ids, picture, size, around, step, sun=None):
        """[M, 4, gh, gw] the wet glass `sums` with the sheets of water over it that a hit leaves for a moment. The formula of the sheet that a wave
        leaves on a camera (set by eye for that): waves run down it and turn the light by thickness x slope, thick water blurs, and where it is thin it opens."""
        some = (self.sheet[ids].amax((1, 2)) > 0).nonzero()[:, 0]
        if len(some) == 0:
            return sums
        (gh, gw), (h, w), (fx, fy, cx, cy), glass, ids = sums.shape[2:], size, self.lens, self.cfg.glass, ids[some]
        if self._nodes is None:         # once: line of sight of each node, its place on `sheet`, thinner above; noise: every second node will do
            dev, (x0, x1, y0, y1), each = sums.device, self.window, 2 if self.noise else 1
            ray = torch.stack(torch.meshgrid((torch.arange(0, gw, each, device=dev) * step - cx) / fx, (torch.arange(0, gh, each, device=dev) * step - cy) / fy, indexing="xy"), -1)
            at = (ray * glass - ray.new_tensor([x0, y0])) / ray.new_tensor([x1 - x0, y1 - y0]) * 2 - 1
            self._nodes = ray, at[None], ((at[..., 1] + 1) / 2).clamp(0.36, 1).sqrt(), ray.new_tensor([2 * fx / w, 2 * fy / h]), ray.new_tensor([2 * cx / w - 1, 2 * cy / h - 1])
        ray, at, high, scale, middle = self._nodes
        thick = F.grid_sample(self.sheet[ids][:, None], at.expand(len(ids), -1, -1, -1), padding_mode="border", align_corners=False)[:, 0] * high       # [mm]
        lie, run = self._luck(self.burst[ids], 0, ids)[:, None, None, 2:4], self.run[ids][:, None, None, None] * ray.new_tensor([0.0, 1 / TILE[0]])
        waves = _ripple(ray * (glass / TILE[0]) + lie - run)                                    # [M, 3, gh, gw]
        if not self.noise:                                                                      # and broader, slower ones
            broad = _ripple(ray * (0.7 * glass / TILE[0]) + ray.new_tensor([-1.0, 1.0]) * lie - 0.5 * run + ray.new_tensor([0.0, 0.37]))
            waves = torch.cat([broad[:, :1], 0.6 * waves[:, 1:] + 0.42 * broad[:, 1:]], 1)
        else:
            waves = waves * ray.new_tensor([1.0, 0.73, 0.73])[:, None, None]
        share = ((thick * (1 + 0.3 * waves[:, 0].clamp(-1, 1)) / OPENS - 1) * 3 + 0.5).clamp(0, 1)[:, None]
        way = ray + BEND * thick[..., None] * waves[:, 1:].permute(0, 2, 3, 1)
        look = way * scale + middle
        colour = picture[some].float()
        if colour.shape[2] == h:                                                                # else it is a small, soft picture already
            clear = F.grid_sample(F.avg_pool2d(colour, step, ceil_mode=True), look, padding_mode="border", align_corners=False)
            dull = F.avg_pool2d(colour, min(max(round(2 * math.sqrt(fx * fy) * self.cfg.pupil / glass), 1), h, w), ceil_mode=True)
            colour = torch.lerp(clear, F.grid_sample(dull, look, padding_mode="border", align_corners=False), (thick / BLURS_AT).clamp(max=0.85)[:, None])      # thick water blurs too
        else:
            colour = F.grid_sample(colour, look, padding_mode="border", align_corners=False)
        if sun is not None:
            colour = colour + _shine(way, sun[0][some][:, None, None], sun[1][some][:, None, None], SOFT).permute(0, 3, 1, 2)
        colour = torch.lerp(colour, around[some][..., None, None].float(), self.cfg.veil)
        veil = torch.cat([colour * share, share], 1)
        if self.noise:
            veil = F.interpolate(veil, (gh, gw), mode="bilinear", align_corners=True)
        return sums.index_copy_(0, some, (sums[some] * (1 - veil[:, 3:]) + veil).to(sums.dtype))

    def _pattern(self, ids, picture, size, around, step, nodes, sun=None):
        """[M, 4, gh, gw] light through the many small drops x share, and share, at the nodes."""
        (gh, gw), (h, w), (fx, fy, cx, cy), dev, m = nodes, size, self.lens, picture.device, len(ids)
        tile = self._picture(step, dev)
        x, y = (torch.arange(gw, device=dev) * step - cx) / fx, (torch.arange(gh, device=dev) * step - cy) / fy
        (x0, x1, y0, y1), glass = self.window, self.cfg.glass
        at = torch.stack(torch.meshgrid((x * glass - x0) / (x1 - x0) * 2 - 1, (y * glass - y0) / (y1 - y0) * 2 - 1, indexing="xy"), -1)
        film, scale = self.film[ids], self.look[ids, 0, None]
        if self.noise:
            film = film * (self.look[ids, 2] / self.look[ids, 0])[:, None, None]
        stage = (film / self.stages[0]).clamp(0.0, 1.0)[:, None]
        stage = stage[:, 0, :1, :1].expand(-1, gh, gw) if self.noise else F.grid_sample(stage, at.expand(m, -1, -1, -1), padding_mode="border", align_corners=False)[:, 0]
        if self.noise:
            stage = (stage * (LEVELS - 1) + LEVELS * (self.look[ids, 1, None, None] / 0.25 - 2).round().clamp(0, 4)) / (5 * LEVELS - 1)
        u, v = (torch.remainder(q * glass / (side * scale) + self.drift[ids, i, None], 1.0) for i, (q, side) in enumerate(((x, TILE[0]), (y, TILE[1]))))
        u, v, got = u[:, None].expand(-1, gh, -1), v[:, :, None].expand(-1, -1, gw), 0.0
        for moved, weight in self._batches(ids, at) if self.fresh else ((None, 1.0),):
            a, b = (u, v) if moved is None else torch.remainder(torch.stack([u, v]) + moved, 1.0)
            spot = torch.stack([a, b, stage], -1) * 2 - 1
            got = got + weight * F.grid_sample(tile, spot[None], align_corners=True, padding_mode="border")[0].permute(1, 0, 2, 3)     # [M, 3, gh, gw]
        share = got[:, 2:]
        turned = got[:, :2] / share.clamp_min(1e-6)
        way = torch.stack([x + turned[:, 0], y[:, None] + turned[:, 1]], -1)
        look = (way * torch.tensor([fx, fy], device=dev) + torch.tensor([cx, cy], device=dev)) / torch.tensor([w, h], device=dev) * 2 - 1
        blur = 0.7 * math.sin(self.angle) * (INDEX - 1) * self.cfg.pupil / 8e-4                 # the pupil sees this wide an angle through a small drop
        low = F.adaptive_avg_pool2d(picture, [min(max(math.ceil(side / f / blur), 1), had) for side, f, had in ((h, fy, picture.shape[2]), (w, fx, picture.shape[3]))])
        colour = F.grid_sample(low, look, padding_mode="border", align_corners=False)
        if sun is not None:
            colour = colour + _shine(way, sun[0][:, None, None], sun[1][:, None, None], max(blur / 2, SOFT)).permute(0, 3, 1, 2)
        colour = torch.lerp(colour, around[..., None, None], self.cfg.veil)
        return torch.cat([colour * share, share], 1)


    def _batches(self, ids, at):
        """Which part of the pattern each node [gh, gw] shows, by the cells round it (noise: by its own): ways to move it [2, M, gh, gw], weights."""
        (nx, ny), batch = self.cells, self.batch[ids]
        if not bool(batch.any()):
            return ((None, 1.0),)
        u = torch.where(batch[..., None] > 0, self._luck(batch, 0, ids)[..., 2:4], 0.0)
        q = (at + 1) / 2 * at.new_tensor([nx, ny]) - 0.5 * (not self.noise)
        low = q.floor()
        part = ((q - low - 0.5) / 0.4 + 0.5).clamp(0, 1)                                        # one set gives way to the other within a millimetre
        out = []
        if self.noise:                                                                          # the same for all boats: rows, then columns, is cheaper than node by node
            return ((u[:, low[:, 0, 1].long().clamp(0, ny - 1)][:, :, low[0, :, 0].long().clamp(0, nx - 1)].permute(3, 0, 1, 2), 1.0),)
        for i in ((0, 0), (1, 0), (0, 1), (1, 1)):
            c = low.long() + torch.tensor(i, device=at.device)
            weight = torch.where(torch.tensor(i, device=at.device) > 0, part, 1 - part).prod(-1)
            out.append((u[:, c[..., 1].clamp(0, ny - 1), c[..., 0].clamp(0, nx - 1)].permute(3, 0, 1, 2), weight))
        return out


def _shine(way, to, light, wide):
    """Light of the sun, `to` [.., 3], seen along `way` [.., 2] (tangents) and blurred over `wide` [rad]."""
    gap = 1 - (way[..., 0] * to[..., 0] + way[..., 1] * to[..., 1] + to[..., 2]) / (1 + way.square().sum(-1)).sqrt()
    return light * (torch.exp(-gap / wide ** 2) / (2 * math.pi * wide ** 2))[..., None]


def _soften(low, cells):
    """The light over WHITE in pictures [M, 3, h, w], spread over about `cells` of their pixels, and the rest over a few: a drop is looked through
    at a few points only, which would hit a spark or miss it. Without such light the same pictures."""
    over = (low - WHITE).clamp_min(0)
    if not bool((over > 0).any()):
        return low
    (h, w), c = low.shape[2:], max(1, round(cells))
    tent = low.new_tensor([1.0, 2.0, 1.0]) / 4
    tent = (tent[:, None] * tent)[None, None].expand(3, 1, 3, 3)
    blur = lambda x: F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), tent, groups=3)
    small = blur(F.avg_pool2d(F.pad(over, (0, -w % c, 0, -h % c)), c))
    wide = F.interpolate(small, scale_factor=c, mode="bilinear")[:, :, :h, :w] if c > 1 else small
    return blur(blur(low.clamp(max=WHITE))) + wide                                                  # single sparks on the sea too


def _splat(drop, speed):
    """[m^2] of glass that a drop of this diameter sweeps clear as it splashes: half as wide as it spreads, by eye (its rim is a few hundredths of a
    millimetre thin), and it spreads to drop x We^(1/4) (Clanet et al. 2004, from memory)."""
    return math.pi / 16 * drop ** 2.5 * speed.abs() * (WATER / TENSION) ** 0.5


def _swell(dev):
    """Two maps [.., 128, 128] that repeat. On TILE[0] of glass: waves on a sheet, crests mostly across, as height (1 rms) and slopes right and down
    [1/mm], with a rim for F.grid_sample. On 128 cells: shares, 1 on average, 0.4 to 1.6, 8 cells from one shred to the next."""
    key = f"swell{dev}"
    if key not in _tables:
        g, f = torch.Generator().manual_seed(8), torch.fft.fftfreq(128) * 128
        down, right = torch.meshgrid(f, f, indexing="ij")
        band = lambda k, mid, wide: torch.exp(-((k / mid).clamp_min(1e-3).log() / wide) ** 2)
        k = torch.hypot(down, 1.8 * right)
        wave = torch.fft.fft2(torch.randn(128, 128, generator=g)) * (band(k, 5, 0.45) + 0.12 * band(k, 14, 0.4))
        maps = torch.stack([torch.fft.ifft2(wave * v).real for v in (1.0, *(2j * math.pi * q / (TILE[0] * 1e3) for q in (right, down)))])
        shred = torch.fft.ifft2(torch.fft.fft2(torch.randn(128, 128, generator=g)) * band(torch.hypot(down, right), 16, 0.4)).real
        rank = torch.empty(128 * 128)
        rank[shred.flatten().argsort()] = (torch.arange(128 * 128) + 0.5) / 128 ** 2
        _tables[key] = F.pad((maps / maps[0].std())[None], (1, 1, 1, 1), mode="circular").to(dev), (0.4 + 1.2 * rank.view(128, 128)).to(dev)
    return _tables[key]


def _ripple(at):
    """[M, 3, h, w] height and slopes of the waves of _swell at places [M, h, w, 2] on the glass, in TILE[0]."""
    return F.grid_sample(_swell(at.device)[0].expand(len(at), -1, -1, -1), (at % 1 * 2 - 1) * (128 / 130), align_corners=False)


def _disc(count, pupil, dev):
    """[count, 2] places spread evenly over the opening of the lens, and how wide each of them is."""
    k = torch.arange(count, device=dev) + 0.5
    return torch.stack([(k / count).sqrt() * torch.cos(2.39996 * k), (k / count).sqrt() * torch.sin(2.39996 * k)], -1) * pupil / 2, pupil / math.sqrt(count)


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
