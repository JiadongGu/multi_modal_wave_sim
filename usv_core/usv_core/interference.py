"""Spray from bow slams: one cloud per boat, read by the lidar (interference_beams.py) and the camera (interference_camera.py) alike.

    cloud = SprayCloud(hull_cfg, num_boats, device=...)          # SprayCfg.light() as cfg: for training
    cloud.step(state, sea, t, dt, wind)          # after every physics or control step; state and sea at time t
    cloud.reset(ids)                             # boats that start again or were moved
    cloud.balls()                                # the same puffs as sensors see them: each one a handful of smaller ragged balls

The cloud is a fixed pool of puffs per boat. A puff is a ball of air holding drops of ONE size: position, velocity, radius,
water mass, drop diameter, age. mass 0 = empty slot, ignore the rest of it. Positions are env-local and must not jump: give
the voyage position (fleet.py) when a treadmill moves the boat. Spray never pushes on the boat.

Two sources, `source`. "beams" (default) aims at a picture that looks like spray, "wedge" is the older formula, kept as a setting; what
follows up to "Flight" about sides, streaks and fingers is the wedge.
Beams. splash.py gives, for the hull's shape, its attitude and its speeds against the water under the bow, place, direction, speed and water
along both sides. They are thrown while the bow goes down: at every step what splash.py says for the depth reached, less what has left
already. The rest is BY EYE, beside clips from boats, not measured:
  how much   water x `scale`, small slams twice that, none more than `most`; nothing at a mere touch, nor from water slower than 1-2.5 m/s or
             once the bow has slowed down: that only swells up and turns white. The lower side of a leaning boat throws e times more every `lean` deg
  where      the water of a side gathers into two plumes, one the larger, `gather` wide, where splash.py throws it in this slam: near the stem at
             first, moving aft as the bow goes down; a quarter washes low along the hull. `plume` = (0.22, 0.38), as set by eye on one clip and the
             default up to Jan 2027: at a place drawn there for each slam, 0.05-0.11 boat lengths too far aft of splash.py on our boat
  how fast   all of a plume moves alike, at twice the closing speed, in the direction splash.py gives; x `reach`, x `lift` upward, little of it
             ahead; its puffs differ by `round`, evenly within a ball, never toward the hull. After `before` it breaks into drops (`fine`), the air
             stops it, and it hangs as a veil that the wind carries aft and the gusts of a puff's own size widen. Up to LEE of the wind acts at
             once, the rest only in `shelter`: near the hull and inside its plume water is out of a strong wind
  plunge     a bow that goes in deeper than DEEP throws more (`most` x (depth / DEEP) ^ `plunge`) and further (`before` x depth / DEEP)
`stream` puffs a second. `slam`, `closing` and `slams` mean the same for both; `sides` is `closing` twice for the beams.
The boat is solid (`solid`), for both sources and all sensors. A puff leaves outside the side; one that comes against it keeps only its motion
along it; one that comes down on the deck, or into an open boat (full up to its rim), is landed, and counted in `aboard` too; so is one caught
under the bottom, as landed only. What of a puff's balls would reach into the boat is turned back outside. The hull is `outline`: the one of
HullCfg, or a method outline(x, z) of its own. Drops may fly over the deck, not through it.
Pieces. A puff of the beams is `lumps` small even balls, drawn out along its flight (`stretch`), a few outside its radius; the first one is thin
haze that fills it. All sensors see these balls. What one sensor hides agrees with the other within some 20 %, by design no closer
(for the beams; a wedge's spray hides 1.23-1.40 times as much from the camera as from the lidar).
White water (`foam` > 0; 66 KB a boat). Water that lands, and water that only swells up, whitens WHITE m^2 per kg on a grid of FOAM x FOAM cells that goes
around with the boat, drifts with the surface and fades in `foam` seconds. For a camera; it changes nothing else.
SprayCfg.light(): the same with half of the puffs, larger, of fewer and soft pieces, without foam: for training.

A slam. The keel at `bow_station` comes out of the water and returns at V > 0.093 sqrt(g L) (0.72 m/s for 6.1 m; Ochi: 12 ft/s
for a 520 ft ship, Froude-scaled). V is the closing speed of keel and water surface at the moment they meet, at most sqrt(g L),
a free fall from half a boat length. One slam makes one burst, whatever the time step.

Each side. A bow that also moves sideways through the water, or meets it at a slant, throws more on one side. In the plane across
the boat: U is the bow's speed toward a side, along the water; b the angle between that hull side and the water there (its deadrise
less the slant, 10-80 deg); r how fast rolling drops that side. Then the side closes with the water, along its normal, at
v cos(b), v = V + (2 / pi) U tan(b) + r, between 0 and sqrt(g L); v is kept in `sides` and takes the place of V for that side below.
2 / pi and not 1, because the two sides push the same water. Both that and the angle from the water are what Wagner's theory gives
for a wedge moving sideways and for a slanted one. Against the exact flow [10], eight cases read off its drawings (all in
tests/test_interference.py). It FAILS for a steep side near vertical: heeled 27 deg (sides 33 and 87 deg to the water) and 37 deg
(8 and 82), the exact flow throws 0.99 of the water to the flat side, this law 0.50. So it holds for heel up to about 20 deg, a
steep side up to about 70: heeled 10 and 20 deg (sides 50 / 70 and 25 / 65), 0.60 and 0.54 to the flat side, this law 0.50; moving
sideways at 0.36-1.7 V (sides 30 or 45), 0.60 / 0.79 / 0.95 / 0.93 to the side moved to, this law 0.63 / 0.82 / 0.95 / 0.95. Jets
5 % slow to 19 % fast; 38-43 % fast on a side the water nearly misses.

The burst. The bow enters like a wedge and the water leaves along the hull side as a thin jet (Wagner's theory, [1] ch. 2; exact for
small deadrise b, too fast for steep sides):
  speed     pi v / tan(b), twice the speed at which the wetted edge runs out; direction: outward, up along the hull side. So spray
            makes low wings, several times faster than the slam itself.
  water     water x density x L^2 v^2 / g [kg], half of it a side. In theory pi/16 h^2 per metre of each side for an entered depth
            h, whatever b.
  forward   the bow also pushes water aside: + push U sin(a) along the hull's outward normal (U: forward speed through the water,
            a: angle of the waterline to the keel). push 1: the water keeps only its motion along the hull; 2: mirror image, as [2].
  fingers   each side throws `fingers` streaks from random places along the waterline, 0.15 to 0.45 L ahead of midship, each with
            its own direction and an uneven share of the water (exponential). In a streak, one puff per entry of SHARES, from
            large slow drops (`slowest` times the jet speed) to small fast ones, linear in between [3], sizes lognormal in mass;
  mist      and one puff of mist, the `mist` share of its water in drops of `mist_drop`. It leaves the streak later, at a random
            moment up to 3 times the `sheet` flight. Little water, but it hangs in the air and takes much of the light.

Flight. First as a sheet, which the air hardly slows (taken as the largest drop), for `sheet` metres; then as drops: gravity, and
the drag of a single drop in the wind (Morrison's sphere, as in [3]). The radius grows by `entrain` per metre flown through the
air and, once the drops follow the air (after 1 / drag rate; heavy ones land first), by `gust` per metre of wind. A puff lands when
its centre meets the water, and is dropped as too thin when it takes less than `thin` of the light crossing its middle:
4.5 mass / (pi density diameter radius^2), from extinction = 3 x water per m^3 / (density x diameter).
Ledger [kg per boat]: thrown = in_air() + landed + thinned. A burst that finds the pool full replaces the thinnest puffs; that
water counts in `thinned` and, on its own, in `crowded`. How hard each boat slammed is kept in slam, closing, slams.

Lumps. Real spray is uneven, an even ball is not. So for whoever looks at it a puff is `lumps` smaller balls (`split`): uneven in size
and in water, wholly inside the puff, together FILL of its volume and all of its water, their middle of mass on its own. Each puff keeps
its lumps from birth to landing (`kind`); they move and grow with it. This changes only what is seen: paths, ledger and landing know
nothing of it, and lumps = 1, ragged = 0 gives the even puff. Uneven water hides less than even water: gaps stay open. How uneven a puff
of bow spray is, nobody has measured: FILL, the two spreads and the surface are ours, the surface chosen by eye.
Surface. A lump is thinner towards its edge, and torn: a ray that passes its middle at u (in radii, a vector) crosses exp(-ragged w) of the
even ball's chord, w = FADE u^2 + SWING n(u) and at least 0 (`wear`; n: waves of OCTAVES sizes, other ones for each lump). So a lump never
reaches beyond its ball, and its water is packed tighter by 1 / `kept`, the mean share of the chord that is left. `chord` is the one
formula for this; every sensor uses it (the Warp kernel of the lidar in its own copy, held to it by a test) and adds no edge of its own.
A ray sees one outline: the lump is a shape for each direction, not one solid, so its water differs a little from side to side.

Numbers. Nobody has measured the water a 6 m boat throws, so each boat draws its own values from the wide ranges in SprayCfg
(again at each reset). Read, the parts used: [1] Oliver 2002, Water entry and related problems, Oxford thesis. [2] Wagner 1933,
NACA TM 1139. [3] Hoes et al. 2016, OTC-27405. [4] Aalbers & Hoving 2019, POAC19-127. [5] Chen et al. 2023, Experimental study of
spray from wave impact, TU Delft. [6] Watanabe & Ingram 2016, Proc. R. Soc. A. [10] Semenov & Wu,
Water-entry of a wedge with rolled-up vortex sheet, J. Fluid Mech. (authors' copy, UCL Discovery 10040383), figures 7 and 10. Seen only quoted or in summaries: Ochi's threshold,
[7] arXiv 2505.21707, [8] ISO 2015 turbulence formula as given in Wind Energ. Sci. 11, 1853, [9] Ryerson 1995.
NOT seen, so no spray: the bottom slamming anywhere but at `bow_station`, and waves hitting the flat of the side, the usual hit in a sea
from abeam. NOT modelled: how long a slam lasts (the wedge's burst is instant), water shed without a slam (bow wave, planing, run-up of steep
waves), drops sheltering each other or dragging the air along (dense young puffs really fly further), drops torn apart by the air
(faster boats should make more mist) or drying, the air flow around the hull, water that runs off the deck.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import torch

from .constants import GRAVITY
from .conventions import BodyState, quat_to_matrix
from .hull import HullCfg
from .splash import Shape, beams

AIR_DENSITY, AIR_VISCOSITY = 1.225, 1.46e-5             # [kg/m^3], [m^2/s] at 15 C
SLAM_FROUDE = 0.093                                     # slam threshold / sqrt(g L)
DROP_RANGE = (14e-6, 7.7e-3)                            # [m] all drops are kept in here: the range caught on a ship [9]
STRIP = (0.15, 0.45)                                    # where the spray leaves, in boat lengths ahead of midship (our choice)
SHARES = (0.35, 0.30, 0.20, 0.12, 0.03)                 # water in the puffs of a streak, large drops first (numerical choice)
SUBSTEPS = (0.06, 0.24, 0.70)                           # parts of a step: drops are slowed most in the first milliseconds
FILL, KINDS = 0.5, 256                                  # volume of a puff's lumps / its own (overlaps counted twice); ways to lie, drawn once
FADE, SWING, OCTAVES = 4.0, 1.2, 5                       # surface of a lump: how it thins outwards, how torn it is, sizes of waves
HAZE = 0.12                                             # share of a beam puff's water that lies smoothly between its pieces
DEEP = 0.06                                             # [boat lengths] how deep a bow goes in before it counts as a plunge
LEE = 6.0                                               # [m/s] wind that new spray feels at once, more of it only in time (`shelter`)
PROBES, ROOM = 12, 0.02                                 # places looked at on a puff's way past the boat; [m] a puff's middle keeps off its side
FOAM, CELL = 128, 0.16                                  # cells of white water a side, and their size [m]; around and around as the boat goes on
WHITE = 1.0                                             # [m^2] water made white by 1 kg that lands. By eye
SMALL = 0.35                                            # share of a side's water in the smaller of its two plumes. By eye
PIECE = 0.16                                            # radius of a piece of the beams' puffs / the puff's, for 16 pieces
WAVES = 4.0                                             # [rad per radius of the lump] of the largest; each next is half as long and as high
TURN = ((0.36, 0.48, -0.80), (-0.80, 0.60, 0.00), (0.48, 0.64, 0.60))         # a rotation from each size of waves to the next
LUMP_SIZE, LUMP_WATER, LUMP_MOST = 0.3, 0.7, 0.7        # std of ln(radius) and of ln(water per m^3) among lumps; largest radius / the puff's

# what each setting may be; the ranges drawn from must lie inside
LIMITS = {"water": (0.0, 0.05), "deadrise": (10.0, 80.0), "slowest": (0.0, 1.0), "jitter": (0.0, 45.0), "push": (0.0, 2.0),
          "drop": DROP_RANGE, "mist": (0.0, 0.1), "mist_drop": (DROP_RANGE[0], 1e-3), "sheet": (0.0, 5.0),
          "start_radius": (0.01, 1.0), "entrain": (0.0, 1.0), "gust": (0.0, 0.5), "scale": (0.0, 2.0), "neck": (0.001, 0.1), "reach": (0.1, 1.5), "lift": (0.1, 1.5), "widen": (0.0, 1.0), "fine": DROP_RANGE, "before": (0.0, 1.0), "round": (0.0, 1.0)}


@dataclass
class SprayCfg:
    """(low, high) pairs are drawn per boat: water, mist and drop sizes evenly in their logarithm, the others evenly. Equal ends
    fix a value."""

    puffs: int = 640                                    # pool per boat
    fingers: int = 4                                    # wedge: streaks a side; a slam takes 12 x fingers puffs, here 48
    bow_station: float = 0.4                            # keel point watched for slams, boat lengths ahead of midship
    water: tuple[float, float] = (2e-4, 5e-3)           # 3-85 kg at V = 2.1 m/s for 6.1 m. Low: a 120 m frigate, 15-17 t a wave [3]
                                                        # at a V we put at 4-8 m/s. High: the theory above for an entered depth of
                                                        # 0.35 m; waves on a wall gave 12-105 l per metre at 1.2-2.6 m/s [4]
    deadrise: tuple[float, float] = (20.0, 50.0)        # [deg] hull side at the bow, from level: our range. Jets of 2.6-8.6 V;
                                                        # the fastest jets of waves on a wall: 3.5-7.4 sqrt(g depth) [5]
    slowest: tuple[float, float] = (0.1, 0.5)           # "much lower" [3], no number given: our range
    jitter: tuple[float, float] = (5.0, 15.0)           # [deg] std between streaks, up and sideways; a third of it inside one. Ours
    push: tuple[float, float] = (1.0, 2.0)
    drop: tuple[float, float] = (0.5e-3, 5e-3)          # [m] half of the water is in larger drops. Icing models: 2 mm [3]; 3-5 mm
                                                        # by the jet formula of [4] for a 2 cm sheet; 1-10 mm seen at a wall [5]
    drop_spread: float = 0.73                           # std of ln(diameter) [6]
    mist: tuple[float, float] = (1e-3, 3e-2)            # share of the water. Never measured near a boat. Waves of 0.15 m on a wall,
                                                        # no wind: 0.002-0.005 under 0.5 mm ([6], numbers turned into mass).
                                                        # Footage of a fast small boat: mist one cannot see through, so about
                                                        # 1 kg, some 1 % of a few seconds of spray (our estimate, very rough)
    mist_drop: tuple[float, float] = (0.5e-4, 3e-4)     # [m] falls at 0.07-1.2 m/s; the fine end of DROP_RANGE, our range
    sheet: tuple[float, float] = (0.4, 1.5)             # [m] broken up by 0.8 m above the water [6]; sheets rising 1-1.3 m [5]
    start_radius: tuple[float, float] = (0.05, 0.2)     # [m] our range
    entrain: tuple[float, float] = (0.03, 0.15)         # a narrow water jet, our range; turbulent thermals, where all the air
                                                        # moves along, 0.18 and up [7]
    gust: tuple[float, float] = (0.06, 0.16)            # turbulence / wind speed at sea, 2-10 m up in 5-20 m/s [8]
    thin: float = 0.01                                  # share of the light below which a puff no longer matters
    source: str = "beams"                               # "beams": splash.py, thrown while the bow goes down; "wedge": streaks, all at once
    scale: tuple[float, float] = (0.006, 0.02)           # water thrown / water of splash.py. Chosen by look
    reach: tuple[float, float] = (0.7, 0.9)             # speed of the spray over the water / that of splash.py, and its part upward once more.
    lift: tuple[float, float] = (0.35, 0.5)             # By eye: at 1 the wings stand over the horizon in every slam, unlike the clips
    fine: tuple[float, float] = (8e-4, 2e-3)             # [m] in place of `drop` for the beams: by eye, a veil and not single drops
    neck: tuple[float, float] = (0.015, 0.022)          # radius of the puffs of the beams where they leave, boat lengths
    widen: tuple[float, float] = (0.05, 0.10)           # in place of `entrain` for the beams
    stream: float = 2400.0                              # puffs a boat throws per second while its bow goes down
    bulk: float = 1.0                                   # radius of the puffs of the beams, times this: fewer puffs have to be larger
    specks: int = 400                                   # most dots a camera draws for one piece; 1: soft balls only
    foam: float = 2.5                                   # [s] white water left where spray lands fades in this time; 0: none kept
    most: float = 0.009                                 # [kg / m^3 of boat length cubed] the most a slam throws: 0.5 kg for 3.8 m, 2 kg for 6.1 m. By eye
    plunge: float = 3.0                                 # `most` grows with this power of the depth over DEEP (3 times at most), `before` with the depth itself. By eye
    shelter: float = 0.1                                # [s] time after which spray has felt most of a wind over LEE. By eye
    plume: tuple[float, float] | None = None            # where a plume leaves the side: where splash.py throws the water; (low, high): boat lengths ahead
                                                        # of midship, drawn at each slam. Up to Jan 2027: (0.22, 0.38)
    round: tuple[float, float] = (0.2, 0.35)            # how much its puffs differ in speed, all ways, over the speed they share: how round it grows
    gather: float = 0.05                                # how wide it is where it leaves, boat lengths
    lean: float = 9.0                                   # [deg] heel at which the lower side throws e times the water of the other
    before: tuple[float, float] = (0.06, 0.12)          # boat lengths flown before the water breaks into drops and the air stops it, in place of `sheet`
    solid: bool = True                                  # spray cannot pass through the boat
    stretch: float = 2.5                                # pieces of a puff lie along its flight, so many times longer than wide
    lumps: int = 16                                     # balls a sensor sees in each puff; 1: one ball
    ragged: float = 1.0                                 # how thin and torn they are towards the edge; 0: even balls with a sharp edge

    @classmethod
    def light(cls, **kw) -> "SprayCfg":
        """For training: half of the puffs, larger ones, of fewer and soft pieces, no foam. Hides about as much at the same place."""
        return cls(**{**dict(puffs=320, stream=1200.0, lumps=10, bulk=1.25, specks=1, foam=0.0), **kw})

    def __post_init__(self) -> None:
        for name, (lo, hi) in LIMITS.items():
            a, b = getattr(self, name)
            if not lo <= a <= b <= hi:
                raise ValueError(f"{name} must be (low, high) within {lo:g} to {hi:g}, got {(a, b)}")
        if not 1 <= self.fingers <= self.puffs // (2 * len(SHARES) + 2):
            raise ValueError(f"fingers must be at least 1, and puffs at least {2 * len(SHARES) + 2} x fingers")
        if not 0 < self.bow_station <= 0.5 or not 0 <= self.drop_spread <= 2 or not 0 <= self.thin <= 1:
            raise ValueError("bow_station must be within 0 to 0.5, drop_spread within 0 to 2, thin within 0 to 1")
        if not 1 <= self.lumps <= 64:
            raise ValueError(f"lumps must be within 1 to 64, got {self.lumps}")
        if not 0 <= self.ragged <= 2:
            raise ValueError(f"ragged must be within 0 to 2, got {self.ragged}")
        if self.source not in ("beams", "wedge") or (self.source == "beams" and self.lumps < 2):
            raise ValueError(f"source must be beams (with 2 lumps or more) or wedge, got {self.source}, {self.lumps} lumps")
        for name, lo, hi in (("stream", 1, 1e5), ("bulk", 0.1, 10), ("specks", 1, 400), ("foam", 0, 60), ("stretch", 1, 10), ("most", 1e-6, 1e3), ("shelter", 1e-3, 1e3), ("plunge", 0, 3), ("lean", 1.0, 1e3), ("gather", 0.005, 0.5)):
            if not lo <= getattr(self, name) <= hi:
                raise ValueError(f"{name} must be within {lo:g} to {hi:g}, got {getattr(self, name)}")


class Balls(NamedTuple):
    """Balls of drops, [N, P, lumps] and the place [.., 3]: lumps of puff p in row p; their drops are the puff's. Trace them with `chord`."""

    pos: torch.Tensor
    radius: torch.Tensor
    depth: torch.Tensor                                 # optical depth across all of the diameter
    phase: torch.Tensor                                 # which waves its surface has
    ragged: float                                       # 0: even balls
    specks: int = 400                                   # most dots a camera draws for one ball
    haze: bool = False                                  # the first ball of each puff is smooth haze


def wear(u, phase):
    """w of the top of the file for rays that pass at u [M, 3], in radii, the middle of lumps with these phases [M]."""
    p, n, high = WAVES * u + phase[:, None] * u.new_tensor([1.0, 1.7, 2.3]), 0.0, 1.0
    turn = u.new_tensor(TURN)
    for _ in range(OCTAVES):
        a, b, c = p.unbind(-1)
        n = n + high * (torch.sin(a) * torch.cos(b) + torch.sin(b) * torch.cos(c) + torch.sin(c) * torch.cos(a))
        p, high = 2 * p @ turn.T, high / 2
    return (FADE * u.square().sum(-1) + SWING * n).clamp_min(0.0)


def chord(to, d, radius, limit, phase, ragged: float):
    """Where rays from a sensor are inside balls: from, to [m], from 0 up to `limit`; nothing if from >= to. to: ball - sensor [.., 3], d: unit
    directions [.., 3], shapes that broadcast."""
    along = (to * d).sum(-1)
    gap = to - along[..., None] * d
    half = (radius.square() - gap.square().sum(-1)).clamp_min(0.0).sqrt()
    if ragged > 0:
        met = half > 0
        r, f = radius.expand(half.shape)[met], phase.expand(half.shape)[met]
        half[met] = half[met] * torch.exp(-ragged * wear(gap[met] / r[:, None], f))
    return (along - half).clamp_min(0.0), torch.minimum(along + half, limit)


@lru_cache(maxsize=32)
def kept(ragged: float) -> float:
    """Mean share of an even ball's water that is left when only its chords are cut: over 256 lumps, each from its own side."""
    if ragged == 0:
        return 1.0
    g, kw = torch.Generator().manual_seed(2), {"dtype": torch.float64}
    way = torch.randn(256, 3, generator=g, **kw)
    way = way / way.norm(dim=-1, keepdim=True)
    side = torch.linalg.cross(way, way.roll(1, -1) + 0.1)
    side = side / side.norm(dim=-1, keepdim=True)
    x = (torch.arange(41, **kw) - 20) / 20.5
    x, y = (v.reshape(-1, 1, 1) for v in torch.meshgrid(x, x, indexing="ij"))
    u = x * side + y * torch.linalg.cross(way, side)                                    # [rays, lumps, 3]
    phase = 20 * torch.rand(256, generator=g, **kw).expand(len(u), -1)
    even = (1 - u.square().sum(-1)).clamp_min(0.0).sqrt()
    return float((even * torch.exp(-ragged * wear(u.reshape(-1, 3), phase.reshape(-1)).view_as(even))).sum() / even.sum())


@lru_cache(maxsize=32)
def _lumps(lumps: int, device: torch.device, dtype: torch.dtype):
    """[KINDS, lumps] of a puff of radius 1 and depth 1: place [.., 3], radius, depth across the middle. The same in every process."""
    g, kw = torch.Generator().manual_seed(1), {"dtype": torch.float64}
    size = torch.exp(LUMP_SIZE * torch.randn(KINDS, lumps, generator=g, **kw))
    for _ in range(50):                                                                 # to FILL in all, none above LUMP_MOST
        size = (size * (FILL / size.pow(3).sum(1, keepdim=True)) ** (1 / 3)).clamp(max=LUMP_MOST)
    water = size ** 3 * torch.exp(LUMP_WATER * torch.randn(KINDS, lumps, generator=g, **kw))
    water = water / water.sum(1, keepdim=True)
    way = torch.randn(KINDS, lumps, 3, generator=g, **kw)
    place = way / way.norm(dim=-1, keepdim=True) * torch.rand(KINDS, lumps, 1, generator=g, **kw) ** (1 / 3)
    room = 0.999 - size                                                                 # so far from the middle and still inside
    place = place * room[..., None]
    for _ in range(300):                                                                # middle of mass to 0, then back inside
        place = place - (place * water[..., None]).sum(1, keepdim=True)
        place = place * (room / place.norm(dim=-1).clamp_min(1e-9)).clamp(max=1.0)[..., None]
    phase = 20 * torch.rand(KINDS, lumps, generator=g, **kw)
    return tuple(v.to(device, dtype) for v in (place, size, water / size ** 2, phase))


@lru_cache(maxsize=32)
def _pieces(lumps: int, device: torch.device, dtype: torch.dtype):
    """[KINDS, lumps] of a puff of radius 1 and depth 1, for the beams: small pieces, close in the middle, few outside. As _lumps."""
    g, kw = torch.Generator().manual_seed(1), {"dtype": torch.float64}
    size = PIECE * (16 / lumps) ** 0.5 * torch.exp(0.5 * torch.randn(KINDS, lumps, generator=g, **kw)).clamp(0.4, 2.5)
    water = size ** 2.5 * torch.exp(0.5 * torch.randn(KINDS, lumps, generator=g, **kw))
    size[:, 0], water[:, 0] = 0.8, 0.0                                                  # the first is the haze between the others
    water = water / water.sum(1, keepdim=True) * (1 - HAZE)
    water[:, 0] = HAZE
    skew = torch.linalg.qr(torch.randn(KINDS, 3, 3, generator=g, **kw))[0] * torch.exp(0.6 * torch.randn(KINDS, 1, 3, generator=g, **kw))
    place = 0.55 * torch.randn(KINDS, lumps, 3, generator=g, **kw) @ skew.transpose(1, 2)       # no two puffs the same shape
    place = place * (2.5 / place.norm(dim=-1, keepdim=True)).clamp(max=1.0)
    place[:, 0] = 0
    return tuple(v.to(device, dtype) for v in (place, size, water / size ** 2, 20 * torch.rand(KINDS, lumps, generator=g, **kw)))


def split(pos, radius, depth, kind, lumps: int, ragged: float = 0.0) -> Balls:
    """Puffs pos [N, P, 3], radius, depth [N, P] as `lumps` balls each. kind [N, P]: which of the KINDS ways each puff's lie."""
    if lumps == 1:
        phase = torch.zeros_like(radius) if ragged == 0 else 0.08 * kind.to(radius)
        return Balls(pos[:, :, None], radius[..., None], depth[..., None] / kept(ragged), phase[..., None], ragged)
    place, size, share, phase = (v[kind] for v in _lumps(lumps, pos.device, pos.dtype))
    return Balls(pos[:, :, None] + radius[..., None, None] * place, radius[..., None] * size, depth[..., None] * share / kept(ragged), phase, ragged)


def balls(cloud) -> Balls:
    """What a sensor sees: the lumps of a SprayCloud; anything else with pos, radius and depth() is taken as even puffs."""
    return cloud.balls() if hasattr(cloud, "balls") else split(cloud.pos, cloud.radius, cloud.depth(), None, 1)


def drag_rate(speed: torch.Tensor, diameter: torch.Tensor, density: float) -> torch.Tensor:
    """[1/s] k in dv/dt = -k (v - wind) for a drop moving through the air at `speed`. Sphere drag: Morrison 2013, up to Re 1e6."""
    re = (speed * diameter / AIR_VISCOSITY).clamp(1e-6, 1e6)
    a, b = re / 5.0, re / 2.63e5
    cd_re = 24 + re * (2.6 * a / (1 + a**1.52) + 0.411 * b**0.06 / (1 + b**8) + re**0.8 / 4.61e5)   # Cd x Re: finite at rest
    return 0.75 * AIR_DENSITY * AIR_VISCOSITY * cd_re / (density * diameter**2)


def _fly(pos, vel, wind, diameter, dt, density, sheet=None):
    """Move drops [N, P] by dt, the first `sheet` seconds of it as water not yet broken up. Each part of the step takes the drag
    rate of its middle and then the exact solution, so any step is stable. -> pos, vel, metres flown through the air."""
    down = torch.zeros_like(vel)
    down[..., 2] = -GRAVITY
    parts = [(dt * p, diameter) for p in SUBSTEPS]
    if sheet is not None:
        parts = [(sheet, torch.full_like(diameter, DROP_RANGE[1]))] + [((dt - sheet) * p, diameter) for p in SUBSTEPS]
    flown = 0.0
    for h, d in parts:
        rel, h = vel - wind, h[..., None]
        k = drag_rate(rel.norm(dim=-1), d, density)[..., None]
        mid = rel + (down - k * rel) * -torch.expm1(-0.5 * k * h) / k
        speed = mid.norm(dim=-1)
        k = drag_rate(speed, d, density)[..., None]
        a, x = down - k * rel, k * h
        once = -torch.expm1(-x) / k                                                         # integral of exp(-k s) over h
        twice = torch.where(x < 0.05, h**2 * (0.5 - x / 6 + x * x / 24), (h - once) / k)    # and again; series where that cancels
        pos, vel = pos + vel * h + a * twice, vel + a * once
        flown = flown + speed * h[..., 0]
    return pos, vel, flown


def outline(hull: HullCfg, x, z):
    """The solid boat, in its own frame (x ahead of midship, z over the still water line): half its breadth there and the height of its deck, with
    sheer. Beyond its ends the half breadth is negative. An open boat counts as full up to its rim. A hull with a method outline(x, z) of its own
    (tubes, say) is asked instead."""
    if hasattr(hull, "outline"):
        return hull.outline(x, z)
    half = torch.zeros_like(x) + hull.breadth(x) / 2                                            # a plain number for a hull as wide all along
    if hull.shape == "planing":
        keel = hull.keel_rise(x) - hull.draft
        half = torch.minimum((z - keel).clamp_min(0.0) / max(math.tan(math.radians(hull.deadrise)), 1e-3), hull.chine(x) / 2)
    elif hull.shape in ("wigley", "wedge"):
        keel, half = torch.full_like(x, -hull.draft), half * (1 - (-z / hull.draft).clamp(0, 1) ** (2 if hull.shape == "wigley" else 1))
    else:
        keel = torch.full_like(x, -hull.draft)
    off = (x.abs() - hull.length / 2).clamp_min(0.0) + (keel - z).clamp_min(0.0)                 # past the ends, or under the keel
    return torch.where(off > 0, -off, half), hull.freeboard + hull.bow_rise(x)


class SprayCloud:
    """Puffs [N, P]: pos, vel [N, P, 3]; radius, mass, drop, age, kind (which lumps) [N, P]. Ledger [N]: thrown, landed, thinned, crowded [kg].
    Last step [N]: slam (bool), closing [m/s], sides [N, 2] the same for the left and right side, 0 without a slam; slams counts them."""

    def __init__(self, hull: HullCfg, num_boats: int, cfg: SprayCfg | None = None, device: torch.device | str = "cpu",
                 dtype: torch.dtype = torch.float32, seed: int = 0) -> None:
        self.hull, self.cfg, self.num_boats = hull, cfg or SprayCfg(), num_boats
        self.device, self.dtype = torch.device(device), dtype
        self._gen = torch.Generator(device=self.device).manual_seed(seed)
        n, p, kw = num_boats, self.cfg.puffs, {"device": self.device, "dtype": dtype}
        self.pos, self.vel = torch.zeros(n, p, 3, **kw), torch.zeros(n, p, 3, **kw)
        self.radius, self.mass, self.drop, self.age = (torch.zeros(n, p, **kw) for _ in range(4))
        self._under = torch.zeros(n, p, device=self.device, dtype=torch.bool)           # caught under the boat's bottom: down
        self._sheet = torch.zeros(n, p, **kw)                                           # [s] left before it breaks into drops
        self._first = (torch.arange(n, device=self.device)[:, None] * 59 + torch.arange(p, device=self.device)) % KINDS
        self.kind = self._first.clone()                                                 # no random numbers: the cloud's own stay as they are
        # double precision: small parcels are added to large totals
        self.thrown, self.landed, self.thinned, self.crowded, self.aboard = (
            torch.zeros(n, device=self.device, dtype=torch.float64) for _ in range(5))
        self.slams = torch.zeros(n, device=self.device, dtype=torch.long)
        self.slam, self.closing = torch.zeros(n, device=self.device, dtype=torch.bool), torch.zeros(n, **kw)
        self.sides = torch.zeros(n, 2, **kw)
        self._gap, self._rate = torch.full((n,), math.nan, **kw), torch.full((n,), math.nan, **kw)
        self._bow = torch.full((n, 3), math.nan, **kw)                                  # slant, speed across, roll at the last step
        self._last_dt, self._last_balls, self._tick = 0.0, None, 0
        self.boat = torch.full((n, 3), math.nan, device=self.device, dtype=torch.float64), torch.zeros(n, 3, 3, device=self.device, dtype=torch.float64)    # place, rows to the world
        self._from = torch.zeros(n, p, 3, **kw)                                         # where each puff was at the last step, seen from the boat
        self.shape = Shape.of(hull).to(self.device, dtype)
        self.foam = torch.zeros(n, FOAM, FOAM, **kw) if self.cfg.foam > 0 else None     # white water: covered area of each cell / its own
        self.drift = torch.zeros(n, 2, **kw)                                            # [m] how far the surface has carried it
        self.level = torch.zeros(n, 4, **kw)                                            # height of the water 4 m ahead, behind, left, right in x and y
        self._given = torch.zeros(n, len(self.shape.x), 2, **kw)                        # [kg] thrown in this slam so far, by place and side
        self._flew = torch.zeros_like(self._given)                                      # [kg] the part of it that is spray, with plume=None
        self._since = torch.full((n,), math.inf, **kw)                                  # [s] since the bow touched; inf: not going down
        self._hit = torch.zeros(n, **kw)                                                # [m/s] how fast the bow touched
        self._plume = torch.zeros(n, 2, 2, **kw)                                        # where the two plumes of each side stand
        self._torn = torch.zeros(n, 6, **kw)                                            # how this slam's edge is torn
        self.draw = {name: torch.zeros(n, **kw) for name in LIMITS}                     # each boat's own numbers
        x = self.cfg.bow_station * hull.length
        self._keel = torch.tensor([x - hull.com[0], -hull.com[1], -hull.draft - hull.com[2]], **kw)
        self._half = max(hull.breadth(x), 0.2 * hull.beam) / 2                           # the hull's sides there
        self._ends = torch.linspace(-0.49, 0.49, 9, **kw) * hull.length
        self._across = torch.tensor([[0.0, 0.0, 0.0], [0.0, self._half, 0.0], [0.0, -self._half, 0.0]], **kw)
        self._com = torch.tensor(hull.com, **kw)
        self._side = torch.tensor([1.0, -1.0], **kw).repeat_interleave(self.cfg.fingers)
        self._share = torch.tensor(SHARES, **kw)
        self.reset()

    def in_air(self) -> torch.Tensor:
        """[N] water aloft [kg]."""
        return self.mass.sum(-1, dtype=torch.float64)

    def depth(self) -> torch.Tensor:
        """[N, P] optical depth across the middle of each puff; light crossing it falls to exp(-depth). 0 for empty slots."""
        return 4.5 * self.mass / (math.pi * self.hull.density * (self.drop * self.radius**2).clamp_min(1e-12))

    def balls(self) -> Balls:
        """What every sensor sees now; worked out once for all of them, and again when anything of the cloud has changed."""
        parts = (self.pos, self.vel, self.radius, self.mass, self.drop, self.kind, *self.boat)
        now = [self._tick, *((id(v), 0 if v.is_inference() else v._version) for v in parts)]         # inference mode counts no changes: there step() and reset() do
        if self._last_balls is None or self._last_balls[0] != now:
            self._last_balls = now, self._balls(), parts                                # parts: kept, so that no id is used again
        return self._last_balls[1]

    def _balls(self) -> Balls:
        """The puffs as sensors see them: `lumps` balls each, the same ones from birth to landing."""
        if self.cfg.source == "wedge":
            return split(self.pos, self.radius, self.depth(), self.kind, self.cfg.lumps, self.cfg.ragged)
        place, size, share, phase = (v[self.kind] for v in _pieces(self.cfg.lumps, self.device, self.dtype))
        way = self.vel / self.vel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        place = place + (self.cfg.stretch - 1) * (place @ way[..., None]) * way[:, :, None]
        depth = self.depth()[..., None] * share
        depth[..., 0] = depth[..., 0].clamp(max=0.8)
        return Balls(self._outside(self.pos[:, :, None] + self.radius[..., None, None] * place, self.radius[..., None] * size), self.radius[..., None] * size, depth, phase, 0.0,
                     self.cfg.specks, True)

    def _outside(self, points, size):
        """points [N, P, K, 3] of the puffs, turned back where they reach into the boat."""
        reach = 3 * self.cfg.stretch * self.radius[..., None].clamp(max=1.0)
        near = (self.mass > 0) & ((self.pos.to(torch.float64) - self.boat[0][:, None]).abs().amax(-1, keepdim=True) < self.hull.length / 2 + 1 + reach)[..., 0]
        b, p = near.nonzero(as_tuple=True)
        if not self.cfg.solid or len(b) == 0:
            return points
        k = points.shape[2]
        points = points.clone()
        points[b, p] = self.keep_out(b.repeat_interleave(k), p.repeat_interleave(k), points[b, p].flatten(0, 1), size[b, p].flatten()).view(-1, k, 3)
        return points

    def reset(self, ids=None) -> None:
        """Clear these boats (None: all): no puffs, ledger at zero, new numbers drawn, no slam on the first step after."""
        ids = torch.arange(self.num_boats, device=self.device) if ids is None else torch.as_tensor(ids, device=self.device)
        for v in (self.pos, self.vel, self.radius, self.mass, self.drop, self.age, self._sheet, self.thrown, self.landed,
                  self.thinned, self.crowded, self.aboard, self.slams, self.slam, self.closing, self.sides):
            v[ids] = 0
        self.kind[ids] = self._first[ids]
        self._tick += 1
        self.boat[0][ids] = math.nan
        self._since[ids], self._given[ids], self.drift[ids] = math.inf, 0.0, 0.0
        if self.foam is not None:
            self.foam[ids] = 0.0
        self._gap[ids] = self._rate[ids] = self._bow[ids] = math.nan
        for name, v in self.draw.items():
            lo, hi = getattr(self.cfg, name)
            u = self._rand(v[ids].shape)
            logs = name in ("water", "scale", "fine", "drop", "mist", "mist_drop") and lo > 0
            v[ids] = (lo * (hi / lo) ** u if logs else lo + (hi - lo) * u).clamp(lo, hi)

    def _rand(self, shape, normal=False):
        return (torch.randn if normal else torch.rand)(shape, generator=self._gen, device=self.device, dtype=self.dtype)

    def step(self, state: BodyState, sea, t, dt: float, wind=None) -> None:
        """Advance to time t, dt after the last call. wind: (x, y) or (x, y, z) [m/s] where the spray flies (about 0.8 of the
        10 m wind), a tensor [N, 2 or 3], or a function (points [N, P, 3], t) -> [N, P, 3] asked where each puff is
        (weather.Wind.at); None: still air."""
        if not 0 < dt < math.inf:
            raise ValueError(f"dt must be positive, got {dt!r}")
        n, p = self.mass.shape
        self._tick += 1
        air = torch.zeros(n, 3, device=self.device, dtype=self.dtype)
        if wind is not None and not callable(wind):
            w = torch.as_tensor(wind, device=self.device, dtype=self.dtype)
            air[:, :w.shape[-1]] = w
        steps = torch.full((n, p), dt, device=self.device, dtype=self.dtype)
        now = state.pos.to(torch.float64), quat_to_matrix(state.quat).transpose(-1, -2).to(torch.float64)
        fresh = torch.isnan(self.boat[0][:, :1])                                        # the first step after a reset
        was = torch.where(fresh, now[0], self.boat[0]), torch.where(fresh[..., None], now[1], self.boat[1])
        self._from, self.boat = self._seen(self.pos, *was), now
        if self.foam is not None:
            self._float(state, sea, t, dt)
        steps = (self._burst if self.cfg.source == "wedge" else self._throw)(state, sea, t, dt, steps)

        whole = torch.minimum(steps, self._sheet)
        size = self.drop.clamp_min(DROP_RANGE[0])
        air = wind(self.pos, t).to(self.pos) if callable(wind) else air[:, None].expand(n, p, 3)
        if self.cfg.source == "beams":                                                  # low by the hull and inside its plume water feels a strong wind only little by little
            blows = air.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            late = -torch.expm1(-(self.age + steps / 2) / self.cfg.shelter)[..., None]
            air = air * (blows.clamp(max=LEE) + (blows - LEE).clamp_min(0.0) * late) / blows
        self.pos, self.vel, flown = _fly(self.pos, self.vel, air, size, steps, self.hull.density, whole)
        self._sheet = self._sheet - whole
        settle = drag_rate((self.vel - air).norm(dim=-1), size, self.hull.density)
        follow = -torch.expm1(-settle * self.age) * (self._sheet <= 0)                  # share of the gusts the drops have taken up
        # a puff is torn apart by the gusts of its own size, which are weaker than the whole wind's (Richardson: as the third root)
        eddies = (self.radius / 4).clamp(max=1.0) ** (1 / 3) if self.cfg.source == "beams" else 1.0
        self.radius = (self.radius + (self.cfg.bulk * self.draw["widen"] if self.cfg.source == "beams" else self.draw["entrain"])[:, None] * flown
                       + (self.draw["gust"][:, None] * air[..., :2].norm(dim=-1)) * steps * follow * eddies)
        self.age = self.age + steps
        aboard = self._stop(state) if self.cfg.solid else torch.zeros_like(self.mass, dtype=torch.bool)

        down = ~aboard & (self._under | ~(self.pos[..., 2] > sea.height(self.pos[..., :2], t)))         # written so that NaN lands
        thin = ~down & ~aboard & ~(self.depth() >= self.cfg.thin)
        self.landed += (self.mass * (down | aboard)).sum(-1, dtype=torch.float64)
        self.aboard += (self.mass * aboard).sum(-1, dtype=torch.float64)
        self.thinned += (self.mass * thin).sum(-1, dtype=torch.float64)
        gone = down | thin | aboard
        if self.foam is not None:
            self._whiten(self.pos[..., :2] + self.radius[..., None] * self._rand((n, p, 2), normal=True), self.mass * down)
        for name in ("pos", "vel", "radius", "mass", "drop", "age", "_sheet"):
            v = getattr(self, name)
            setattr(self, name, v.masked_fill(gone[..., None] if v.dim() == 3 else gone, 0.0))

    def _seen(self, points, place, rows):
        """points [N, K, 3] as the boat sees them: x ahead of midship, y to the left, z over its still water line."""
        return ((points.to(torch.float64) - place[:, None]) @ rows.transpose(-1, -2)).to(self.dtype) + self._com

    def _stop(self, state):
        """The boat is solid. A puff that came against its side stays outside and keeps only its motion along it; one that came down on the deck,
        or into an open boat, is aboard. The way since the last step is looked at in PROBES places, as the moving boat sees it. -> [N, P] aboard."""
        aboard = torch.zeros_like(self.mass, dtype=torch.bool)
        end, L, B = self._seen(self.pos, *self.boat), self.hull.length, self.hull.beam
        top = max(float(outline(self.hull, self._ends, torch.zeros_like(self._ends))[1].max()), self.hull.freeboard)
        low, high = torch.minimum(self._from, end), torch.maximum(self._from, end)
        close = (self.mass > 0) & (low[..., 0] < L / 2 + 0.2) & (high[..., 0] > -L / 2 - 0.2) & (low[..., 1] < B / 2 + 0.2) & (high[..., 1] > -B / 2 - 0.2) \
            & (low[..., 2] < top) & (high[..., 2] > -self.hull.draft)
        b, p = close.nonzero(as_tuple=True)
        self._under[:] = False
        if len(b) == 0:
            return aboard
        a, e, room = self._from[b, p], end[b, p], self.radius[b, p].clamp(max=ROOM)
        u = torch.arange(PROBES + 1, device=self.device, dtype=self.dtype) / PROBES
        way = a[:, None] + (e - a)[:, None] * u[:, None]                                            # [M, PROBES + 1, 3]
        half, deck = outline(self.hull, way[..., 0], way[..., 2])
        over = way[..., 2] >= deck
        inside = (way[..., 1].abs() < half) & ~over                                                # in the boat itself; near its side counts at the end only
        across = a[:, 1] / (a[:, 1] - e[:, 1])                                                      # where it passes the middle line, if it does: the bow is thin
        cut = a + (e - a) * across.nan_to_num(0.0)[:, None]
        wide, rim = outline(self.hull, cut[:, 0], cut[:, 2])
        inside[:, -1] |= (across > 0) & (across < 1) & (wide > 0) & (cut[:, 2] < rim)
        hit = inside.any(1)
        first = inside.float().argmax(1).clamp_min(1)
        row = torch.arange(len(b), device=self.device)
        before = way[row, first - 1]
        wide, _ = outline(self.hull, before[:, 0], torch.minimum(before[:, 2], deck[row, first - 1] - 1e-3))
        fell = hit & over[row, first - 1] & (before[:, 1].abs() < wide)                             # from over the deck, down through it
        half, deck = outline(self.hull, e[:, 0], e[:, 2])
        lean = ~fell & (e[:, 1].abs() < half + room) & (e[:, 2] < deck) & (half > 0)                # beside it: a radius off
        out = (hit & ~fell) | lean
        side = torch.where(torch.where(hit, before[:, 1], e[:, 1]) < 0, -1.0, 1.0).to(self.dtype)
        # along the side: no longer inward, seen from the boat
        near = 0.05
        ahead, above = (outline(self.hull, e[:, 0] + dx, (e[:, 2] + dz).clamp(-self.hull.draft + near, None))[0].clamp_min(0.0) for dx, dz in ((near, 0.0), (0.0, near)))
        flat = half.clamp_min(0.0)
        normal = torch.stack([(flat - ahead) / near, torch.ones_like(flat), (flat - above) / near], -1).clamp(-3, 3)
        normal = normal * torch.stack([torch.ones_like(side), side, torch.ones_like(side)], -1)
        normal = normal / normal.norm(dim=-1, keepdim=True)
        rows = self.boat[1][b].to(self.dtype)
        arm = (self.pos[b, p] - state.pos[b].to(self.dtype))
        hull = state.lin_vel[b].to(self.dtype) + torch.linalg.cross(state.ang_vel[b].to(self.dtype), arm)
        rel = ((self.vel[b, p] - hull)[:, None] @ rows.transpose(1, 2))[:, 0]
        rel = rel - (rel * normal).sum(-1, keepdim=True).clamp(max=0.0) * normal
        place = e.clone()
        # what came against the side does not slip under the bottom: it stays off the side as it is at the height where it came
        broad = outline(self.hull, torch.where(hit, e[:, 0].clamp(-0.499 * L, 0.499 * L), e[:, 0]), torch.minimum(torch.maximum(e[:, 2], torch.where(hit, before[:, 2], a[:, 2])), deck - 1e-3))[0]
        place[:, 1] = side * torch.maximum(side * e[:, 1], (broad + room) * (broad > 0))
        o = out.nonzero()[:, 0]
        self.pos[b[o], p[o]] = (self.boat[0][b[o]] + ((place[o] - self._com).to(torch.float64)[:, None] @ self.boat[1][b[o]])[:, 0]).to(self.dtype)
        self.vel[b[o], p[o]] = hull[o] + (rel[o][:, None] @ rows[o])[:, 0]
        aboard[b, p] = fell
        wide, rim = self._brim(torch.stack([e[:, 0], e[:, 1], torch.full_like(e[:, 2], 1e3)], -1))
        self._under[b, p] = ~fell & (self.age[b, p] > 0.15) & (e[:, 1].abs() < wide - ROOM) & (e[:, 2] < 0) & (half < e[:, 1].abs())       # under the bottom
        return aboard

    def _brim(self, q):
        """outline() at q, or at the brim for what lies higher."""
        _, deck = outline(self.hull, q[:, 0], q[:, 2])
        return outline(self.hull, q[:, 0], torch.minimum(q[:, 2], deck - 1e-3))[0], deck

    def keep_out(self, b, p, points, size):
        """What reaches from a puff into the boat is turned back at its side: points [M, 3] of puffs p of boats b, each `size` [M] in radius. A puff
        beside the boat shows outside it only; one that flies over the deck may show there, but not in it."""
        if not self.cfg.solid or len(b) == 0:
            return points
        rows, boat = self.boat[1][b].to(points), self.boat[0][b]
        own = lambda q: ((q.to(torch.float64) - boat).to(points)[:, None] @ rows.transpose(1, 2))[:, 0] + self._com.to(points)
        q, c = own(points), own(self.pos[b, p])
        half, deck = self._brim(q)
        wide, rim = self._brim(c)
        side = torch.where(c[:, 1] < 0, -1.0, 1.0)
        beside = c[:, 1].abs() >= wide
        free = ((c[:, 2] - rim) / 0.3).clamp(0, 1)                                            # high over the rim it may lean over the boat
        deep = half + size - side * q[:, 1]
        turned = side * (half + size + deep.clamp(max=0.5))
        low = q[:, 2] - size < deck
        y = torch.where(low, turned, q[:, 1] + (1 - free) * (turned - q[:, 1]))
        y = torch.where(beside & (deep > 0) & (half > 0), y, q[:, 1])
        z = torch.where(~beside & (q[:, 1].abs() < half + size) & low & (half > 0), deck + size, q[:, 2])
        moved = ((y != q[:, 1]) | (z != q[:, 2])) & torch.isfinite(q[:, 0])                         # not before the first step: no boat yet
        new = (boat + ((torch.stack([q[:, 0], y, z], -1) - self._com.to(points)).to(torch.float64)[:, None] @ self.boat[1][b])[:, 0]).to(points)
        return torch.where(moved[:, None], new, points)

    def _float(self, state, sea, t, dt):
        """White water fades and goes where the water goes. For a camera: where boat and water are."""
        self.foam = self.foam * math.exp(-dt / self.cfg.foam)
        here = state.pos[:, None, :2]
        self.drift = self.drift + sea.velocity(torch.cat([here, torch.zeros_like(here[..., :1])], -1), t)[:, 0, :2].to(self.dtype) * dt
        self.level = sea.height(here + here.new_tensor([[4, 0], [-4, 0], [0, 4], [0, -4]]), t).to(self.dtype)
        # the cells go around: what the boat has left behind must not come back ahead of it
        middle = ((state.pos[:, :2] - self.drift) / CELL).floor()[..., None]
        off = torch.remainder(torch.arange(FOAM, device=self.device) - middle + FOAM / 2, FOAM) - FOAM / 2                   # [N, 2, FOAM]
        keep = (off.abs() < FOAM / 2 - 4).to(self.dtype)
        self.foam = self.foam * keep[:, 0, :, None] * keep[:, 1, None]

    def _whiten(self, at, mass, ids=None):
        """mass [M, K] kg of water land at `at` [M, K, 2]: shared among the four cells around."""
        ids = torch.arange(self.num_boats, device=self.device) if ids is None else ids
        q = (at - self.drift[ids, None]) / CELL - 0.5
        low, row = q.floor(), ids[:, None].expand(mass.shape)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            c = low + q.new_tensor([dx, dy])
            i = torch.remainder(c, FOAM).long().clamp(0, FOAM - 1)
            self.foam.view(-1).index_add_(0, ((row * FOAM + i[..., 0]) * FOAM + i[..., 1]).flatten(),
                                          (mass * WHITE / CELL ** 2 * (1 - (q - c).abs()).prod(-1)).flatten())

    def _burst(self, state: BodyState, sea, t, dt, steps):
        """Find the slams since the last call and put their puffs in the pool. Returns `steps` with the time each puff has to
        fly: new ones left when keel and water met, somewhere inside the step."""
        c, d, L, n = self.cfg, self.draw, self.hull.length, self.num_boats
        f, b = 2 * c.fingers, len(SHARES) + 1                                           # streaks, puffs in each
        k = f * b
        R = quat_to_matrix(state.quat).transpose(-1, -2)                                # once: rows to the world, v @ R; v @ R.T back
        points = (self._keel + self._across).to(state.pos) @ R
        bow = state.pos + points[:, 0]                                                  # the keel; then below its left and right side
        surface = sea.height(state.pos[:, None, :2] + points[..., :2], t)               # [N, 3]
        gaps = (state.pos[:, None, 2] + points[..., 2] - surface).to(self.dtype)
        gap = gaps[:, 0]
        rate = (self._gap - gap) / dt                                                   # mean closing speed over the step
        part = (self._gap / (self._gap - gap)).clamp(0.0, 1.0)                          # where in the step they met
        bend = (rate - self._rate) / (0.5 * (dt + self._last_dt))                       # and how fast it was changing
        V = rate + torch.nan_to_num((part - 0.5) * dt * bend)
        top = math.sqrt(GRAVITY * L)
        slam = (self._gap > 0) & (gap <= 0) & (V > SLAM_FROUDE * top)                   # False for NaN: first step, after a reset
        V = torch.where(slam, V, 0.0).clamp(max=top)
        left = torch.where(slam, (1 - part) * dt, 0.0)
        # the same moment, across the boat: slant of the water (+: higher up the left side), speed to the left along it, roll
        water = sea.velocity(torch.cat([bow[:, None, :2], surface[:, :1, None]], -1), t)[:, 0]
        through, turn = (torch.stack([state.lin_vel - water, state.ang_vel], 1) @ R.transpose(-1, -2)).to(self.dtype).unbind(1)
        moves = through + torch.linalg.cross(turn, self._keel.expand(n, 3))
        slant = torch.asin(((gaps[:, 2] - gaps[:, 1]) / (2 * self._half)).clamp(-0.9, 0.9))
        left_ward = (moves[:, 1] - turn[:, 0] * self.hull.draft / 2) * torch.cos(slant) + moves[:, 2] * torch.sin(slant)
        now = torch.stack([slant, left_ward, -turn[:, 0] * self._half / 2], 1)          # middle of each side, halfway up to the waterline
        met = torch.where(slam[:, None], self._bow + part[:, None] * (now - self._bow), 0.0)[..., None] * self._side[[0, -1]]
        rise = torch.deg2rad(d["deadrise"])
        angle = (rise[:, None] - met[:, 0]).clamp(*map(math.radians, LIMITS["deadrise"]))                       # [N, 2] to the water
        sides = (V[:, None] + 2 / math.pi * met[:, 1] * torch.tan(angle) + met[:, 2]).clamp(0.0, top) * slam[:, None]
        self._gap, self._rate, self._bow, self._last_dt = gap, rate, now, dt
        self.slam, self.closing, self.sides, self.slams = slam, V, sides, self.slams + slam

        # each streak: a place on the waterline, a direction, a share of the water
        def spread(v):                                                                  # [N, f] -> [N, k], puff by puff
            return v.repeat_interleave(b, 1)

        x = spread(L * (STRIP[0] + (STRIP[1] - STRIP[0]) * self._rand((n, f))))
        side = self._side.repeat_interleave(b)
        if self.hull.shape == "wigley":
            half, normal = self.hull.beam / 2 * (1 - (2 * x / L) ** 2), torch.atan(4 * self.hull.beam * x / L**2)
        else:
            half, normal = torch.full_like(x, self.hull.beam / 2), torch.zeros_like(x)
        start = torch.stack([x, side * half, torch.zeros_like(x)], -1) - self._com
        start = start.to(state.pos) @ R + (state.pos - state.lin_vel * left[:, None])[:, None]
        radius = d["start_radius"][:, None].expand(n, k)
        z = sea.height(start[..., :2], t).to(self.dtype) + radius
        start = torch.cat([start[..., :2].to(self.dtype), z[..., None]], -1)
        portion = -torch.log(self._rand((n, f)).clamp_min(1e-6))
        inside = torch.cat([self._share * (1 - d["mist"][:, None]), d["mist"][:, None]], 1).repeat(1, f)
        portion = spread(portion / portion.sum(1, keepdim=True)) * inside

        # each puff: large drops slow, small drops fast, the mist last
        r, last = self._rand((n, k)), torch.arange(k, device=self.device) % b == b - 1
        rank = ((torch.arange(b, device=self.device).repeat(f) + r) / (b - 1)).clamp(max=1.0)                   # 1: fastest
        top = self._share.cumsum(0).roll(1) * (torch.arange(b - 1, device=self.device) > 0)
        # share of the streak's water in larger drops than its own
        larger = torch.cat([top, top[:1]]).repeat(f) + r * torch.cat([self._share, self._share[:1]]).repeat(f)
        drop = d["drop"][:, None] * torch.exp(-c.drop_spread * torch.special.ndtri(larger.clamp(1e-4, 1 - 1e-4)))
        drop = torch.where(last, d["mist_drop"][:, None], drop).clamp(*DROP_RANGE)
        slowest = d["slowest"][:, None]
        full = (math.pi * sides / torch.tan(angle)).repeat_interleave(k // 2, 1)
        jet = full * (slowest + (1 - slowest) * rank)
        wobble = torch.deg2rad(d["jitter"])[:, None] * torch.stack(
            [spread(self._rand((n, f), normal=True)) + self._rand((n, k), normal=True) / 3 for _ in range(2)])
        up, turned = rise[:, None] + wobble[0], normal + wobble[1]
        ahead = through[:, :1].clamp_min(0.0)
        aside = d["push"][:, None] * ahead * torch.sin(normal)
        vel = torch.stack([jet * torch.cos(up) * torch.sin(turned) + aside * torch.sin(normal),
                           side * (jet * torch.cos(up) * torch.cos(turned) + aside * torch.cos(normal)),
                           jet * torch.sin(up)], -1)
        vel = (vel.to(state.pos) @ R + water[:, None]).to(self.dtype)
        sheet = d["sheet"][:, None] / full.clamp_min(1e-6) * torch.where(last, 1 + 2 * r, 1.0)

        # into the pool: empty slots first, then the thinnest puffs
        mass = (d["water"] * self.hull.density * L**2 / GRAVITY)[:, None] * sides.repeat_interleave(k // 2, 1) ** 2 * portion
        slot = torch.where(self.mass > 0, self.depth(), -1.0).topk(k, largest=False).indices
        on = slam[:, None]
        pushed_out = (self.mass.gather(1, slot) * on).sum(-1, dtype=torch.float64)
        self.thinned += pushed_out
        self.crowded += pushed_out
        self.thrown += (mass * on).sum(-1, dtype=torch.float64)
        for name, new in (("radius", radius), ("mass", mass), ("drop", drop), ("age", torch.zeros_like(x)),
                          ("_sheet", sheet)):
            old = getattr(self, name)
            setattr(self, name, old.scatter(1, slot, torch.where(on, new, old.gather(1, slot))))
        born = (self._first + 101 * self.slams[:, None]) % KINDS                        # new puffs, other lumps than the last in that slot
        self.kind = self.kind.scatter(1, slot, torch.where(on, born, self.kind).gather(1, slot))
        slot3 = slot[..., None].expand(n, k, 3)
        self.pos = self.pos.scatter(1, slot3, torch.where(on[..., None], start, self.pos.gather(1, slot3)))
        self.vel = self.vel.scatter(1, slot3, torch.where(on[..., None], vel, self.vel.gather(1, slot3)))
        seen = self._seen(start + (state.lin_vel * left[:, None])[:, None].to(self.dtype), *self.boat)
        self._from = self._from.scatter(1, slot3, torch.where(on[..., None], seen, self._from.gather(1, slot3)))
        return steps.scatter(1, slot, torch.where(on, left[:, None], steps.gather(1, slot)))

    def _throw(self, state: BodyState, sea, t, dt, steps):
        """Spray of splash.py while the bow goes down: at every step what the beams have thrown at this depth, less what is out already.
        Returns `steps` with the time each new puff has flown."""
        c, L, n = self.cfg, self.hull.length, self.num_boats
        R = quat_to_matrix(state.quat).transpose(-1, -2)                                # rows to the world, v @ R
        a, b = 0.1 * L, 0.08 * L
        feet = self._keel + torch.tensor([[0, 0, 0], [a, 0, 0], [-a, 0, 0], [0, b, 0], [0, -b, 0]], device=self.device, dtype=self.dtype)
        feet = feet.to(state.pos) @ R + state.pos[:, None]
        under = torch.cat([feet[..., :2], sea.height(feet[..., :2], t)[..., None]], -1)  # [N, 5, 3] on the water
        gap = (feet[:, 0, 2] - under[:, 0, 2]).to(self.dtype)
        rate, top = (self._gap - gap) / dt, math.sqrt(GRAVITY * L)
        slam = (self._gap > 0) & (gap <= 0) & (rate > SLAM_FROUDE * top)                # False for NaN: first step, after a reset
        part = (self._gap / (self._gap - gap)).clamp(0.0, 1.0)
        since = torch.where(slam, (1 - part) * dt, self._since + dt)
        since = torch.where((gap <= 0) & (rate > 0.15 * SLAM_FROUDE * top) & (since < 1.5), since, math.inf)
        self._given, self._flew = (torch.where(slam[:, None, None], 0.0, v) for v in (self._given, self._flew))
        self._torn = torch.where(slam[:, None], 2 * math.pi * self._rand((n, 6)), self._torn)
        lo, hi = c.plume or (0.0, 1.0)
        lie = lo + (hi - lo) * self._rand((n, 2, 2))
        if c.plume is None:                                                             # which part of the side's water lies aft of it: the large one ahead of the small one
            lie = lie * lie.new_tensor([1 - SMALL, SMALL]) + lie.new_tensor([SMALL, 0.0])
        self._plume = torch.where(slam[:, None, None], lie, self._plume)
        self.slam, self.slams = slam, self.slams + slam
        self.closing = torch.where(slam, rate, 0.0).clamp(max=top)
        self._hit = torch.where(slam, self.closing, self._hit)
        self.sides = self.closing[:, None].repeat(1, 2)
        self._gap, self._rate, self._since, self._last_dt = gap, rate, since, dt
        ids = (since < math.inf).nonzero()[:, 0]
        if len(ids) == 0:
            return steps

        # the boat against the plane of the water under its bow: x where it points, y to its left, z off the water
        q, R, m = under[ids], R[ids], len(ids)
        up = torch.linalg.cross(q[:, 1] - q[:, 2], q[:, 3] - q[:, 4])
        up = up / up.norm(dim=-1, keepdim=True)
        fore = R[:, 0] - (R[:, 0] * up).sum(-1, keepdim=True) * up
        fore = fore / fore.norm(dim=-1, keepdim=True)
        axes = torch.stack([fore, torch.linalg.cross(up, fore), up], 1).to(self.dtype)              # [M, 3, 3] rows to the world
        water = sea.velocity(under[:, :1], t)[ids, 0]
        keel = (state.lin_vel + torch.linalg.cross(state.ang_vel, feet[:, 0] - state.pos))[ids]
        move = ((keel - water).to(self.dtype)[:, None] @ axes.transpose(1, 2))[:, 0]
        nose, heel = (torch.rad2deg(torch.asin((R[:, k] * up).sum(-1).clamp(-1, 1))).to(self.dtype) for k in (0, 1))
        turn = (state.ang_vel[ids].to(self.dtype) * axes[:, 1]).sum(-1)
        deep = (-gap[ids]).clamp(0.02, 2 * self.hull.draft)
        fall = torch.maximum(-move[:, 2], 0.4 * self._hit[ids])
        jet = beams(self.shape, nose, heel, fall, move[:, 0], move[:, 1], deep, turn, self.hull.density)
        jet.water = jet.water * (deep > 0.012 * L)[:, None, None]                       # a mere touch throws nothing yet: its thin fast jets would fly alone
        new = (jet.water * self.draw["scale"][ids, None, None] - self._given[ids]).clamp_min(0.0)   # [M, S, 2]
        plunge = (deep / (DEEP * L)).clamp(1, 3)                                        # a bow that goes in deep throws more, and further
        most = c.most * L ** 3 * plunge ** c.plunge                                 # small slams throw twice what `scale` says, none more than this
        so_far = self._given[ids].sum((1, 2))
        self._given[ids] += new
        got = new.sum((1, 2))
        capped = most * torch.exp(-2 * so_far / most) * -torch.expm1(-2 * got / most) / got.clamp_min(1e-9)
        still = ((rate[ids] / self._hit[ids].clamp_min(1e-3) - 0.25) / 0.35).clamp(0, 1)          # what the bow pushes aside once it is slowed is no spray,
        flies = (capped * still)[:, None, None] * ((jet.vel.norm(dim=-1) - 1.0) / 1.5).clamp(0, 1)  # nor is slow water: it only swells up
        if self.foam is not None:
            self._whiten((under[ids, :1].to(self.dtype) + jet.pos.flatten(1, 2) @ axes)[..., :2], (new * (1 - flies).clamp_min(0.0)).flatten(1), ids)
        new = new * flies
        total = new.sum((1, 2))

        # the water of a side gathers into one plume or two, some way aft of the stem; the side that throws more takes a larger share still
        k, s = min(max(8, round(c.stream * dt)), c.puffs), new.shape[1]
        row, unit = torch.arange(m, device=self.device)[:, None], lambda *v: self._rand((m, k, *v))
        sides = new.sum(1)                                                                          # [M, 2] left, right
        lower = torch.exp(torch.stack([-heel, heel], 1).clamp(-30, 30) / (2 * c.lean))              # heel +: left side up; the lower one throws more
        sides = 0.5 * (sides + sides.sum(1, keepdim=True) / 2) * lower
        sides = sides * new.sum((1, 2))[:, None] / sides.sum(1, keepdim=True).clamp_min(1e-12)
        side = (((torch.arange(k, device=self.device) + unit()) / k) * sides.sum(1, keepdim=True) >= sides[:, :1]).long()
        side = torch.where(sides[:, 1:] > 0, side, 0)
        lobe = (unit() < SMALL).long()
        middle, wide = self._plume[ids] * L, c.gather * L                                           # [M, 2, 2] sides, plumes: m ahead of midship
        if c.plume is None:
            self._flew[ids] += new
            part = self._flew[ids].cumsum(1).transpose(1, 2).contiguous()                           # [M, 2, S] what flew in this slam so far, from the stern on
            part = part / part[..., -1:].clamp_min(1e-12)

            def lies(u):                                                                            # [M, 2, any] parts -> with so much of the water aft of it: m ahead of midship
                above = torch.searchsorted(part, u.clamp(1e-6, 1 - 1e-6).contiguous()).clamp(1, s - 1)
                low, high, x = part.gather(2, above - 1), part.gather(2, above), self.shape.x
                return x[above - 1] + ((u - low) / (high - low).clamp_min(1e-9)).clamp(0, 1) * (x[above] - x[above - 1])

            middle = lies(self._plume[ids])
        far = (self.shape.x[None, :, None, None] - middle[:, None]) / wide                          # [M, S, 2, 2]
        weigh = new[..., None] * (torch.exp(-far.square() / 2) + 1e-4)
        flip = self._side[[0, -1]][:, None, None] * torch.tensor([0.0, 1.0, 0.0], device=self.device) + torch.tensor([1.0, 0.0, 1.0], device=self.device)          # [2, 1, 3] left as right
        mean = (jet.vel[..., None, :] * flip * weigh[..., None]).sum((1, 2)) / weigh.sum((1, 2)).clamp_min(1e-12)[..., None]          # [M, 2, 3] all of a plume moves alike
        mean = mean * (2.0 * self._hit[ids, None, None] / mean.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(max=2.0)      # as fast from the first drop to the last
        mean = mean[:, None] * flip                                                                 # [M, 2, 2, 3]
        x = middle[row, side, lobe] + wide * unit().mul(2).sub(1) * (0.4 + 0.8 * unit())
        skirt = unit() < 0.25                                                                       # and some washes along the hull behind it, low
        aft = unit()
        aft = middle[row, side, lobe] - 0.3 * L * aft if c.plume else lies(aft[:, None].expand(-1, 2, -1)).gather(1, side[:, None])[:, 0]
        x = torch.where(skirt, aft, x)
        gx = (x - self.shape.x[0]) / (self.shape.x[-1] - self.shape.x[0]) * (s - 1)
        near = gx.floor().long().clamp(0, s - 2)
        w = (gx - near).clamp(0, 1)[..., None]
        pos = jet.pos[row, near, side] * (1 - w) + jet.pos[row, near + 1, side] * w
        # a round front: every puff a little off within a ball; and a tail that reaches back to the hull
        f, age = self._torn[ids], since[ids, None]
        ball = self._rand((m, k, 3), normal=True)
        ball = ball / ball.norm(dim=-1, keepdim=True).clamp_min(1e-6) * unit()[..., None] ** (1 / 3)
        weak = (sides / sides.amax(1, keepdim=True).clamp_min(1e-12)).clamp(0.05, 1) ** 0.25          # the weaker side throws less far
        ball[..., 1] = ball[..., 1].abs() * (1.0 - 2.0 * side)                                      # away from the hull
        vel = mean[row, side, lobe] * torch.where(skirt, 0.45, 1.0)[..., None] * weak[row, side][..., None]
        vel[..., 0] *= 0.3                                                                          # what goes ahead the boat would run into
        fast = vel.norm(dim=-1, keepdim=True)
        vel = vel * (1 - 0.8 * unit()[..., None] ** 1.5) + fast * self.draw["round"][ids, None, None] * ball
        wave = torch.sin(2 * math.pi * x / 0.23 + f[:, 1:2] - 11 * age + 5 * side) + torch.sin(2 * math.pi * x / 0.11 + f[:, 2:3] + 23 * age + 7 * side)
        share = (0.7 - 0.3 * torch.log(self._rand((m, k)).clamp_min(1e-6))) * torch.exp(0.2 * wave)
        mass = total[:, None] * share / share.sum(1, keepdim=True)
        fine = self._rand((m, k)) < 0.2
        fines = (mass * fine).sum(1, keepdim=True)
        d = {name: v[ids, None] for name, v in self.draw.items()}
        mist = torch.where(fines > 0, d["mist"], 0.0)
        mass = torch.where(fine, mass * mist * total[:, None] / fines.clamp_min(1e-12), mass * (1 - mist) * total[:, None] / (total[:, None] - fines).clamp_min(1e-12))
        drop = torch.where(fine, d["mist_drop"], d["fine"] * torch.exp(c.drop_spread * self._rand((m, k), normal=True))).clamp(*DROP_RANGE)

        flown = self._rand((m, k)) * since[ids, None].clamp(max=dt)                                 # [s] each left at its own moment
        origin = under[ids, 0].to(self.dtype)
        radius = c.bulk * L * d["neck"] * torch.exp(0.4 * self._rand((m, k), normal=True))
        pos = origin[:, None] + pos @ axes
        if c.solid:                                                                                 # it leaves outside the side
            q = ((pos.to(torch.float64) - self.boat[0][ids, None]) @ R.to(torch.float64).transpose(1, 2)).to(self.dtype) + self._com
            half, _ = outline(self.hull, q[..., 0], q[..., 2])
            way_out = 1.0 - 2.0 * side
            q[..., 1] = way_out * torch.maximum(way_out * q[..., 1], (half + radius.clamp(max=ROOM)).clamp_min(0.0) + 1e-3)
            pos = (self.boat[0][ids, None] + (q - self._com).to(torch.float64) @ R.to(torch.float64)).to(self.dtype)
        launch = pos
        pos = pos - keel.to(self.dtype)[:, None] * flown[..., None]
        vel = vel * d["reach"][..., None]
        vel = torch.cat([vel[..., :2], vel[..., 2:] * d["lift"][..., None]], -1) @ axes + water.to(self.dtype)[:, None]
        sheet = L * plunge[:, None] * d["before"] * (0.7 + 0.6 * unit()) / vel.norm(dim=-1).clamp_min(0.5)
        slot = torch.where(self.mass[ids] > 0, self.depth()[ids], -1.0).topk(k, largest=False).indices
        pushed = self.mass[ids].gather(1, slot).sum(-1, dtype=torch.float64)
        self.thinned[ids] += pushed
        self.crowded[ids] += pushed
        self.thrown[ids] += mass.sum(-1, dtype=torch.float64)
        row = ids[:, None]
        self._from[row, slot] = self._seen(launch, self.boat[0][ids], self.boat[1][ids])
        for name, v in (("pos", pos), ("vel", vel), ("radius", radius), ("mass", mass), ("drop", drop), ("age", torch.zeros_like(mass)), ("_sheet", sheet)):
            old = getattr(self, name).clone()
            old[row, slot] = v
            setattr(self, name, old)
        self.kind[row, slot] = torch.randint(0, KINDS, slot.shape, generator=self._gen, device=self.device)
        steps[row, slot] = flown
        return steps
