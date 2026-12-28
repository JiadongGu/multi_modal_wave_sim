"""The splash of a bow that hits the water: from the hull's shape, its attitude and its speeds to beams of spray. Plain torch, one call for all boats.

    shape = Shape.wigley(length, beam, draft, freeboard)         # or Shape.v_bottom(...), or your own table of half breadths
    b = beams(shape, nose, heel, fall, ahead, left, depth, turn) # all [N]; see beams()
    b.pos, b.vel [N, S, 2, 3], b.water, b.spread_speed, b.spread_angle, b.known [N, S, 2]

One beam per place along the hull (S) and side (left, right). How it is made:
 1. A formula. At each place the hull's side is a flat face coming down on still water; across its water line the flow is that of a wedge, whose jet runs along the face as seen from the hull (exact flows of Semenov & Wu and Iafrati, table
    JET, WATER). To that the hull's own motion is added: so the spray of a narrowing bow that moves ahead is thrown forward and out.
 2. A few corrections, fitted to 16 particle splashes in 3D and chosen by leaving out one splash at a time (FIT). Outside what those splashes covered they fade out: `known` is False there, and further out only the capped formula speaks.
 3. A bow that goes in deeper than its slanting sides (UPRIGHT): the corrections fade out too, and what the fall alone throws stops growing, as in two splashes of a Wigley bow run on to twice its draft. What the hull's way ahead throws goes on.
 4. Dry: a side that is pulled away from the water, a place that does not come down, a place above water.
All of it changes evenly with attitude, depth and speeds: no switches. Nothing is ever over the most the splashes showed (MOST). Still water, no gravity while the spray leaves, no wind: flight is not done here."""
import math
from dataclasses import dataclass
from functools import lru_cache, reduce

import torch

RAD = math.pi / 180
# side angle to the water [deg]; speed of the jet's tip along the side, over the falling speed; jet water of one side over depth^2. 0, 75 and 90: between the exact ones
JET = ((0.0, 20.0, 30.0, 45.0, 60.0, 65.0, 70.0, 75.0, 80.0, 84.0, 86.0), (3.185, 3.185, 3.268, 3.553, 4.167, 4.690, 5.411, 6.531, 8.507, 12.37, 17.16))     # times tan(angle): nearly even below 60; above, the speed itself falls evenly to 1 at 90
RISE = ((0.0, 20.0, 30.0, 45.0, 60.0, 75.0, 90.0), (0.571, 0.554, 0.523, 0.454, 0.328, 0.17, 0.10))                    # how high over still water the jet leaves, in depths
WATER = ((0.0, 20.0, 30.0, 45.0, 60.0, 75.0, 90.0), (0.196, 0.140, 0.1085, 0.0780, 0.0510, 0.024, 0.0))
LEAST = 0.02                                                                    # less water than this, over (depth x falling speed), is hardly any: it fades in from half of it to one and a half
FADE = 0.6                                                                      # how far past the range of the lessons a correction lasts, in widths of that range
UPRIGHT = 0.70, 0.95                                                            # breadth at half the depth over that at the water line, both sides together (a V 0.5, upright sides 1): how deep the bow is past its slanting sides, from 0 to 1
DYING, PUSH = 0.2, 0.1                                                          # there: less from the fall, a little more from the push
LEVEL = 0.2                                                                     # sine of the side angle at the keel under which its slide counts no further: at a flat bottom it would jump from in to out
FIT = {"alone": {"speed": 0.0378, "water": -0.294, "across": 3.5126, "along": 1.7682}, "speed": {"one": -0.0278, "above": -0.4571, "lgrown": -0.4335, "g2": -0.0777, "g": 0.2024}, "water": {"one": 0.29, "g*p": -0.6919, "lt": 0.5983, "stern": -1.0345, "nose": 0.4586, "other": 0.1597}, "across": {"one": -2.0504, "above": 16.8086, "ahead": 6.5415, "lgrown": -1.4296, "g2": 2.4771}, "along": {"one": -4.3783, "lt*p": 6.9894, "ahead": 9.6834, "above": 11.5745, "rise": 5.1273}, "range": {"above": [-0.1211, 1.3323], "ahead": [-0.0959, 1.0549], "g": [-1.6542, 2.3648], "g*p": [-0.6987, 2.0565], "g2": [-0.412, 4.5324], "lgrown": [-1.725, 0.1568], "lt": [-1.6445, 2.1697], "lt*p": [-1.2012, 1.8672], "nose": [-1.4428, 0.4144], "other": [-1.9754, 3.0817], "rise": [-0.6277, 1.5094], "stern": [-0.0958, 1.0542]}, "most": {"speed": 7.5222, "water": 0.7355}, "spread": {"speed": 0.0419, "angle": 4.0235, "tip": 1.114}}      # fitted once, outside this repo


@lru_cache(None)
def _on(values, dtype, device):
    return torch.tensor(values, dtype=dtype, device=device)


def table(x, xs, ys):
    xs, ys = _on(xs, x.dtype, x.device), _on(ys, x.dtype, x.device)
    i = torch.searchsorted(xs, x.contiguous()).clamp(1, len(xs) - 1)
    s = ((x - xs[i - 1]) / (xs[i] - xs[i - 1])).clamp(0, 1)
    return ys[i - 1] + s * (ys[i] - ys[i - 1])


def squash(x):
    return x / (1 + x.abs())


def formula(angle, yaw, mean, other, own, ahead, toward, deep):
    """angle: of the side at still water, across the track [deg]; yaw: how the water line turns in toward the stem [rad]; mean, other: side angle from the keel to the water line, this side and the other [deg]; speeds over the bow's falling speed.
    deep: 0 where the side still slants, 1 far past that. -> velocity forward, outward, up; water leaving per length and time over (depth x falling speed)."""
    t = torch.tan(angle.clamp(8, 86) * RAD) / torch.cos(yaw)
    face = torch.atan(t).clamp(8 * RAD, 86 * RAD)
    push = ahead * torch.sin(yaw) + toward * torch.cos(yaw)                     # of the hull toward the water, square to the water line
    t = torch.tan(face)
    felt = push * t / torch.sqrt(1 + (t / 2.5) ** 2)                            # what the push adds to the fall: x tan(angle) for a slanting side, no more than 2.5 x for one that stands upright
    s = table(face / RAD, *JET) / t * (own + 0.2 * felt).clamp_min(0)
    out = s * torch.cos(face) + push
    v = torch.stack([out * torch.sin(yaw), out * torch.cos(yaw), s * torch.sin(face) - own], -1)
    both = (0.5 * (mean + other) + 0.2 * (mean - other)).clamp(5, 89)           # the water of one side depends on both (exact flows of rolled wedges)
    q = 2 * table(both, *WATER) * (own * (1 - DYING * deep) + (0.5 + PUSH * deep) * felt).clamp_min(0) ** 2 / own.clamp_min(0.05)
    return v, q, t, push


def gate(grown, pulled):
    """1 where spray leaves at full strength, down to 0 where the splashes stayed dry: a place that has come down by less than a fifth of its depth since the slam began, and a side that the hull slides or rolls away from
    (its angle + atan(slide / fall): thinner from 50 deg on, none from 64: every dry place of the taught splashes on such a side lies over 60)."""
    return ((grown - 0.19) / 0.06).clamp(0, 1) * ((64.0 - pulled) / 14.0).clamp(0, 1)


def signs(above, mean, other, wide, own, ahead, t, push, to_stern, nose, grown, rises):
    """What the corrections depend on, by name."""
    p = squash(push * t / own.clamp_min(0.05))
    g = torch.log(t)
    lt = torch.log(torch.tan(mean.clamp(10, 85) * RAD))
    return {"one": torch.ones_like(g), "g": g, "g2": g**2, "lgrown": torch.log(grown.clamp(0.05, 1)), "rise": torch.atan(rises), "p": p, "above": (above - torch.atan(t) / RAD) / 45, "lt": lt, "g*p": g * p, "lt*p": lt * p, "stern": torch.exp(-to_stern / 3), "nose": nose / 20, "other": torch.log(torch.tan(other.clamp(8, 86) * RAD)),
            "fall": torch.log(own.clamp_min(0.05)), "wide": torch.log(wide.clamp(0.05, 20)), "ahead": squash(ahead / own.clamp_min(0.05))}


def corrected(v, q, f, fit, deep):
    """Speed, water and the two directions moved by what the splashes taught. Past the range of a sign, and where the bow is deep, a correction fades into the plain one (FIT alone). known: none of the four has begun to."""
    inside, held = {}, {"one": f["one"]}
    for k, (lo, hi) in fit["range"].items():
        held[k] = f[k].clamp(lo, hi)
        inside[k] = (1 - (f[k] - held[k]).abs() / (FADE * (hi - lo))).clamp_min(0)
    names = ("speed", "water", "across", "along")
    c = {n: sum(w * held[k] for k, w in fit[n].items()) for n in names}
    ok = {n: reduce(torch.mul, [inside[k] for k in fit[n] if k in inside]) for n in names}
    known = (reduce(torch.mul, ok.values()) == 1) & (deep == 0)
    lim = {"speed": 1.0, "water": 1.5, "across": 30.0, "along": 30.0}
    for n in c:
        c[n] = fit["alone"][n] + ok[n] * (1 - deep) * (c[n].clamp(-lim[n], lim[n]) - fit["alone"][n])
    s = v.norm(dim=-1).clamp_min(1e-6)
    across, along = torch.atan2(v[..., 2], v[..., 1]) + c["across"] * RAD, torch.asin((v[..., 0] / s).clamp(-1, 1)) + c["along"] * RAD
    s = (s * torch.exp(c["speed"])).clamp(max=fit["most"]["speed"])
    v = s[..., None] * torch.stack([torch.sin(along), torch.cos(along) * torch.cos(across), torch.cos(along) * torch.sin(across)], -1)
    q = (q * torch.exp(c["water"])).clamp(max=fit["most"]["water"])
    return v, q * (q / LEAST - 0.5).clamp(0, 1), known


@dataclass
class Shape:
    """A hull as sections: x [S] stations [m], stern to stem; keel [S] height of the keel there; up [M] heights over the keel; half [S, M] half breadths at them. ref: the station (index) whose falling speed and depth are given."""
    x: torch.Tensor
    keel: torch.Tensor
    up: torch.Tensor
    half: torch.Tensor
    ref: int

    def to(self, device=None, dtype=None):
        return Shape(*(getattr(self, k).to(device=device, dtype=dtype) for k in ("x", "keel", "up", "half")), self.ref)

    @staticmethod
    def wigley(length, beam, draft, freeboard, stations=15, heights=14, at=0.4):
        x = torch.linspace(-0.45, 0.48, stations) * length
        up = (draft + freeboard) * torch.linspace(0, 1, heights) ** 1.5
        b = beam / 2 * (1 - (2 * x / length) ** 2)
        return Shape(x, torch.full_like(x, -draft), up, b[:, None] * (1 - ((draft - up).clamp_min(0) / draft) ** 2), int((x - at * length).abs().argmin()))

    @staticmethod
    def of(hull, stations=15, heights=14, at=0.4):
        """From a usv_core HullCfg: "wigley", or "planing" (V bottom, vertical sides, round bow)."""
        if hull.shape == "wigley":
            return Shape.wigley(hull.length, hull.beam, hull.draft, hull.freeboard, stations, heights, at)
        x = torch.linspace(-0.48, 0.48, stations) * hull.length
        rise = torch.stack([torch.as_tensor(float(hull.keel_rise(float(v)))) for v in x])
        side = torch.stack([torch.as_tensor(float(hull.chine(float(v))) / 2) for v in x])
        up = (hull.draft + hull.freeboard) * torch.linspace(0, 1, heights) ** 1.5
        return Shape(x, rise - hull.draft, up, torch.minimum(up / math.tan(hull.deadrise * RAD), side[:, None]), int((x - at * hull.length).abs().argmin()))

    @staticmethod
    def bow(bottom, half, stem, length, size=1.0, stations=24, heights=20):
        """The bows of the lessons: V bottom, two flat bow sides, straight stem; the forefoot is the reference. length: of the keel; size: metres of one depth."""
        a, g, e = (math.tan(v * RAD) for v in (bottom, stem, half))
        n = max(4, round(stations * length / (length + 1.5 / g)))
        x = torch.cat([torch.linspace(-length * (1 - 0.5 / n), 0, n), torch.linspace(0, 1.5 / g, stations - n + 2)[1:-1]])
        up = 3 * torch.linspace(0, 1, heights) ** 1.5
        keel = (g * x).clamp_min(0)
        z = keel[:, None] + up
        return Shape(size * x, size * keel, size * up, size * torch.minimum(z / a, (z - g * x[:, None]) * e / g), n - 1)


@dataclass
class Beams:
    """[N, S, 2]: boats, places along the hull (stern to stem), sides (left, right). Frame: x the way the boat points, y to its left, z up, level with the water; origin on still water over the keel at the reference station."""
    pos: torch.Tensor                                                           # [m] where the spray leaves at the deepest moment: on the hull's side, somewhat over still water
    vel: torch.Tensor                                                           # [m/s] over the still water
    water: torch.Tensor                                                         # [kg]; 0: this place throws none
    lasts: torch.Tensor                                                         # [s] how long the place throws, up to the deepest moment; the water grows evenly with that time squared
    spread_speed: float                                                         # standard deviation over the mean speed
    spread_angle: float                                                         # [deg]
    known: torch.Tensor                                                         # False: outside the lessons, formula only


def beams(shape, nose, heel, fall, ahead, left, depth, turn=None, density=1025.0, fit=None):
    """All [N], against the water: nose [deg] of the keel over the water when the bow is deepest (bow up +), heel [deg] (left side up +), fall, ahead, left [m/s] of the keel at the reference station, depth [m] it reaches, turn [rad/s] (bow down +).
    One slam: from the touch to that depth, at steady speeds."""
    fit = fit or FIT
    turn = torch.zeros_like(fall) if turn is None else turn
    fall = fall.clamp_min(1e-3)
    cq, sq, cr, sr = (f(v * RAD) for v in (nose, heel) for f in (torch.cos, torch.sin))
    side = _on((1.0, -1.0), fall.dtype, fall.device)
    X = shape.x - shape.x[shape.ref]
    Z = shape.keel[:, None] + shape.up - shape.keel[shape.ref]
    y = side[:, None, None] * shape.half                                        # [2, S, M]
    X, Z = X[None, :, None].expand_as(y), Z.expand_as(y)
    b = lambda v: v[:, None, None, None]
    yr, zr = b(cr) * y - b(sr) * Z, b(sr) * y + b(cr) * Z                       # rolled, then nosed up
    P = torch.stack([b(cq) * X - b(sq) * zr, yr, b(sq) * X + b(cq) * zr], -1)   # [N, 2, S, M, 3]
    P = torch.cat([P[..., :2], P[..., 2:] - b(depth)[..., None]], -1)
    K = P[:, :, :, 0]                                                           # the keel
    h = -K[..., 2]
    along = torch.cat([P[:, :, 1:2] - P[:, :, :1], P[:, :, 2:] - P[:, :, :-2], P[:, :, -1:] - P[:, :, -2:-1]], 2)
    climb = (P[:, :, :, 1:] - P[:, :, :, :-1]) / (shape.up[1:] - shape.up[:-1])[:, None]

    def at(level, z=P[..., 2], normal=True):
        """Where the side passes this height, and its normal there: forward, out, up. z: the height of its points, else over still water."""
        m = (z < level[..., None]).sum(-1).clamp(1, P.shape[3] - 1)[..., None, None]
        pick = lambda q, k: q.gather(3, k.expand(*k.shape[:4], 3))[:, :, :, 0]
        p0, p1 = pick(P, m - 1), pick(P, m)
        z0, z1 = (z.gather(3, k[..., 0])[..., 0] for k in (m - 1, m))
        s = ((level - z0) / (z1 - z0).clamp_min(1e-6)).clamp(0, 1)[..., None]
        if not normal:
            return p0 + s * (p1 - p0), None
        beside = (m - 1 + torch.where(s[..., None] < 0.5, -1, 1)).clamp(0, P.shape[3] - 2)          # the angle goes evenly from the middle of one piece of the side to the next: no jump where the water passes a row
        up = pick(climb, m - 1) * (1 - (s - 0.5).abs()) + pick(climb, beside) * (s - 0.5).abs()
        n = torch.linalg.cross(up, pick(along, m - 1) * (1 - s) + pick(along, m) * s)
        n = torch.stack([n[..., 0] * side[:, None], n[..., 1], n[..., 2] * side[:, None]], -1)      # out of the hull; out < 0: rolled past flat
        return p0 + s * (p1 - p0), n / n.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    raw, least = h, 1e-4 * (shape.x[-1] - shape.x[0])
    wet = h > least
    h = torch.maximum(h, least)
    line, n = at(torch.zeros_like(h))
    _, high = at(0.25 * h)
    _, low = at(0.05 * h, shape.up.expand(P.shape[:-1]))                          # over the keel along the side, not over the water: of a rolled hull the side may dip under the keel
    ang = lambda v: torch.atan2(torch.ones_like(v), v.clamp_min(1e-3)) / RAD
    slope, yaw = torch.atan2(n[..., 1], -n[..., 2]) / RAD, torch.atan2(n[..., 0], n[..., 1])
    above = torch.atan2(torch.hypot(high[..., 0], high[..., 1]), -high[..., 2]) / RAD
    middle, _ = at(-0.5 * h, normal=False)
    across = lambda p: (side[:, None] * (p[..., 1] - K[..., 1])).clamp_min(0).sum(1, keepdim=True)                # both sides together, so that a lean changes little
    deep = ((across(middle) / across(line).clamp_min(1e-6) - UPRIGHT[0]) / (UPRIGHT[1] - UPRIGHT[0])).clamp(0, 1).expand_as(h)
    wide = (line[..., 1] - K[..., 1]).abs() / h
    c = lambda v: v[:, None, None]
    own = 1 + c(turn / fall) * K[..., 0]                                        # speeds over the falling speed
    go, toward = (c(ahead / fall)).expand_as(own), c(left / fall) * side[:, None]
    toward = toward.expand_as(own)
    keel = torch.atan2(low[..., 1], -low[..., 2])                               # a side that is pulled away
    closes = (low[..., 0] * go + low[..., 1] * toward - low[..., 2] * own) / torch.hypot(low[..., 1], low[..., 2]).clamp_min(1e-6)
    pulled = (keel + torch.atan2((own * torch.cos(keel) - closes) / torch.sin(keel).clamp_min(LEVEL), own)) / RAD
    x = K[..., 0]
    stem = (torch.where(wet, x, torch.full_like(x, -1e9)).amax(-1, keepdim=True) - x) / h
    dry = (raw[..., :-1] / (raw[..., :-1] - raw[..., 1:]).clamp(max=-1e-9)).clamp(0, 1)         # of the piece behind a place: the part still dry, so that the wet end does not go from place to place
    end = torch.cat([x[..., :1], x[..., :-1] + dry * (x[..., 1:] - x[..., :-1])], -1)
    stern = (x - torch.where(wet, end, torch.full_like(x, 1e9)).amin(-1, keepdim=True)) / h
    grown = (own * c(depth) / h).clamp(0, 1)

    mean, other = ang(wide), ang(wide.flip(1))
    v, q, t, push = formula(slope, yaw, mean, other, own, go, toward, deep)
    q = q * gate(grown, pulled)
    v, q, known = corrected(v, q, signs(above, mean, other, wide, own, go, t, push, stern, c(nose), grown, along[:, :, :, 0, 2] / along[:, :, :, 0, 0]), fit, deep)
    known = known & (mean >= 14.5) & (other >= 11)                              # flatter than any side the splashes had: flat sides, the light planing boat
    q = torch.where(wet & (own > 0.05) & (stem >= 0), q, torch.zeros_like(q))
    # where the keel rises to a stem, a place threw more while it was shallow than its last moment tells: twice as much, the middle of the 16 taught splashes (1.2 to 4)
    rises = (torch.gradient(shape.keel)[0] / torch.gradient(shape.x)[0] / 0.3).clamp(0, 1)
    q = (q * (1 + rises[:, None].expand_as(q[0].T).T)).clamp(max=fit["most"]["water"])
    dx = torch.gradient(shape.x)[0]
    water = density * q * h**2 * (1 - (1 - grown) ** 2) / (2 * own.clamp_min(0.05)) * dx      # leaving at q x depth x falling speed while the place goes down
    vel = v * c(fall)[..., None]
    vel = torch.stack([vel[..., 0], vel[..., 1] * side[:, None], vel[..., 2]], -1)
    f = lambda a: a.transpose(1, 2)
    leave, _ = at(0.5 * (table(mean.contiguous(), *RISE) + table(other.contiguous(), *RISE)) * h, normal=False)
    return Beams(f(leave), f(torch.where((water > 0)[..., None], vel, torch.zeros_like(vel))), f(water), f(grown * h / own.clamp_min(0.05) / c(fall)), fit["spread"]["speed"], fit["spread"]["angle"], f(known))
