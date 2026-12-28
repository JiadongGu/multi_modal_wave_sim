"""The spray of a bow that hits the water (splash.py): what it promises for any attitude, also far outside what it was fitted on.

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_splash.py -q
"""

import pytest
import torch

from usv_core import HullCfg, splash

F64 = torch.float64
SHAPES = {"workboat": splash.Shape.wigley(6.1, 2.72, 0.6, 0.4), "V 18": splash.Shape.bow(18, 35, 45, 5, 0.6), "V 12": splash.Shape.bow(12, 35, 45, 9, 0.4),
          "raised bow": splash.Shape.of(HullCfg(com=(0.0, 0.0, -0.1), bow_freeboard=0.97)), "planing": splash.Shape.of(HullCfg(shape="planing", draft=0.45, freeboard=0.65, deadrise=18.0))}


def at(**kw):
    return {k: torch.tensor([float(kw.get(k, d))], dtype=F64) for k, d in dict(nose=0, heel=0, fall=2, ahead=0, left=0, depth=0.5, turn=0).items()}


@pytest.mark.parametrize("name", SHAPES)
def test_promises_in_any_attitude(name):
    shape, n, g = SHAPES[name].to(dtype=F64), 2048, torch.Generator().manual_seed(0)
    u = lambda a, b: a + (b - a) * torch.rand(n, generator=g, dtype=F64)
    k = dict(nose=u(-25, 15), heel=u(-40, 40), fall=u(0.3, 7), ahead=u(-2, 15), left=u(-4, 4), depth=u(0.01, 1.2), turn=u(-0.5, 3))
    b = splash.beams(shape, **k)
    speed, wet = b.vel.norm(dim=-1), b.water > 0
    assert all(bool(torch.isfinite(v).all()) for v in (b.pos, b.vel, b.water, b.lasts)) and bool((b.water >= 0).all())
    assert bool((speed <= splash.FIT["most"]["speed"] * k["fall"][:, None, None] * 1.0001).all()) and bool((speed[~wet] == 0).all())
    m = splash.beams(shape, **k | {"heel": -k["heel"], "left": -k["left"]})                    # seen in a mirror
    assert float((m.water.flip(2) - b.water).abs().max()) < 1e-6 * float(b.water.max())
    assert float((m.vel.flip(2) * torch.tensor([1, -1, 1.0]) - b.vel).abs().max()) < 1e-6
    big = splash.Shape(2 * shape.x, 2 * shape.keel, 2 * shape.up, 2 * shape.half, shape.ref)   # twice the size: eight times the water, as fast
    two = splash.beams(big, **k | {"depth": 2 * k["depth"], "turn": k["turn"] / 2})
    assert float((two.water - 8 * b.water).abs().max()) < 1e-6 * float(two.water.max()) and float((two.vel - b.vel).abs().max()) < 1e-6


@pytest.mark.parametrize("name", SHAPES)
def test_what_is_wet_and_what_stays_dry(name):
    shape = SHAPES[name].to(dtype=F64)
    up = splash.beams(shape, **at())
    assert float(up.water.sum()) > 0 and bool((up.vel[..., 1] * torch.tensor([1.0, -1.0]) >= 0).all())
    if name != "planing":                                                                     # its flat bottom is formula only
        away = splash.beams(shape, **at(fall=1, left=6))
        assert float(away.water[..., 1].sum()) == 0 < float(away.water[..., 0].sum())         # the side the hull slides away from
    assert float(splash.beams(shape, **at(depth=-0.5)).water.sum()) == 0                      # not down to the water


def test_more_depth_more_water_and_more_speed_faster_spray():
    shape = SHAPES["workboat"].to(dtype=F64)
    water = [float(splash.beams(shape, **at(depth=d)).water.sum()) for d in (0.2, 0.4, 0.6)]
    assert water[0] < 0.5 * water[1] and water[1] < 0.7 * water[2]
    slow, fast = (splash.beams(shape, **at(fall=v)) for v in (1, 3))
    assert float(fast.vel.norm(dim=-1).max()) == pytest.approx(3 * float(slow.vel.norm(dim=-1).max()), rel=1e-6)


def hits(n, seed=0):
    """What a 6 m Wigley boat met in wind seas, 5 to 95 % of its slams, and further down."""
    g = torch.Generator().manual_seed(seed)
    u = lambda a, b: a + (b - a) * torch.rand(n, generator=g, dtype=F64)
    fall = u(0.8, 4)
    return dict(nose=u(-12, 8), heel=u(-26, 26), fall=fall, ahead=u(0, 7), left=u(-1.2, 1.2), depth=u(0.1, 1.2), turn=u(0, 0.8) * fall)


@pytest.mark.parametrize("name", SHAPES)
def test_no_switches(name):
    """A thousandth of a degree, of a centimetre or of a m/s changes next to nothing: neither the water of a side nor its momentum. (With switches single places went dry or doubled at once, up to a third of a side.)"""
    shape, k = SHAPES[name].to(dtype=F64), hits(3000)
    a = splash.beams(shape, **k)
    hit = a.water.sum((1, 2)).clamp_min(10.0)                                                 # under 10 kg is next to nothing
    way = lambda b: (b.water[..., None] * b.vel).sum(1)                                        # [N, 2, 3] momentum of each side
    size = way(a).norm(dim=-1).sum(1).clamp_min(30.0)
    for q, step in dict(heel=1e-3, nose=1e-3, depth=1e-5, fall=1e-4, ahead=1e-4, left=1e-4).items():
        b = splash.beams(shape, **k | {q: k[q] + step})
        assert float(((b.water - a.water).sum(1).abs().amax(1) / hit).max()) < 0.005, q
        assert float(((way(b) - way(a)).norm(dim=-1).amax(1) / size).max()) < 0.005, q


@pytest.mark.parametrize("ahead", [0.0, 3.5, 7.0])
def test_a_lean_and_a_deeper_hit_change_the_water_smoothly(ahead):
    """Bow falling 3 m/s, nose 5 deg down: at most a tenth of a side's water in 1 deg of heel, or in 2 cm of depth besides the growth with depth^2 that every wedge has. (Before: two thirds from 3 to 4 deg.)"""
    shape = SHAPES["workboat"].to(dtype=F64)
    side = lambda x, q: splash.beams(shape, **{n: torch.full_like(x, v) for n, v in dict(nose=-5, heel=0, fall=3, ahead=ahead, left=0, depth=0.9, turn=0.6).items()} | {q: x}).water.sum(1)
    heel, depth = torch.arange(0, 21, 1.0, dtype=F64), torch.arange(0.2, 1.21, 0.02, dtype=F64)
    w = side(heel, "heel")[:, 1]                                                               # the side that goes down
    assert float(((w[1:] - w[:-1]).abs() / torch.maximum(w[1:], w[:-1])).max()) < 0.1
    w = side(depth, "depth")[:, 0] / depth**2
    assert float(((w[1:] - w[:-1]).abs() / torch.maximum(w[1:], w[:-1])).max()) < 0.1


def test_deep_hits_against_two_particle_splashes():
    """The bow half of this boat falling 3 m/s and pitching from 4 deg up at 0.6 rad/s, run on to twice its draft. Water of both sides from 0.5 to 0.9 m deep and from 0.9 to 1.2 m: moving 3.5 m/s ahead 309 and 242 kg; not moving ahead it dies out, 122 and 30 kg."""
    shape = SHAPES["workboat"].to(dtype=F64)

    def new(ahead):                                                                            # as the spray cloud takes it: at every step what is new
        given, out = 0.0, []
        for d in torch.arange(0.05, 1.201, 0.05, dtype=F64).tolist():
            w = splash.beams(shape, **at(nose=4 - 0.2 * d * 180 / 3.14159, fall=3, ahead=ahead, depth=d, turn=0.6)).water
            out.append(float((w - given).clamp_min(0).sum()))
            given = torch.maximum(w, torch.as_tensor(given, dtype=F64))
        return sum(out[10:18]), sum(out[18:])
    one, two = new(3.5)
    assert 309 / 1.5 < one < 309 * 1.5 and 242 / 2 < two < 242 * 2
    one, two = new(0.0)
    assert one < 122 and two < 60
