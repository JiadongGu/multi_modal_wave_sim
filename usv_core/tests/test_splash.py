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
