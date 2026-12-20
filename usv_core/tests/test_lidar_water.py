"""Returns off water (LidarCfg.water = "angle"): the default is untouched, level beams get nothing back, straight-down
beams do, foam helps, and a lost beam reads "nothing seen".

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_lidar_water.py -q
"""

import math

import pytest
import torch

from tests.test_lidar_2d import F64, objects, pose
from tests.test_waves import one_wave
from usv_core import FlatWater, LidarCfg, SeaCfg, SeaLidar, SineWaveField, circle
from usv_core import lidar_warp
from usv_core.lidar import MAX_REF_RANGE, NONE, OBJECT, WATER, water_return_chance

# Every 7th range of the scan in `rough_scan`, computed with the code as it was before LidarCfg.water existed (e265140).
BEFORE = [
    4.8979580604, 7.9276647930, 4.4030332848, 4.0313463409, 10.3191274015, 7.9254305666, 4.5864993641, 10.6733990077,
    22.3950560744, 6.8479672672, 7.0222730705, -1, 24.3470466073, 8.3803677429, -1, -1, 20.2751317629, 60.2805305926,
    -1, -1, -1, 7.1794947041, 7.2543043715, 5.6729648305, 7.6598421783, 11.8506684666, 7.9543409022, 6.2136379207,
    23.1357109826, 13.9497452268, 9.5039404912, 41.3810380229, -1, 16.0471798288, 13.6378240490, -1, -1,
    25.5656118514, -1, -1, -1, -1]


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def rough_scan(**kw):
    sea = SineWaveField(SeaCfg(hs=(1.0, 2.0)), num_envs=2, dtype=F64, seed=3)
    lid = SeaLidar(LidarCfg(channels=6, vertical_fov=(-20.0, 5.0), horizontal_res=15.0, mount=(0.0, 0.0, 2.0), **kw), dtype=F64)
    g = gen()
    scan = lid.scan(pose(n=2, yaw=0.4, roll=0.1), sea, 5.0, objects=objects([circle(8.0, 3.0, 1.0, top=3.0)], n=2), generator=g)
    return scan, g


def ring(down_deg, n=2000, height=2.0, foam=0.0, ripple=0.003, **kw):
    """Share of the beams that return, for n level boats on flat water with 36 beams each, aimed down_deg below level."""
    lid = SeaLidar(LidarCfg(channels=1, vertical_fov=(-down_deg, -down_deg), horizontal_res=10.0, mount=(0.0, 0.0, height),
                            water="angle", **kw), dtype=F64)
    scan = lid.scan(pose(n=n), FlatWater(n, dtype=F64), 0.0, generator=gen(), foam=foam, ripple=ripple)
    assert bool(torch.isfinite(scan.water).all())                          # every beam does meet the water
    return float((scan.source == WATER).double().mean())


def test_default_scan_is_the_old_one():
    scan, g = rough_scan()
    assert LidarCfg().water == "solid" and scan.water is None
    got = torch.nan_to_num(scan.ranges.flatten()[::7], posinf=-1.0)
    assert torch.allclose(got, torch.tensor(BEFORE, dtype=F64), rtol=0.0, atol=1e-9)
    assert torch.equal(g.get_state(), gen().get_state())                   # no random number drawn: old seeds still match


def test_unknown_setting_is_refused():
    with pytest.raises(ValueError):
        SeaLidar(LidarCfg(water="angel"))


def test_flat_water_returns_almost_nothing_to_a_boat_lidar():
    for cfg in (LidarCfg(water="angle"),                                                             # 16 rows, +-15 deg
                LidarCfg(channels=64, vertical_fov=(-22.5, 22.5), mount=(0.0, 0.0, 0.6), water="angle")):
        scan = SeaLidar(cfg, dtype=F64).scan(pose(n=4), FlatWater(4, dtype=F64), 0.0, generator=gen())
        met = torch.isfinite(scan.water)
        assert int(met.sum()) > 5000
        assert float((scan.source == WATER)[met].double().mean()) < 0.02


def test_straight_down_returns():
    assert ring(90.0, n=100) > 0.99
    assert ring(90.0, n=100, ripple=0.07) > 0.99


@pytest.mark.parametrize("ripple", [0.003, 0.03])
def test_share_grows_smoothly_with_a_steeper_angle(ripple):
    down = [45.0 + 0.5 * k for k in range(91)]
    share = [ring(a, n=200, ripple=ripple) for a in down]
    step = [b - a for a, b in zip(share, share[1:])]
    assert share[0] < 0.01 and share[-1] > 0.99
    assert min(step) > -0.03                                               # sampling noise only (7,200 beams a point)
    assert max(step) < 0.45                                                # no jump within half a degree


def test_foam_returns_more_than_clear_water():
    shares = [ring(5.0, foam=f) for f in (0.0, 0.1, 0.5, 1.0)]
    assert shares[0] == 0.0
    for got, foam in zip(shares[1:], (0.1, 0.5, 1.0)):
        assert abs(got - foam) < 0.02                                      # 23 m away: foam itself nearly always returns
    per_boat = torch.zeros(2000, dtype=F64)
    per_boat[:1000] = 1.0
    assert abs(ring(5.0, foam=per_boat) - 0.5) < 0.02


def test_foam_fades_with_range_as_the_datasheet_says():
    """A 10 % target facing the lidar: 90 % at ref_range, about 50 % at 1.2 x, nothing at 2 x."""
    from usv_core import lidar as module
    r = torch.tensor([90.0, 108.0, 180.0], dtype=F64) * math.sqrt(module.FOAM_REFLECTANCE / 0.10)
    p = water_return_chance(torch.ones(3, dtype=F64), r, 1.0, 0.003, 90.0)
    assert abs(float(p[0]) - 0.9) < 1e-9 and 0.45 < float(p[1]) < 0.56 and float(p[2]) < 1e-6


def test_a_lost_beam_sees_nothing_and_hides_what_is_behind_the_wave():
    solid, _ = rough_scan()
    angle, _ = rough_scan(water="angle")
    lost = (solid.source == WATER) & (angle.source == NONE)
    assert int(lost.sum()) > 50
    assert bool(torch.isinf(angle.ranges[lost]).all()) and bool(torch.isinf(angle.hits[lost]).all())
    assert torch.equal(angle.ranges[~lost], solid.ranges[~lost]) and torch.equal(angle.source[~lost], solid.source[~lost])
    assert int((angle.source == OBJECT).sum()) == int((solid.source == OBJECT).sum()) > 0
    assert torch.equal(angle.water, torch.where(solid.source == WATER, solid.ranges, math.inf))   # the truth is kept


def test_a_lidar_under_the_water_still_reads_zero():
    lid = SeaLidar(LidarCfg(water="angle", mount=(0.0, 0.0, -1.0)), dtype=F64)
    scan = lid.scan(pose(), FlatWater(1, dtype=F64), 0.0)
    assert bool((scan.ranges == 0.0).all()) and bool((scan.source == WATER).all())


def shares(foam=0.0, ripple=0.003, dtype=torch.float32, n=40, **kw):
    """(share of beams 5-20 deg below level, share of beams straight down) that return from flat water 1.4 m below."""
    out = []
    for rows in ((-20.0, -5.0), (-90.0, -90.0)):
        lid = SeaLidar(LidarCfg(channels=10, vertical_fov=rows, horizontal_res=10.0, mount=(0.0, 0.0, 1.4), water="angle", **kw),
                       dtype=dtype)
        s = pose(n=n)
        s = type(s)(*(getattr(s, f).to(dtype) for f in ("pos", "quat", "lin_vel", "ang_vel")))
        scan = lid.scan(s, FlatWater(n, dtype=dtype), 0.0, generator=gen(), foam=foam, ripple=ripple)
        assert bool(torch.isfinite(scan.water).all()) and not bool(torch.isnan(scan.ranges).any())
        assert torch.equal(torch.isfinite(scan.ranges), scan.source == WATER) and float(scan.ranges.min()) > 0.0
        out.append(float((scan.source == WATER).double().mean()))
    return out


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("ripple", [0, 0.0, 1e-45, 1e-30, 1e-6, 0.3])
def test_no_ripple_setting_turns_water_solid(ripple, dtype):
    """From a mirror to the roughest sea: shallow beams get nothing, straight down still returns; a number or one per boat."""
    for value in (ripple, torch.full((40,), float(ripple), dtype=dtype)):
        shallow, down = shares(ripple=value, dtype=dtype)
        assert shallow == 0.0 and down > 0.99
        half = shares(ripple=value, dtype=dtype, foam=0.5)
        assert abs(half[0] - 0.5) < 0.02 and half[1] > 0.99                # foam still counts


def test_settings_that_make_no_sense_are_refused():
    for bad in ({"ripple": -0.01}, {"ripple": 0.31}, {"ripple": 10.0}, {"ripple": math.nan}, {"ripple": math.inf},
                {"foam": -0.1}, {"foam": 1.1}, {"foam": math.nan}):
        with pytest.raises(ValueError, match="must be within"):
            shares(**bad)
    for bad in (0.0, -90.0, 1001.0, 1e20, math.inf, math.nan):
        with pytest.raises(ValueError, match="ref_range"):
            SeaLidar(LidarCfg(water="angle", ref_range=bad))


def test_one_bad_value_per_boat_never_makes_water_solid():
    """Tensors are clamped, not checked: out of range reads as the nearest allowed value, not-a-number as no return."""
    each = lambda v: torch.full((40,), v)
    assert shares(ripple=each(-1.0)) == [0.0, 1.0]
    assert shares(ripple=each(50.0))[0] == 0.0 and shares(ripple=each(math.nan))[0] == 0.0
    assert shares(foam=each(-3.0))[0] == 0.0 and shares(foam=each(math.nan))[0] == 0.0


def test_foam_0_and_1_and_extreme_lidars():
    assert shares(foam=0.0) == [0.0, 1.0] and shares(foam=0)[0] == 0.0
    assert shares(foam=1.0)[0] > 0.99 and shares(foam=torch.ones(40))[0] > 0.99
    assert shares(ref_range=1e-3, foam=1.0) == [0.0, 0.0]                  # too weak to see even foam at 1.4 m
    for ripple in (0.0, 0.003, 0.07, 0.3):                                 # the strongest lidar allowed, calm to roughest
        for dtype in (torch.float32, F64):
            assert shares(ref_range=MAX_REF_RANGE, ripple=ripple, dtype=dtype)[0] == 0.0


def test_the_slope_of_the_wave_counts():
    """A beam 60 deg below level gets nothing from flat water, but returns from a 30 deg wave face turned towards it."""
    a, period = 1.0, 2.0
    k = (2 * math.pi / period) ** 2 / 9.81
    sea = one_wave(a=a * math.tan(math.radians(30)) / k, period=period, phase=math.pi)     # slope -tan(30 deg) at x = 0
    h = 2.0
    lid = SeaLidar(LidarCfg(channels=1, vertical_fov=(-60.0, -60.0), horizontal_res=360.0, mount=(0.0, 0.0, 0.0), water="angle"),
                   dtype=F64)
    for sea, x, want in ((sea, -h / math.tan(math.radians(60)), False), (sea, h / math.tan(math.radians(60)), True),
                         (FlatWater(1, dtype=F64), 0.0, False)):
        s = pose(yaw=math.pi if x > 0 else 0.0)                            # aim back at x = 0 from either side
        s.pos[0, 0], s.pos[0, 2] = x, h
        scan = lid.scan(s, sea, 0.0, generator=gen())
        assert math.isfinite(float(scan.water[0, 0])) and (int(scan.source[0, 0]) == WATER) is want


@pytest.mark.skipif(not lidar_warp.available("cuda" if torch.cuda.is_available() else "cpu"), reason="needs Warp and an NVIDIA GPU")
def test_torch_and_warp_lose_the_same_beams():
    n = 256
    for sea in (SineWaveField(SeaCfg(hs=(1.0, 3.0)), num_envs=n, device="cuda", seed=1), FlatWater(n, device="cuda")):
        s = pose(n=n, roll=0.1)
        s = type(s)(*(getattr(s, f).to("cuda", torch.float32) for f in ("pos", "quat", "lin_vel", "ang_vel")))
        out = [SeaLidar(LidarCfg(water="angle", backend=b, vertical_fov=(-90.0, 5.0), mount=(0.0, 0.0, 3.0)), device="cuda").scan(
            s, sea, 4.0, generator=torch.Generator("cuda").manual_seed(0), foam=0.1) for b in ("torch", "warp")]
        assert float((out[0].source != out[1].source).float().mean()) < 1e-3
        assert 0.0 < float((out[1].source == WATER).float().mean()) < 1.0
