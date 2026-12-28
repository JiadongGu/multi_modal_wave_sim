"""Wind, gusts, the sea they raise and the current (usv_core/weather.py), against formulas and against the seas without a scenario.

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_weather.py -q
"""

import math

import pytest
import torch

from .sim6dof import DT, EGO, Boats
from usv_core import BodyState, FlatWater, SeaCfg, SineWaveField
from usv_core.interference import SprayCfg, SprayCloud
from usv_core.scenario import parse
from usv_core.waves import DriftingSea
from usv_core.weather import GUSTS, Weather, Wind, fetch_sea, period_of, profile, wind_speed

D = torch.float64


def row(*v):
    return torch.tensor(v, dtype=D)


# ---- the law

def test_a_fetch_limited_sea_by_hand():
    hs, tp = fetch_sea(row(12.0), row(20_000.0))
    x = 9.81 * 20_000 / 144
    assert float(hs) == pytest.approx(1.6e-3 * math.sqrt(x) * 144 / 9.81) == pytest.approx(0.867, abs=1e-3)
    assert float(tp) == pytest.approx(12 * x**0.33 / (3.5 * 9.81)) == pytest.approx(3.78, abs=5e-3)


def test_the_law_backwards_gives_the_wind_again():
    wind, fetch = row(4.0, 8.0, 12.0, 20.0, 30.0), row(3e3, 5e3, 20e3, 50e3, 100e3)
    hs, tp = fetch_sea(wind, fetch)
    torch.testing.assert_close(wind_speed(hs, tp), wind)
    torch.testing.assert_close(period_of(hs, wind), tp)


def test_a_sea_stops_growing_at_the_full_grown_height():
    """Pierson and Moskowitz 1964: Hs = 0.21 U^2 / g with the wind at 19.5 m, about 0.22 with the wind at 10 m. The SPM 1984 has 0.243."""
    hs, tp = fetch_sea(row(8.0, 8.0), row(500e3, 5000e3))
    assert hs[0] == hs[1] and tp[0] == tp[1] and 0.21 < float(hs[0]) * 9.81 / 64 < 0.25


# ---- a scenario's sea is the sea it would be without one

def rows(sea):
    return [getattr(sea.waves, k) for k in sea.waves.__dataclass_fields__]


def test_without_wind_a_scenario_gives_the_same_sea_bit_for_bit():
    s = parse("sea: {swell: yes, height_m: 1.5, period_s: 8, from_deg: 30}\nrun: {seed: 5}")
    ours, plain = Weather(s, 6), SineWaveField(SeaCfg(hs=(1.5, 1.5), tp=(8.0, 8.0), heading=(math.radians(150),) * 2, spread_s=(20.0, 20.0)), 6, seed=5)
    assert ours.wind is None and all(torch.equal(a, b) for a, b in zip(rows(ours.sea), rows(plain)))
    ids = torch.tensor([1, 4])
    ours.resample(ids), plain.resample(ids)                                     # and at every new start
    assert all(torch.equal(a, b) for a, b in zip(rows(ours.sea), rows(plain)))
    assert isinstance(Weather(parse(""), 3).sea, FlatWater)


def test_the_wind_does_not_touch_the_random_numbers_of_the_sea():
    text = "sea: {swell: yes, height_m: 1.5, period_s: 8, from_deg: 30}"
    a, b = Weather(parse(text), 4), Weather(parse(text + "\nwind: {speed_ms: 9}"), 4)
    assert b.wind is not None and all(torch.equal(x, y) for x, y in zip(rows(a.sea), rows(b.sea)))


def test_each_world_gets_the_sea_of_its_own_wind():
    w = Weather(parse("wind: {speed_ms: [4, 14], from_deg: [-180, 180]}\nsea: {fetch_km: 20}"), 200, dtype=D)
    hs, tp = fetch_sea(w.wind.speed, torch.full((200,), 20_000.0, dtype=D))
    torch.testing.assert_close(w.sea.waves.hs, hs)
    torch.testing.assert_close(w.sea.waves.significant_height(), hs)
    torch.testing.assert_close(w.sea.waves.tp, tp)
    going = torch.stack([torch.cos(w.sea.waves.heading), torch.sin(w.sea.waves.heading)], -1)
    torch.testing.assert_close(going, w.wind.toward)
    before, ids = w.wind.speed.clone(), torch.tensor([3, 7])
    w.resample(ids)
    changed = (w.wind.speed != before).nonzero().flatten()
    assert changed.tolist() == [3, 7]


# ---- the wind

def test_where_it_comes_from():
    """0 ahead, 90 right, 180 behind, -90 left; boats start along +x with +y to their left."""
    for deg, toward in ((0, (-1, 0)), (90, (0, 1)), (180, (1, 0)), (-90, (0, -1))):
        w = Wind(parse(f"wind: {{speed_ms: 10, from_deg: {deg}, gust_share: 0}}"), dtype=D)
        torch.testing.assert_close(w.at(torch.tensor([[[3.0, 2.0, 10.0]]], dtype=D), 7.0)[0, 0], 10 * row(*toward, 0), atol=1e-12, rtol=0)


def test_it_slows_down_towards_the_water():
    w = Wind(parse("wind: {speed_ms: 10, gust_share: 0}"), dtype=D)
    z = row(0.01, 0.1, 0.535, 10.0)
    got = -w.at(torch.stack([z * 0, z * 0, z], -1)[None], 0.0)[0, :, 0]
    want = [10 * math.log(h / 2e-4) / math.log(10 / 2e-4) for h in (0.1, 0.1, 0.535, 10)]
    torch.testing.assert_close(got, row(*want))
    assert float(profile(row(0.535))) == pytest.approx(0.729, abs=1e-3)
    boat = w.at(torch.tensor([[[0.0, 0.0, 3.0]]], dtype=D), 0.0, height=0.535)
    torch.testing.assert_close(boat[0, 0, 0], -row(want[2])[0])                                     # height wins over the point's z


def test_gusts_have_the_asked_strength_and_no_mean():
    w = Wind(parse("wind: {speed_ms: 12, gust_share: 0.15}"), 400, dtype=D, seed=3)
    p = torch.zeros(400, 1, 3, dtype=D)
    p[..., 2] = 10.0
    v = torch.cat([w.at(p, float(t)) for t in torch.linspace(0, 3000, 400)], 1)                    # [world, time, 3]
    along = -v[..., 0]
    assert float(along.mean()) == pytest.approx(12.0, abs=0.05)
    assert float(along.std()) == pytest.approx(0.15 * 12, rel=0.02)
    assert float(v[..., 1].std()) == pytest.approx(0.75 * 0.15 * 12, rel=0.02) and v[..., 2].abs().max() == 0


def test_a_gust_travels_with_the_wind_from_bow_to_stern():
    w = Wind(parse("wind: {speed_ms: 12, from_deg: 0, gust_share: 0.2}"), 5, dtype=D)
    bow, stern = (torch.tensor([x, 0.0, 10.0], dtype=D).expand(5, 1, 3) for x in (3.0, -3.0))
    torch.testing.assert_close(w.at(bow, 40.0), w.at(stern, 40.0 + 6.0 / 12.0))                    # the same air, half a second later
    assert (w.at(bow, 40.0) - w.at(stern, 40.0)).abs().max() > 0.05
    assert w._k.norm(dim=-1).max() <= 2 * math.pi / 30 + 1e-9 and w._k.shape[1] == GUSTS


def test_same_seed_same_wind_also_after_hours():
    s = parse("wind: {speed_ms: [2, 14], gust_share: 0.2}\nrun: {seed: 9}")
    p = torch.rand(8, 3, 3) * 10
    assert torch.equal(Wind(s, 8).at(p, 12.0), Wind(s, 8).at(p, 12.0))
    assert not torch.equal(Wind(s, 8).at(p, 12.0), Wind(s, 8, seed=10).at(p, 12.0))
    single, double = Wind(s, 8), Wind(s, 8)
    double.speed, double.share, double.toward, double._k, double.dtype = (*(v.double() for v in (double.speed, double.share, double.toward, double._k)), D)
    double._prepare()
    torch.testing.assert_close(single.at(p, 2e5).double(), double.at(p.double(), 2e5), atol=1e-3, rtol=0)
    t = torch.arange(8.0)
    torch.testing.assert_close(single.at(p, t)[5], single.at(p, 5.0)[5])                           # a clock per world


# ---- the wind on the spray

def slam(wind, steps=40):
    """A cloud with some water in the air, blown about; the same numbers each time."""
    cloud = SprayCloud(EGO, 2, SprayCfg.light(), seed=4)
    g = torch.Generator().manual_seed(0)
    cloud.pos[:] = torch.rand(cloud.pos.shape, generator=g) * torch.tensor([6.0, 4.0, 2.0]) + torch.tensor([4.0, 2.0, 1.0])
    cloud.radius[:], cloud.mass[:], cloud.drop[:] = 0.2, 0.01, 5e-4
    state = BodyState(torch.zeros(2, 3), torch.tensor([[0.0, 0, 0, 1]] * 2), torch.zeros(2, 3), torch.zeros(2, 3))
    sea = FlatWater(2)
    for k in range(steps):
        cloud.step(state, sea, k / 30, 1 / 30, wind)
    return cloud


def test_one_wind_everywhere_as_a_function_equals_passing_that_wind():
    flat = torch.tensor([[-9.0, 2.0, 0.0], [3.0, 1.0, 0.0]])
    a, b = slam(flat), slam(lambda points, t: flat[:, None].expand_as(points))
    for name in ("pos", "vel", "radius", "mass"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    assert (a.mass > 0).any() and not torch.equal(a.pos, slam(None).pos)


def test_each_puff_is_asked_for_the_wind_at_its_own_place():
    seen = []

    def wind(points, t):
        seen.append(points.clone())
        return torch.where(points[..., 1:2] > 4.0, points.new_tensor([-15.0, 0, 0]), points.new_zeros(3))
    cloud = slam(wind, 1)
    blown = cloud.vel[..., 0] < -0.05
    up = cloud.mass > 0
    assert torch.equal(blown[up], (seen[0][..., 1] > 4.0)[up]) and blown.any() and (~blown & up).any()


# ---- the current

def on_a_current(u, added_mass=None):
    """The same boat, same waves: on still water, and on water that moves with u while the boat starts with u."""
    cfg, out = SeaCfg(hs=(0.8, 0.8), tp=(4.0, 4.0), num_waves=24), []
    for flow in (torch.zeros(3, 2, dtype=D), torch.tensor([u] * 3, dtype=D)):
        b = Boats(3, torch.tensor([0.0, 1.0, 2.0], dtype=D), torch.full((3,), 1.5, dtype=D), code=0, added_mass=added_mass)
        b.sea = DriftingSea(cfg, 3, dtype=D, seed=2, current=flow)
        b.vel[:, :2] += flow
        for _ in range(int(8 / (4 * DT))):
            b.step(lambda s: torch.tensor([[0.5, 0.2]] * 3, dtype=D))
        out.append((b, flow))
    return out


@pytest.mark.parametrize("slams", [False, True])
def test_a_current_carries_boat_and_waves_along_and_changes_nothing_else(slams):
    """Galileo: seen from the moving water it is the same run. Holds for buoyancy, drag, screws and the added-mass model at once."""
    from usv_core import AddedMassCfg

    (still, _), (moved, flow) = on_a_current((1.3, -0.7), AddedMassCfg() if slams else None)
    t = still.t
    # the two integrators step position by v dt, so the carried distance is exact too
    torch.testing.assert_close(moved.pos[:, :2] - flow * t, still.pos[:, :2], atol=1e-6, rtol=0)
    torch.testing.assert_close(moved.pos[:, 2], still.pos[:, 2], atol=1e-6, rtol=0)
    torch.testing.assert_close(moved.quat, still.quat, atol=1e-6, rtol=0)


def test_a_drifting_sea_without_current_is_the_same_sea():
    cfg = SeaCfg(hs=(1.0, 1.0), tp=(5.0, 5.0))
    a, b = SineWaveField(cfg, 3, seed=1), DriftingSea(cfg, 3, seed=1)
    p = torch.rand(3, 5, 3) * 20 - 10
    assert torch.equal(a.velocity(p, 3.0), b.velocity(p, 3.0)) and torch.equal(a.height(p[..., :2], 3.0), b.height(p[..., :2], 3.0))
    for x, y in zip(a.motion(p, 3.0), b.motion(p, 3.0)):
        assert torch.equal(x, y)


def test_a_scenario_with_a_current_moves_the_water():
    w = Weather(parse("water: {current_ms: 1.5, current_to_deg: 90}"), 4, dtype=D)                 # no wind: flat, but it flows to the right
    p = torch.zeros(4, 1, 3, dtype=D)
    p[..., 2] = -0.3
    torch.testing.assert_close(w.sea.velocity(p, 2.0)[:, 0], row(0.0, -1.5, 0.0).expand(4, 3), atol=1e-5, rtol=0)
    assert w.sea.height(p[..., :2], 2.0).abs().max() < 2e-6 and w.sea.slope(p[..., :2], 2.0).abs().max() < 1e-4
    w = Weather(parse("water: {current_ms: [0, 2]}\nwind: {speed_ms: 10}"), 4, dtype=D)
    before = w.sea.velocity(p, 1.0)
    w.resample(torch.tensor([2]))
    same = (w.sea.velocity(p, 1.0) == before).flatten(1).all(1)
    assert same.tolist() == [True, True, False, True]
    view = w.sea.select([2, 2, 0])
    torch.testing.assert_close(view.velocity(p[:3], 1.0), w.sea.velocity(p, 1.0)[[2, 2, 0]])
