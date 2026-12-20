"""Spray from bow slams: when it is thrown, how it flies, and that no water goes missing."""

import itertools
import math
from dataclasses import replace

import pytest
import torch

from usv_core import (Autopilot, AutopilotCfg, BodyState, DampingCfg, FlatWater, HullGeometry, SineWaveField, WaveComponents,
                      cruise_command, sea_state)
from usv_core.interference import LIMITS, SprayCfg, SprayCloud, _fly

from .sim6dof import EGO, KW, THRUST, Boats

HULL = replace(EGO, bow_freeboard=0.97)


def bob(n, speed, height=0.0, swing=1.0, dt=1 / 60, seconds=3.2, ahead=0.0, wind=None, cloud=None, draw=None, sea=None, **cfg):
    """Boats heaving as a sine, `speed` m/s at most, keel on average `height` above flat water. Yields the cloud after each step."""
    sea = sea or FlatWater(n)
    cloud = cloud or SprayCloud(HULL, n, SprayCfg(**cfg))
    cloud.draw.update(draw or {})
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(n, 4)
    w, zero = speed / swing, torch.zeros(n, 3)
    for i in range(round(seconds / dt) + 1):
        t = i * dt
        z = HULL.draft + HULL.com[2] + height + swing * math.sin(w * t)
        cloud.step(BodyState(torch.tensor([[ahead * t, 0.0, z]]).expand(n, 3), quat,
                             torch.tensor([[ahead, 0.0, speed * math.cos(w * t)]]).expand(n, 3), zero), sea, t, dt, wind)
        yield cloud


def missing(c):
    return ((c.thrown - c.in_air() - c.landed - c.thinned).abs() / c.thrown.clamp_min(1e-9)).max().item()


def test_a_slam_needs_the_bow_out_and_a_fast_return():
    for speed, height, slams in [(3.0, -1.1, 0), (0.6, 0.0, 0), (2.1, 0.0, 1), (2.1, 1.1, 0)]:   # under, too slow, slam, flying
        c = [c for c in bob(4, speed, height, seconds=0.9 * 2 * math.pi / speed)][-1]
        assert c.slams.tolist() == [slams] * 4
        assert (c.thrown > 0).tolist() == [slams > 0] * 4


def test_one_slam_is_one_burst_at_any_step():
    """Closing speed and water thrown do not depend on the step: an effect per step would double when it is halved."""
    got = {}
    for dt in (1 / 10, 1 / 30, 1 / 60, 1 / 240):
        runs = [(c.slam.any().item(), c.closing.max().item(), c.thrown.clone()) for c in bob(8, 2.1, dt=dt, seconds=11)]
        got[dt] = [v for s, v, _ in runs if s], runs[-1][2]
    for dt, (v, thrown) in got.items():
        assert len(v) == 4 and max(abs(x - 2.1) for x in v) < 0.03
        assert torch.allclose(thrown, got[1 / 240][1], rtol=0.03)


def test_the_burst_starts_when_keel_and_water_meet_not_at_the_end_of_the_step():
    for i, c in enumerate(bob(8, 2.2, dt=0.1)):
        if c.slam.any():
            break
    met = math.pi / 2.2                                                                         # the sine comes back through zero
    assert torch.allclose(c.age[c.mass > 0], torch.tensor(i * 0.1 - met), atol=0.005) and 0.02 < i * 0.1 - met < 0.1


def test_harder_slams_throw_more_water_faster():
    out = []
    for speed in (1.0, 2.0, 4.0):
        c = next(c for c in bob(64, speed) if c.slam.any())
        out.append((c.thrown.clone(), c.vel[..., 2].amax(1)))
    for (m0, v0), (m1, v1) in zip(out, out[1:]):
        assert torch.allclose(m1 / m0, torch.tensor(4.0, dtype=torch.float64), rtol=0.05)
        assert v1.median() > 1.7 * v0.median()


def test_spray_leaves_both_sides_outward_and_up():
    c = next(c for c in bob(64, 3.0, ahead=4.0, jitter=(0.0, 0.0)) if c.slam.any())
    y, vy, vz = c.pos[..., 1], c.vel[..., 1], c.vel[..., 2]
    on = c.mass > 0
    assert (((y > 0) & on).sum(1) > 16).all() and (((y < 0) & on).sum(1) > 16).all()       # of 24: nearly dry ones are thin at once
    assert (y * vy)[on].min() > 0 and (c.vel[..., 0][on] > 0).all()
    assert (vz.amax(1) > 2).all()
    still = next(c for c in bob(64, 3.0, jitter=(0.0, 0.0)) if c.slam.any())                 # forward speed throws it wider
    assert (c.vel[..., 1].abs().amax(1) - still.vel[..., 1].abs().amax(1)).median() > 0.7


def test_the_smallest_drops_are_the_fastest():
    c = next(c for c in bob(64, 3.0) if c.slam.any())
    fast, small = c.vel.norm(dim=-1), torch.where(c.mass > 0, c.drop, 1.0)
    assert (fast.gather(1, small.argmin(1, keepdim=True)) > fast.gather(1, c.drop.argmax(1, keepdim=True))).all()


def fine(v0, wind, d, times, dt=2e-5):
    """Reference path of one drop: plain small steps in double precision, drag written out again (Morrison 2013)."""
    pos, vel, out, t = torch.zeros_like(v0), v0.clone(), [], 0.0
    for t1 in times:
        while t < t1 - dt / 2:
            u = vel - wind
            s = u.norm(dim=-1, keepdim=True)
            re = s * d / 1.46e-5
            cd = (24 / re + 2.6 * (re / 5) / (1 + (re / 5) ** 1.52) + 0.411 * (re / 2.63e5) ** -7.94 / (1 + (re / 2.63e5) ** -8)
                  + re**0.8 / 4.61e5)
            acc = -0.75 * 1.225 * cd * s * u / (1025.0 * d)
            acc[..., 2] -= 9.80665
            pos, vel, t = pos + vel * dt + acc * dt * dt / 2, vel + acc * dt, t + dt
        out.append(pos.clone())
    return torch.stack(out)


def test_a_drop_flies_as_a_finely_stepped_one_and_halving_changes_little():
    d = torch.tensor([0.05e-3, 0.2e-3, 1e-3, 3e-3, 7.7e-3], dtype=torch.float64).repeat_interleave(2)[:, None]
    v0 = torch.tensor([[-1.0, 6.0, 9.0], [2.0, 1.0, 2.0]], dtype=torch.float64).repeat(5, 1)
    wind = torch.tensor([[-12.0, 3.0, 0.0]], dtype=torch.float64)
    times = [0.2, 0.4, 0.6, 0.8, 1.0]
    ref = fine(v0, wind, d, times, 2e-5)

    def path(dt):
        p, v, out = torch.zeros(10, 1, 3), v0.float()[:, None], []
        for i in range(round(1.0 / dt)):
            p, v, _ = _fly(p, v, wind.float()[None], d.float(), torch.full((10, 1), dt), 1025.0)
            if any(abs((i + 1) * dt - t) < 1e-6 for t in times):
                out.append(p[:, 0].clone())
        return torch.stack(out).double()

    coarse, half = path(1 / 30), path(1 / 60)
    assert (coarse - ref).abs().max() < 0.02 and (half - ref).abs().max() < 0.01                 # [m]
    flown = (ref - torch.cat([torch.zeros(1, 10, 3).double(), ref[:-1]])).norm(dim=-1).cumsum(0)
    assert ((coarse - half).abs().amax(-1) / flown).max() < 0.01


def test_fall_speed_of_drops():
    """Fall speeds of water drops in still air, Gunn & Kinzer 1949: 0.27, 4.03, 6.49 m/s at 0.1, 1, 2 mm. Bigger drops flatten,
    spheres do not: no check there."""
    d = torch.tensor([[0.1e-3, 1e-3, 2e-3]])
    p, v = torch.zeros(1, 3, 3), torch.zeros(1, 3, 3)
    for _ in range(150):
        p, v, _ = _fly(p, v, torch.zeros(1, 1, 3), d, torch.full((1, 3), 1 / 30), 1000.0)
    assert torch.allclose(-v[0, :, 2], torch.tensor([0.27, 4.03, 6.49]), rtol=0.1)


def test_halving_the_step_leaves_the_whole_cloud_alike():
    """Mean height, distance and water aloft of 1,000 boats' clouds through one slam (the random draws differ between the runs)."""
    def curves(dt):
        out, k = [], round(1 / 30 / dt)
        for i, c in enumerate(bob(1000, 2.5, swing=1.25, dt=dt, wind=(-8.0, 0.0), seconds=2.6)):
            if i % k == 0:
                out.append(torch.stack([c.in_air().float().mean(), (c.mass * c.pos[..., 2]).sum(1).mean(),
                                        (c.mass * c.pos[..., 1].abs()).sum(1).mean()]))
        return torch.stack(out)
    a, b = curves(1 / 30), curves(1 / 60)
    assert ((a - b).abs().amax(0) / b.amax(0)).max() < 0.05


def test_the_shape_is_that_of_real_spray():
    """Footage of small fast boats: wings sideways 2-3 times further than up, in separate streaks; the water is down within about a
    second, mist hangs behind the boat for longer."""
    seen, slam = {}, None
    for i, c in enumerate(bob(300, 2.5, swing=1.25, ahead=3.0, wind=(-6.0, 0.0), seconds=3.0)):      # one slam, at 1.6 s
        slam = i if slam is None and c.slam.any() else slam
        if slam is not None and i - slam in (24, 72):                                            # 0.4 and 1.2 s later
            seen[i - slam] = (c.pos.clone(), c.mass.clone(), c.drop.clone(), -torch.expm1(-c.depth()) > 0.05, 3.0 * i / 60)

    pos, mass, drop, visible, _ = seen[24]
    reach = (pos[..., 1].abs() * visible).amax(1) - HULL.beam / 2
    top = (pos[..., 2] * visible).amax(1)
    assert 1.3 < (reach / top.clamp_min(0.1)).median() < 4 and 1.5 < reach.median() < 5
    full = mass.sort(1).values                                                              # uneven: 8 of 96 puffs hold far more
    assert (full[:, -8:].sum(1) > 0.35 * full.sum(1)).float().mean() > 0.9
    pos, mass, drop, visible, boat = seen[72]
    assert (mass.sum(1) / c.thrown).median() < 0.05
    assert visible.any(1).float().mean() > 0.6
    assert drop[visible].median() < 0.5e-3 and pos[..., 0][visible].quantile(0.9) < boat


def test_a_fast_boat_throws_the_wings_seen_in_footage():
    """A clip of a planing boat: flat wings 2-3 boat widths out on each side, about one up. Its 12 m/s and a hard slam at 6 m/s are
    guesses from the picture."""
    sea, n = FlatWater(300), 300
    c, out, up = SprayCloud(HULL, n), torch.zeros(n), torch.zeros(n)
    for i in range(45):
        t = i / 30
        z = max(HULL.draft + HULL.com[2] + 0.1 - 6 * t, HULL.com[2])                             # falls in once and stays in
        c.step(BodyState(torch.tensor([[12 * t, 0.0, z]]).expand(n, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(n, 4),
                         torch.tensor([[12.0, 0.0, -6.0]]).expand(n, 3), torch.zeros(n, 3)), sea, t, 1 / 30, (-8.0, 0.0))
        visible = -torch.expm1(-c.depth()) > 0.05
        out = torch.maximum(out, ((c.pos[..., 1].abs() + c.radius / 2) * visible).amax(1) - HULL.beam / 2)
        up = torch.maximum(up, ((c.pos[..., 2] + c.radius / 2) * visible).amax(1))
    assert (c.slams == 1).all()
    assert 2 < out.median() / HULL.beam < 3.5 and 0.5 < up.median() / HULL.beam < 1.5


def test_wind_carries_the_spray():
    last = {w: [c for c in bob(64, 3.0, wind=(w, 0.0), seconds=2.0)][-1] for w in (-15.0, 0.0, 15.0)}
    x = {w: (c.pos[..., 0] * c.mass).sum() / c.mass.sum() for w, c in last.items()}
    assert x[-15.0] < x[0.0] - 2 and x[15.0] > x[0.0] + 2


def test_water_is_accounted_for_also_when_the_pool_is_full():
    mist = dict(puffs=50, drop=(5e-5, 1e-4), drop_spread=0.0, deadrise=(50.0, 50.0))            # hangs in the air between slams
    for dt in (1 / 120, 1 / 30, 1 / 10):
        crowded = False
        for c in bob(32, 4.0, swing=0.8, dt=dt, seconds=8, wind=(5.0, 0.0), **mist):
            assert missing(c) < 1e-5
            assert ((c.mass > 0).sum(1) <= 50).all()
            crowded |= (c.crowded > 0).float().mean().item() > 0.8
        assert crowded and (c.crowded <= c.thinned).all() and (c.slams > 4).all()
    for c in bob(32, 2.0, seconds=14):
        pass
    assert missing(c) < 1e-5 and (c.in_air() < 0.02 * c.thrown).all() and (c.landed > 0.9 * c.thrown).all()


@pytest.mark.parametrize("dt, winds", [(1 / 30, [(-60.0, 60.0)]), (0.1, [None, (-60.0, 60.0)])])
def test_every_corner_of_the_limits_stays_finite(dt, winds):
    """Every setting at either limit, together with every other setting at its limits, in a storm and at the hardest slam."""
    names = list(LIMITS)
    corners = torch.tensor(list(itertools.product(*LIMITS.values())), dtype=torch.float32)
    draw = {name: corners[:, i].clone() for i, name in enumerate(names)}
    for wind in winds:
        for c in bob(len(corners), 20.0, swing=10.0, dt=dt, ahead=20.0, seconds=2.6, wind=wind, draw=draw, thin=0.0,
                     drop_spread=2.0):
            assert all(torch.isfinite(v).all() for v in (c.pos, c.vel, c.radius, c.mass, c.depth()))
            assert missing(c) < 1e-4
        assert (c.slams >= 1).all() and c.closing.max() <= math.sqrt(9.80665 * HULL.length)


def test_a_broken_input_ends_the_puffs_instead_of_keeping_them():
    for c in bob(4, 3.0, seconds=1.5):
        pass
    assert (c.in_air() > 0).all()
    state = BodyState(torch.full((4, 3), math.nan), torch.full((4, 4), math.nan), torch.full((4, 3), math.nan), torch.zeros(4, 3))
    c.step(state, FlatWater(4), 2.0, 1 / 60, (math.nan, 0.0))
    assert (c.in_air() == 0).all() and missing(c) < 1e-5 and not c.slam.any()


def test_reset_clears_only_those_boats_and_a_jump_is_no_slam():
    for c in bob(4, 3.0, seconds=1.5):
        pass
    before, draw = c.thrown.clone(), c.draw["water"].clone()
    c.reset([1, 3])
    assert (c.thrown[[1, 3]] == 0).all() and (c.mass[[1, 3]] == 0).all() and (c.slams[[1, 3]] == 0).all()
    assert (c.thrown[[0, 2]] == before[[0, 2]]).all() and (c.mass[[0, 2]] > 0).any(1).all()
    assert (c.draw["water"][[1, 3]] != draw[[1, 3]]).all() and (c.draw["water"][[0, 2]] == draw[[0, 2]]).all()
    c = SprayCloud(HULL, 1)
    for z in (5.0, None, -0.5):                                                                 # lifted out, reset, put back
        if z is None:
            c.reset()
        else:
            c.step(BodyState(torch.tensor([[0.0, 0.0, z]]), torch.tensor([[0.0, 0.0, 0.0, 1.0]]), torch.zeros(1, 3),
                             torch.zeros(1, 3)), FlatWater(1), 0.0, 1 / 30)
    assert c.slams.item() == 0


def test_settings_outside_the_limits_are_refused():
    for bad in (dict(water=(1e-3, 1.0)), dict(drop=(1e-3, 1e-2)), dict(deadrise=(50.0, 20.0)), dict(gust=(math.nan, 0.1)),
                dict(fingers=0), dict(fingers=9), dict(thin=-1.0)):
        with pytest.raises(ValueError):
            SprayCfg(**bad)
    with pytest.raises(ValueError):
        SprayCloud(HULL, 1).step(None, None, 0.0, 0.0)


def test_each_boat_draws_its_own_numbers_within_the_ranges():
    c = SprayCloud(HULL, 4096)
    for name, v in c.draw.items():
        lo, hi = getattr(c.cfg, name)
        assert v.min() >= lo and v.max() <= hi and v.min() < lo + 0.02 * (hi - lo) and v.max() > hi - 0.02 * (hi - lo)


@pytest.fixture(scope="module")
def cells():
    """kg a minute and slams a minute of 32 boats a cell, 40 s in wind seas, under autopilot. Same boats, same draws, same seeds."""
    n, plan = 32, {"calm": (0, 5.0, 1), "SS2": (2, 3.0, 1), "SS3": (3, 3.0, 1), "SS3 fast": (3, 5.0, 1), "SS3 running": (3, 3.0, 0)}
    seas = [SineWaveField(sea_state(code or 2, period="wind"), n, dtype=torch.float64, seed=7).waves
            for code, _, _ in plan.values()]
    seas[0].amp[:] = 0
    waves = WaveComponents(**{f: torch.cat([getattr(s, f) for s in seas]) for f in WaveComponents.__dataclass_fields__})
    speed = torch.tensor([v for _, v, _ in plan.values()], **KW).repeat_interleave(n)
    turn = torch.tensor([math.pi * into for _, _, into in plan.values()], **KW).repeat_interleave(n)
    psi = waves.heading.to(torch.float64) + turn
    m = len(speed)
    b = Boats(m, psi, speed, hull=HULL)
    b.sea = SineWaveField.from_components(waves)
    ap = Autopilot(m, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), dtype=torch.float64)
    ap.speed[:], ap.heading[:] = speed, psi
    ap.feedforward[:] = cruise_command(HullGeometry(HULL), DampingCfg(), THRUST, speed)
    c = SprayCloud(HULL, m)
    c.draw = {k: v[:n].repeat(len(plan)) for k, v in c.draw.items()}
    for i in range(50 * 30):
        b.step(lambda s: ap(s, 1 / 30))
        if i >= 300:
            c.step(b.state, b.sea, b.t, 1 / 30)
    assert missing(c) < 1e-5
    return {k: (v.mean().item() * 1.5, s.float().mean().item() * 1.5) for k, v, s in zip(plan, c.thrown.split(n), c.slams.split(n))}


def test_spray_grows_with_sea_and_speed_and_stops_running_with_the_waves(cells):
    kg = {k: v[0] for k, v in cells.items()}
    assert kg["calm"] == 0
    assert 0 < kg["SS2"] < 0.5 * kg["SS3"]
    assert kg["SS3 fast"] > 1.1 * kg["SS3"]
    assert kg["SS3 running"] < 0.05 * kg["SS3"]
