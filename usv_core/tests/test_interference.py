"""Spray from bow slams: when it is thrown, how it flies, and that no water goes missing."""

import itertools
import math
from dataclasses import replace
from typing import get_args, get_type_hints

import pytest
import torch

from usv_core import (Autopilot, AutopilotCfg, BodyState, DampingCfg, FlatWater, HullCfg, HullGeometry, SineWaveField, WaveComponents,
                      cruise_command, quat_from_euler, sea_state)
from usv_core.conventions import body_to_world, world_to_body
from usv_core.interference import LIMITS, SprayCfg, SprayCloud, _fly, chord, kept, outline

from .sim6dof import EGO, KW, THRUST, Boats

HULL = replace(EGO, bow_freeboard=0.97)


WEDGE = dict(source="wedge", puffs=96, foam=0.0)                               # the older source, which most tests here are about


def wedge(**cfg):
    return SprayCfg(**{**WEDGE, **cfg})


def bob(n, speed, height=0.0, swing=1.0, dt=1 / 60, seconds=3.2, ahead=0.0, wind=None, cloud=None, draw=None, sea=None, **cfg):
    """Boats heaving as a sine, `speed` m/s at most, keel on average `height` above flat water. Yields the cloud after each step."""
    sea = sea or FlatWater(n)
    cloud = cloud or SprayCloud(HULL, n, wedge(**cfg))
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


def drop(n=2048, heel=0.0, across=0.0, turn=(0.0, 0.0, 0.0), fall=2.0, dt=1 / 60, sea=None, cloud=None, **cfg):
    """Boats falling bow first into flat water, left side `heel` degrees down, moving left at `across`, turning at `turn` (body
    axes). Returns the cloud after its one slam, with the water [kg] thrown left and right, and the state."""
    sea = sea or FlatWater(n)
    cloud = cloud or SprayCloud(HULL, n, wedge(**cfg))
    quat = torch.tensor([[-math.sin(math.radians(heel) / 2), 0.0, 0.0, math.cos(math.radians(heel) / 2)]]).expand(n, 4)
    omega = body_to_world(quat, torch.tensor([turn]).expand(n, 3))
    keel = body_to_world(quat, cloud._keel.expand(n, 3))
    vel = torch.tensor([[0.0, across, -fall]]).expand(n, 3) - torch.linalg.cross(omega, keel)           # of the keel: as asked
    for i in range(10):
        t = i * dt
        pos = torch.tensor([[0.0, across * t, 4.5 * dt * fall - fall * t]]).expand(n, 3) - keel
        state = BodyState(pos, quat, vel, omega)
        cloud.step(state, sea, t, dt)
        if cloud.slam.any():
            break
    assert cloud.slam.all()
    y = world_to_body(quat, cloud.pos - pos[:, None])[..., 1]
    return cloud, (cloud.mass * (y > 0)).sum().item(), (cloud.mass * (y < 0)).sum().item(), state


# wedge in water: deadrise, heel [deg], sideways / falling speed, then speed of the jets on both sides (along the side, against the
# water, / falling speed) and the left share of the water in them. Read off the drawings (their vector paths) of the exact flow in
# Semenov & Wu, Water-entry of a wedge with rolled-up vortex sheet, figures 7 a-d and 10 a-d: all eight. The law holds up to about
# 20 deg of heel; at 27 and 37 deg (a side at 87 and 82 deg to the water) nearly all the water goes to the flat side, the law keeps half.
EXACT = [(60, 10, 0.0, 2.21, 1.03, 0.60), (45, 20, 0.0, 5.85, 1.54, 0.54), (45, 0, 0.577, 3.90, 1.69, 0.79), (45, 0, 1.0, 4.63, 0.80, 0.95),
         (30, 0, 0.364, 5.73, 4.27, 0.60), (30, 0, 1.732, 8.41, 1.43, 0.93),
         pytest.param(60, 27, 0.0, 4.16, 0.38, 0.99, marks=pytest.mark.xfail(strict=True, reason="beyond the law: heel 27 deg")),
         pytest.param(45, 37, 0.0, 19.36, 1.22, 0.99, marks=pytest.mark.xfail(strict=True, reason="beyond the law: heel 37 deg"))]


@pytest.mark.parametrize("deadrise, heel, across, left, right, share", EXACT)
def test_a_wedge_heeled_or_moving_sideways_throws_as_in_the_exact_flow(deadrise, heel, across, left, right, share):
    c, water_left, water_right, state = drop(heel=heel, across=2 * across, deadrise=(deadrise, deadrise), jitter=(0.0, 0.0),
                                             slowest=(1.0, 1.0), mist=(0.0, 0.0), push=(0.0, 0.0))
    v = world_to_body(state.quat, c.vel)
    on = c.mass > 0
    for got, want in ((v[..., 1][on & (v[..., 1] > 0)], left), (v[..., 1][on & (v[..., 1] < 0)], right)):
        jet = got.abs().median().item() / (2 * math.cos(math.radians(deadrise)))
        assert jet == pytest.approx(want, rel=0.25, abs=0.6)                         # 0.6: a side the water nearly misses
    assert water_left / (water_left + water_right) == pytest.approx(share, abs=0.12)


def test_both_sides_follow_one_law_and_mirror():
    """Whatever moves the bow to a side: that side throws more, by as much as the other side does in the mirror."""
    even = drop()[0].sides.mean(0)
    assert torch.allclose(even, torch.tensor([2.0, 2.0]), atol=0.02)
    for moved in (dict(across=0.8), dict(turn=(0.0, 0.0, 0.5), across=0.8), dict(turn=(-1.0, 0.0, 0.0)), dict(heel=10.0, across=0.5)):
        other = {k: (tuple(v * s for v, s in zip(q, (-1, 1, -1))) if (q := v if isinstance(v, tuple) else None) else -v)
                 for k, v in moved.items()}
        (c, left, right, _), (m, mirror_left, mirror_right, _) = drop(**moved), drop(**other)
        assert left > 1.05 * right and c.sides[:, 0].min() > c.sides[:, 1].max()
        assert torch.allclose(c.sides, m.sides.flip(1), atol=1e-3)
        assert left / (left + right) == pytest.approx(mirror_right / (mirror_left + mirror_right), abs=0.02)


def test_yaw_and_moving_water_hit_a_side_as_moving_the_boat_does():
    class Stream(FlatWater):
        def velocity(self, xyz, t):
            return torch.tensor([0.0, -0.8, 0.0]).expand_as(xyz)

    want = drop(across=0.8)[0].sides
    assert want[:, 0].min() > 1.05 * want[:, 1].max()
    assert torch.allclose(drop(sea=Stream(2048))[0].sides, want, atol=1e-3)
    n, x = 2048, 0.4 * HULL.length                                                  # the bow swings left, the middle stays
    c = SprayCloud(HULL, n, wedge())
    omega = torch.tensor([[0.0, 0.0, 0.8 / x]]).expand(n, 3)
    for z in (0.02, -0.01):
        c.step(BodyState(torch.tensor([[0.0, 0.0, z + HULL.draft + HULL.com[2]]]).expand(n, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(n, 4),
                         torch.tensor([[0.0, 0.0, -1.8]]).expand(n, 3), omega), FlatWater(n), -z, 1 / 60)
    assert c.slam.all() and torch.allclose(c.sides - c.closing[:, None], want - 2.0, atol=0.02)


def test_water_sloping_across_the_boat_counts_as_heel():
    class Slope(FlatWater):
        def height(self, xy, t):
            return math.tan(math.radians(10.0)) * xy[..., 1]

    fixed = dict(deadrise=(35.0, 35.0), jitter=(0.0, 0.0), slowest=(1.0, 1.0))
    sloping, heeled = (c.vel[..., 1].abs().median(1).values for c in (drop(sea=Slope(2048), **fixed)[0], drop(heel=10.0, **fixed)[0]))
    c = drop(sea=Slope(2048), **fixed)[0]
    on = c.mass > 0
    left, right = c.vel[..., 1][on & (c.vel[..., 1] > 0)].median(), -c.vel[..., 1][on & (c.vel[..., 1] < 0)].median()
    assert left > 1.8 * right and torch.allclose(sloping.median(), heeled.median(), rtol=0.2)


def test_the_split_does_not_depend_on_the_step():
    sides = []
    for dt in (1 / 10, 1 / 30, 1 / 240):
        c = SprayCloud(HULL, 1, wedge())
        for i in range(round(3.0 / dt)):                                            # heaving, swaying and rolling at once
            t = i * dt
            roll, rate = 0.2 * math.sin(1.7 * t), 0.34 * math.cos(1.7 * t)
            c.step(BodyState(torch.tensor([[0.0, 0.5 * math.sin(2 * t), HULL.draft + HULL.com[2] + 1.1 * math.sin(2 * t)]]),
                             torch.tensor([[math.sin(roll / 2), 0.0, 0.0, math.cos(roll / 2)]]),
                             torch.tensor([[0.0, math.cos(2 * t), 2.2 * math.cos(2 * t)]]), torch.tensor([[rate, 0.0, 0.0]])),
                   FlatWater(1), t, dt)
            if c.slam.any():
                sides.append(c.sides[0].clone())
                break
    assert len(sides) == 3 and (sides[2][0] - sides[2][1]).abs() > 0.3
    assert torch.allclose(sides[0], sides[2], atol=0.06) and torch.allclose(sides[1], sides[2], atol=0.03)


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
    c, out, up = SprayCloud(HULL, n, wedge()), torch.zeros(n), torch.zeros(n)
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
    names = [k for k in LIMITS if k not in ("scale", "neck", "reach", "lift", "widen")]                            # those are the beams'
    corners = torch.tensor(list(itertools.product(*(LIMITS[k] for k in names))), dtype=torch.float32)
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
    c = SprayCloud(HULL, 1, wedge())
    for z in (5.0, None, -0.5):                                                                 # lifted out, reset, put back
        if z is None:
            c.reset()
        else:
            c.step(BodyState(torch.tensor([[0.0, 0.0, z]]), torch.tensor([[0.0, 0.0, 0.0, 1.0]]), torch.zeros(1, 3),
                             torch.zeros(1, 3)), FlatWater(1), 0.0, 1 / 30)
    assert c.slams.item() == 0


def test_settings_outside_the_limits_are_refused():
    for bad in (dict(water=(1e-3, 1.0)), dict(drop=(1e-3, 1e-2)), dict(deadrise=(50.0, 20.0)), dict(gust=(math.nan, 0.1)),
                dict(fingers=0), dict(fingers=9, puffs=96), dict(thin=-1.0)):
        with pytest.raises(ValueError):
            SprayCfg(**bad)
    with pytest.raises(ValueError):
        SprayCloud(HULL, 1, wedge()).step(None, None, 0.0, 0.0)


def test_each_boat_draws_its_own_numbers_within_the_ranges():
    c = SprayCloud(HULL, 4096, wedge())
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
    c = SprayCloud(HULL, m, wedge())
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


@pytest.mark.parametrize("lumps", [2, 4, 8, 16, 64])
def test_lumps_are_the_puff_cut_up(lumps):
    """All of its water, the same middle of mass, wholly inside it; uneven in size and in water; no puff wider or, seen whole, hiding more."""
    n, p = 4, 96
    c = SprayCloud(HULL, n, wedge(lumps=lumps, ragged=0.0), dtype=torch.float64)
    c.mass[:], c.drop[:] = 0.5, 1e-3
    c.radius[:], c.pos[:] = 0.2 + torch.rand(n, p, dtype=torch.float64), torch.randn(n, p, 3, dtype=torch.float64) * 5
    b = c.balls()
    assert b.radius.shape == (n, p, lumps) and c.balls().pos.equal(b.pos)                           # the same at every call
    water = b.depth * b.radius ** 2                                                                 # x density x drop / 4.5 pi: kg
    whole = c.depth() * c.radius ** 2
    assert torch.allclose(water.sum(-1), whole, rtol=1e-9)
    off = b.pos - c.pos[:, :, None]
    assert float(((off.norm(dim=-1) + b.radius) / c.radius[..., None]).max()) < 1.0
    assert float(((off * water[..., None]).sum(2) / whole[..., None]).norm(dim=-1).max()) < 0.02
    assert float((b.radius.amax(-1) / b.radius.amin(-1)).median()) > 1.2 and float((water.amax(-1) / water.amin(-1)).median()) > 1.5
    assert len({tuple(v) for v in (off / c.radius[..., None, None])[:, :, 0].reshape(-1, 3).round(decimals=6).tolist()}) > 200     # all sorts
    x = torch.linspace(-1, 1, 41, dtype=torch.float64)                                              # seen along z, by a grid of rays
    ray = torch.stack(torch.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 1, 2)
    ray = ray[ray.norm(dim=-1)[:, 0] < 1]
    place, size = (off / c.radius[..., None, None])[0, :, None, :, :2], (b.radius / c.radius[..., None])[0, :, None]
    chord = (1 - ((ray - place) / size[..., None]).square().sum(-1)).clamp_min(0.0).sqrt()          # [P, rays, lumps] of their diameter
    share = (b.depth / c.depth()[..., None])[0, :, None]
    for deep in (0.5, 2.0, 10.0, 144.0):
        ours = -torch.expm1(-(deep * share * chord).sum(-1)).mean(1)
        even = -torch.expm1(-deep * (1 - ray.square().sum(-1)).sqrt()).mean()
        assert 0.25 < float((ours / even).min()) and float((ours / even).max()) < 1.0
    c.pos += 1.0
    c.radius *= 1.5
    after = c.balls()
    assert torch.allclose((after.pos - c.pos[:, :, None]), 1.5 * off, atol=1e-9) and torch.allclose(after.radius, 1.5 * b.radius)


def test_a_ragged_surface_keeps_the_water_and_the_outline():
    """Rays side by side through lumps, from many directions: nothing beyond the ball, never more than its chord, soft and uneven at the edge, and
    on average all of the water; the same ray the same way every time, and the surface moves and grows with the lump."""
    g, kw, n = torch.Generator().manual_seed(5), {"dtype": torch.float64}, 400
    way, x = torch.randn(n, 3, generator=g, **kw), (torch.arange(61, **kw) - 30) / 28
    way = way / way.norm(dim=-1, keepdim=True)
    side = torch.linalg.cross(way, way.roll(1, -1))
    side = side / side.norm(dim=-1, keepdim=True)
    y, x = (v.reshape(-1, 1, 1) for v in torch.meshgrid(x, x, indexing="ij"))
    u = x * side + y * torch.linalg.cross(way, side)                                                # [rays, lumps, 3]
    b, phase = u.norm(dim=-1), 20 * torch.rand(n, generator=g, **kw)
    lengths = {}
    for ragged in (0.0, 0.3, 1.0, 2.0):
        near, far = chord(4.0 * way - u, way, torch.ones(1, **kw), torch.full((1,), 60.0, **kw), phase, ragged)
        lengths[ragged] = (far - near).clamp_min(0.0)
        assert not bool(lengths[ragged][b > 1 + 1e-9].any()) and bool((lengths[ragged] <= lengths[0.0] + 1e-12).all())
        water = lengths[ragged].sum(0) / lengths[0.0].sum(0) / kept(ragged)
        assert abs(float(water.mean()) - 1) < 0.03 and float(water.std()) < 0.35, (ragged, float(water.mean()), float(water.std()))
    edge = (lengths[1.0] / lengths[0.0].clamp_min(1e-9))[(b > 0.8) & (b < 0.95)]
    assert float(edge.mean()) < 0.2 and float(edge.std() / edge.mean()) > 0.5
    moved = chord(3.0 * (4.0 * way - u) + 5.0 * way, way, torch.full((1,), 3.0, **kw), torch.full((1,), 60.0, **kw), phase, 1.0)
    assert torch.allclose((moved[1] - moved[0]).clamp_min(0.0), 3.0 * lengths[1.0], atol=1e-6)
    for bad in (-0.1, 2.1, float("nan")):
        with pytest.raises(ValueError):
            SprayCfg(ragged=bad)


def test_lumps_change_only_what_is_seen():
    """The same slams with 1 even and 16 ragged lumps: every number of the cloud the same, bit for bit; a puff keeps its lumps while it flies, and the
    next one in its slot gets others."""
    clouds = [SprayCloud(HULL, 32, wedge(lumps=k, ragged=e), seed=4) for k, e in ((1, 0.0), (16, 1.0))]
    sea, before, kept, new = FlatWater(32), None, 0, 0
    for i in range(240):
        t = i / 30
        z, v = 0.5 + 1.2 * math.sin(2 * t), 2.4 * math.cos(2 * t)
        still = torch.zeros(32, 3)
        s = BodyState(still + torch.tensor([0.0, 0.0, z]), quat_from_euler(*torch.zeros(3, 32)), still + torch.tensor([3.0, 0.0, v]), still)
        for c in clouds:
            c.step(s, sea, t, 1 / 30, (-5.0, 0.0))
        a, b = clouds
        assert all(torch.equal(getattr(a, k), getattr(b, k)) for k in
                   ("pos", "vel", "radius", "mass", "drop", "age", "thrown", "landed", "thinned", "crowded", "slams", "sides", "kind"))
        if before is not None:
            same = (b.age > 1.5 / 30) & (b.mass > 0)
            assert torch.equal(b.kind[same], before[same])
            kept, new = kept + int(same.sum()), new + int((b.kind[~same] != before[~same]).sum())
        before = b.kind.clone()
    assert kept > 1000 and new > 1000 and int(b.slams.min()) >= 2
    one = a.balls()
    assert torch.equal(one.pos[:, :, 0], a.pos) and torch.equal(one.radius[..., 0], a.radius) and torch.equal(one.depth[..., 0], a.depth())
    first = b.kind[0].clone()
    b.reset([0])
    assert not torch.equal(b.kind[0], first)
    for bad in (0, 65):
        with pytest.raises(ValueError):
            SprayCfg(lumps=bad)


# ------------------------------------------------------------------ the beams of splash.py, the default source

def fall(n=64, speed=2.5, stop=-0.25, dt=1 / 60, seconds=0.6, ahead=3.0, wind=None, cloud=None, **cfg):
    """Boats whose keel, 0.3 m over flat water, comes down at `speed` and stops at `stop` m. Yields the cloud and the keel's height after each step."""
    sea, cloud = FlatWater(n), cloud or SprayCloud(HULL, n, SprayCfg(**cfg), seed=1)
    quat, zero = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(n, 4), torch.zeros(n, 3)
    for i in range(round(seconds / dt) + 1):
        t = i * dt
        keel = max(0.3 - speed * t, stop)
        cloud.step(BodyState(torch.tensor([[ahead * t, 0.0, HULL.draft + HULL.com[2] + keel]]).expand(n, 3), quat,
                             torch.tensor([[ahead, 0.0, -speed if keel > stop else 0.0]]).expand(n, 3), zero), sea, t, dt, wind)
        yield cloud, keel


def test_beams_throw_while_the_bow_goes_down_and_no_longer():
    before, during, after, last = 0.0, 0, 0.0, None
    for c, keel in fall():
        more = c.thrown - (last if last is not None else 0.0)
        before, during, after = (before + float(more.sum()) if keel > 0 else before, during + (keel > -0.25 and bool((more > 0).all())),
                                 after + float(more.sum()) if keel == -0.25 and was == -0.25 else after)
        last, was = c.thrown.clone(), keel
        assert missing(c) < 1e-6
    assert before == 0 and during >= 4 and after == 0 and c.slams.tolist() == [1] * 64
    slow = [c for c, _ in fall(speed=0.4, stop=-0.1, seconds=1.2)][-1]                         # laid down, not slammed
    assert not slow.thrown.any() and not slow.slams.any()


def test_beams_go_out_to_both_sides_low_and_alike():
    out, left = [], []
    for c, keel in fall(256, wind=(0.0, 0.0)):
        on = c.mass > 0
        if keel < -0.1 and on.any():
            assert float((c.pos[..., 1] * c.vel[..., 1] > 0)[on].float().mean()) > 0.97         # away from the hull
            left.append(float((c.mass * (c.pos[..., 1] > 0)).sum() / c.mass.sum()))
            out.append(float(c.pos[..., 2][on].quantile(0.95)))
    assert 0.47 < sum(left) / len(left) < 0.53
    assert max(out) < 1.2                                                                     # [m] an ordinary slam stays under the camera of a 6 m boat


def test_beams_do_not_depend_on_the_step():
    water = [float([c for c, _ in fall(512, dt=dt)][-1].thrown.mean()) for dt in (1 / 120, 1 / 60, 1 / 30)]
    assert max(water) / min(water) < 1.25


def test_a_harder_slam_and_a_deeper_one_throw_more():
    kg = lambda **k: float([c for c, _ in fall(256, scale=(0.01, 0.01), **k)][-1].thrown.mean())
    assert kg(stop=-0.4) > 1.5 * kg(stop=-0.2) > 0
    fast = [float(c.vel[c.mass > 0].norm(dim=-1).max()) for c, k in fall(64, speed=4.0) if k < -0.1][0]
    slow = [float(c.vel[c.mass > 0].norm(dim=-1).max()) for c, k in fall(64, speed=2.0) if k < -0.1][0]
    assert fast > 1.2 * slow


@pytest.mark.parametrize("dt", [1 / 30, 0.1])
def test_beams_at_every_corner_of_the_limits_stay_finite(dt):
    names = [k for k in LIMITS if k not in ("water", "deadrise", "slowest", "push", "start_radius", "entrain")]
    corners = list(itertools.product((0, 1), repeat=len(names)))[::7]
    draw = {k: torch.tensor([LIMITS[k][c[i]] for c in corners]) for i, k in enumerate(names)}
    n = len(corners)
    cloud = SprayCloud(HULL, n, SprayCfg(foam=1.0, puffs=100))
    cloud.draw.update(draw)
    for c, _ in fall(n, speed=7.0, stop=-0.9, dt=dt, seconds=1.0, wind=(-60.0, 60.0), cloud=cloud):
        for v in (c.pos, c.vel, c.radius, c.mass, c.depth(), c.foam, *c.balls()[:3]):
            assert bool(torch.isfinite(v).all())
        assert bool((c.mass >= 0).all()) and missing(c) < 1e-5


def test_white_water_lies_where_spray_landed_fades_and_is_left_behind():
    foam = []
    for c, keel in fall(32, seconds=3.0, scale=(0.02, 0.02)):
        foam.append(float(c.foam.sum(dtype=torch.float64)) * 0.16 ** 2)                       # [m^2]
        if keel > 0:
            assert foam[-1] == 0
    top = foam.index(max(foam))
    assert max(foam) > 0.5 and foam[top + 60] < 0.75 * foam[top]                              # a second later: exp(-1 / 2.5) = 0.67
    assert max(foam) == pytest.approx(float(c.landed.sum()), rel=0.6)                         # WHITE = 1 m^2 per kg, and some that never flew
    c = SprayCloud(HULL, 1, SprayCfg(foam=60.0))
    c.foam[0, 40, 50] = 1.0                                                                   # at x = 6.4-6.6 m
    quat, zero = torch.tensor([[0.0, 0.0, 0.0, 1.0]]), torch.zeros(1, 3)
    for i in range(12):                                                                       # 1.5 m a step: once 10 m behind, it is gone
        x = 1.5 * i
        c.step(BodyState(torch.tensor([[x, 8.0, 3.0]]), quat, zero, zero), FlatWater(1), i / 30, 1 / 30)
        assert bool(c.foam.any()) == (x - 6.48 < 9.5), x
    assert SprayCloud(HULL, 1, SprayCfg.light()).foam is None


def test_the_pieces_of_a_puff_are_the_same_until_it_lands_and_hold_its_water():
    c = [c for c, k in fall(8, seconds=0.2)][-1]
    b, on = c.balls(), c.mass > 0
    assert int(on.sum()) > 100 and b.radius.shape == (8, c.cfg.puffs, c.cfg.lumps)
    lumps = (b.depth * b.radius ** 2)[..., 1:].sum(-1)[on]                                    # without the haze, whose depth is held down
    assert torch.allclose(lumps, 0.88 * (c.depth() * c.radius ** 2)[on], rtol=1e-4)
    kind = c.kind.clone()
    c.step(BodyState(torch.tensor([[0.6, 0.0, 3.0]]).expand(8, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(8, 4), torch.zeros(8, 3), torch.zeros(8, 3)), FlatWater(8), 0.21, 0.01)
    assert torch.equal(c.kind[on], kind[on])


def test_a_plume_leaves_where_it_is_set_or_where_the_formula_throws():
    """The middle of the water that leaves, boat lengths ahead of midship, by default against splash.py's own water, and with `plume` against that setting."""
    got, eye = {}, (0.22, 0.38)
    assert SprayCfg().plume is None and SprayCfg.light().plume is None
    for plume in (eye, None):
        place, mass = [], []
        for i, (c, keel) in enumerate(fall(256, plume=plume, gather=0.02)):
            new = (c.mass > 0) & (c.age <= 1 / 60 + 1e-6)
            place.append((c.pos[..., 0] - c.vel[..., 0] * c.age - 3.0 * i / 60)[new] / HULL.length)
            mass.append(c.mass[new])
        place, order = torch.cat(place).sort()
        got[plume] = float(place[torch.searchsorted(torch.cat(mass)[order].cumsum(0), sum(m.sum() for m in mass) / 2)])
    given = c._flew.sum((0, 2)).cumsum(0) / c._flew.sum()                                      # by place, stern to stem
    k = int(torch.searchsorted(given, 0.5))
    x = torch.cat([c.shape.x[:1], c.shape.x])                                                  # a place's water lies from the one behind it up to it
    before = given[k - 1]
    formula = float(x[k] + (0.5 - before) / (given[k] - before) * (x[k + 1] - x[k])) / HULL.length
    assert abs(got[eye] - 0.27) < 0.05                                              # 0.22 to 0.38, less the quarter that washes aft
    assert abs(got[None] - formula) < 0.05 and abs(got[eye] - formula) > 0.1, (got, formula)


def test_settings_of_the_beams_are_checked():
    for bad in (dict(source="hose"), dict(lumps=1), dict(stream=0.0), dict(foam=-1.0), dict(specks=0), dict(scale=(0.0, 3.0)), dict(stretch=0.5)):
        with pytest.raises(ValueError):
            SprayCfg(**bad)
    assert SprayCfg.light(puffs=96).puffs == 96 and SprayCfg.light().specks == 1


# ------------------------------------------------------------------ the boat is solid

PLANING = HullCfg(shape="planing", length=6.0, beam=2.2, draft=0.45, freeboard=0.65, deadrise=18.0, com=(0.0, 0.0, 0.1), columns=(16, 6))


def rolling(hull, n=48, dt=1 / 30, seconds=2.4, cfg=None, seed=0):
    """Boats that heave, pitch, roll, yaw and drift, each its own way, and slam every 0.8 s, in up to 20 m/s of wind from anywhere."""
    g = torch.Generator().manual_seed(seed)
    u = lambda a, b: a + (b - a) * torch.rand(n, generator=g)
    way, force, phase, roll, pitch, side = u(0, 2 * math.pi), u(0, 20), u(0, 6.28), u(0.05, 0.5), u(0.05, 0.3), u(-1.5, 1.5)
    wind, sea, c, w = torch.stack([force * way.cos(), force * way.sin()], -1), FlatWater(n), SprayCloud(hull, n, cfg, seed=seed), 2 * math.pi / 0.8

    def pose(t):
        q = quat_from_euler(roll * torch.sin(3 * t + phase), pitch * torch.cos(w * t + 0.7 * phase), 0.4 * torch.sin(t + phase))
        return torch.stack([4.0 * t * torch.ones(n), side * t, hull.draft + hull.com[2] + 0.1 + 0.35 * torch.sin(w * t + phase)], -1), q
    for i in range(round(seconds / dt) + 1):
        t = torch.tensor(i * dt)
        (p, q), (p0, q0), (p1, q1) = pose(t), pose(t - 1e-2), pose(t + 1e-2)
        spin = 2 * torch.stack([q1[:, 3:] * -q0[:, :3] + q0[:, 3:] * q1[:, :3] - torch.linalg.cross(q1[:, :3], q0[:, :3])], 0)[0] / 2e-2
        c.step(BodyState(p, q, (p1 - p0) / 2e-2, spin), sea, float(t), dt, wind)
        yield c


def within(hull, q, by=0.0):
    half, deck = outline(hull, q[..., 0], q[..., 2])
    return (q[..., 1].abs() < half - by) & (q[..., 2] < deck - by)


@pytest.mark.parametrize("hull", [HULL, PLANING], ids=["workboat", "planing"])
@pytest.mark.parametrize("cfg, dt, clip", [(SprayCfg(foam=0.0), 1 / 30, 0.15), (SprayCfg(foam=0.0), 0.1, 0.25), (SprayCfg.light(), 0.1, 0.25),
                                           (SprayCfg(**WEDGE), 1 / 30, 0.15)], ids=["full", "full 10 Hz", "light 10 Hz", "wedge"])
def test_spray_never_passes_through_the_boat(hull, cfg, dt, clip):
    """No puff inside the hull after any step; none that went through it: never over the middle line, no straight line between two steps that
    cuts its curved side deeper than `clip` (in 0.1 s the wind carries a puff 2 m round the bow: the way bends, the line does not;
    there one line in 100,000 cuts deeper, 5 of 532,264 and 6 of 540,106 over 12 seeds with two versions of splash.py, so up to 2 of a run's 45,000 may;
    for the planing bow at 10 Hz that is counted over many seeds, in the next test); less than 2 % of the volume of what the sensors see inside; the water adds up."""
    seen, u, aboard = 0, torch.linspace(0, 1, 41)[:, None, None, None], 0.0
    g = torch.Generator().manual_seed(1)
    ball = torch.randn(48, 3, generator=g)
    ball = ball / ball.norm(dim=-1, keepdim=True) * torch.rand(48, 1, generator=g) ** (1 / 3)
    volume = inside = 0.0
    deep = 0
    for i, c in enumerate(rolling(hull, dt=dt, cfg=cfg)):
        on, end = c.mass > 0, c._seen(c.pos, *c.boat)
        way = c._from + (end - c._from) * u
        seen += int(on.sum())
        assert not bool((within(hull, end) & on).any())
        deep += int((within(hull, way, clip).any(0) & on).sum())
        assert hull is PLANING and dt > 0.05 or deep <= (2 if dt > 0.05 else 0)
        past = c._from[..., 1] * end[..., 1] < 0
        cut = c._from + (end - c._from) * (c._from[..., 1] / (c._from[..., 1] - end[..., 1])).nan_to_num(0.0)[..., None]
        assert not bool((past & on & within(hull, cut, 0.02)).any())
        assert missing(c) < 1e-5 and bool((c.aboard <= c.landed + 1e-12).all())
        if i % 4 == 0 and on.any():
            b = c.balls()
            full = on[..., None] & (b.depth > 0)
            at = b.pos[full][:, None] + b.radius[full][:, None, None] * ball
            boat = torch.arange(len(on))[:, None, None].expand_as(full)[full]
            own = ((at.double() - c.boat[0][boat][:, None]) @ c.boat[1][boat].transpose(1, 2)).float() + c._com
            part = b.radius[full] ** 3
            volume, inside = volume + float(part.sum()), inside + float((within(hull, own).float().mean(1) * part).sum())
        aboard = float(c.aboard.sum() / c.thrown.sum().clamp_min(1e-9))
    assert seen > 2000 and inside < 0.02 * volume and aboard < 0.5


DEEPEST = {True: 0.45, False: 0.50}                       # [m] light, full. Measured over the 24 seeds: 0.429 and 0.479; with the old place of the spray 0.470 and 0.525


@pytest.mark.parametrize("light", [True, False], ids=["light", "full"])
def test_few_ways_cut_the_round_bow_of_a_planing_boat_and_none_deeply(light):
    """At 10 steps a second, seeds 0 to 23 (light) and 0 to 11 (full; half a minute each): straight lines between two steps that cut the hull deeper than 0.25 m, at most 4 in 100,000, and none deeper
    than DEEPEST. Until Jan 2027 a single run was allowed 2; the old place of the spray (`plume`) broke that in 6 of 48 runs, the new one in 6.
    Measured over seeds 0 to 23, old place / new: light 18 of 1,074,813 / 29 of 1,035,638, full 35 of 2,051,059 / 43 of 1,981,743."""
    seen, deep, worst, u = 0, 0, 0.0, torch.linspace(0, 1, 41)[:, None, None, None]
    for seed in range(24 if light else 12):
        for c in rolling(PLANING, dt=0.1, cfg=SprayCfg.light() if light else SprayCfg(foam=0.0), seed=seed):
            on, end = c.mass > 0, c._seen(c.pos, *c.boat)
            half, deck = outline(PLANING, (way := c._from + (end - c._from) * u)[..., 0], way[..., 2])
            inside = torch.minimum(half - way[..., 1].abs(), deck - way[..., 2]).amax(0)[on]
            seen, deep = seen + len(inside), deep + int((inside > 0.25).sum())
            worst = max(worst, float(inside.max()) if len(inside) else 0.0)
    assert seen > 500_000 and deep <= 4e-5 * seen and worst < DEEPEST[light], (seen, deep, worst)


def test_without_a_solid_boat_the_same_spray_is_inside_it():
    """The test above can fail."""
    share = [float((within(HULL, c._seen(c.pos, *c.boat)) & (c.mass > 0)).sum() / (c.mass > 0).sum().clamp_min(1)) for c in rolling(HULL, cfg=SprayCfg(solid=False, foam=0.0))]
    assert max(share) > 0.2


def test_water_that_meets_the_side_runs_along_it_and_what_falls_on_the_deck_stays():
    c = SprayCloud(HULL, 1, SprayCfg(foam=0.0))
    quat, zero, sea = torch.tensor([[0.0, 0.0, 0.0, 1.0]]), torch.zeros(1, 3), FlatWater(1)
    state = BodyState(torch.tensor([[0.0, 0.0, HULL.draft + HULL.com[2] - HULL.draft]]), quat, zero, zero)                    # afloat at its line
    c.step(state, sea, 0.0, 1e-3)
    for k, (pos, vel) in enumerate((((0.0, 2.0, 0.25), (1.0, -10.0, 0.0)), ((0.0, 0.0, 1.2), (0.0, 0.0, -10.0)), ((2.0, 1.4, 1.5), (0.0, -10.0, 0.0)))):
        c.pos[0, k], c.vel[0, k], c.mass[0, k], c.drop[0, k], c.radius[0, k] = torch.tensor(pos), torch.tensor(vel), 0.1, 5e-3, 0.1
    c.thrown += 0.3
    for i in range(6):                                                                       # blown at the side; down on the deck; across, over it
        c.step(state, sea, 0.02 * (i + 1), 0.02)
    side, over = c.pos[0, 0], c.pos[0, 2]
    assert float(side[1]) == pytest.approx(HULL.beam / 2, abs=0.05) and abs(float(c.vel[0, 0, 1])) < 0.5 and float(side[0]) > 0.05
    assert float(c.mass[0, 1]) == 0 and float(c.aboard[0]) == pytest.approx(0.1, rel=1e-5) and float(c.landed[0]) == pytest.approx(0.1, rel=1e-5)
    assert float(over[1]) < 0.5 and float(c.mass[0, 2]) > 0


def test_the_lower_side_throws_more_and_a_slam_no_more_than_the_most():
    n, sea, zero = 128, FlatWater(128), torch.zeros(128, 3)
    c, heel = SprayCloud(HULL, n, SprayCfg(foam=0.0)), torch.full((n,), math.radians(10))                                     # left side up
    quat = quat_from_euler(heel, torch.zeros(n), torch.zeros(n))
    for i in range(18):
        keel = max(0.2 - 3.0 * i / 60, -0.4)
        c.step(BodyState(torch.tensor([[3.0 * i / 60, 0.0, HULL.draft + HULL.com[2] + keel]]).expand(n, 3), quat, torch.tensor([[3.0, 0.0, -3.0]]).expand(n, 3), zero), sea, i / 60, 1 / 60)
    right = (c.mass * (c._seen(c.pos, *c.boat)[..., 1] < 0)).sum() / c.mass.sum()
    assert float(right) > 0.75 and float(c.thrown.max()) <= c.cfg.most * HULL.length ** 3 * (0.4 / 0.06 / HULL.length) ** 3 * 1.01 and float(c.thrown.min()) > 0


def test_a_strong_wind_takes_new_spray_along_only_little_by_little():
    """Up to 6 m/s it feels all of it at once; a drop in 18 m/s starts as in 6 and ends as in 18."""
    quat, zero, sea = torch.tensor([[0.0, 0.0, 0.0, 1.0]]), torch.zeros(1, 3), FlatWater(1)
    far, state = {}, BodyState(torch.tensor([[50.0, 0.0, 0.0]]), quat, zero, zero)
    for wind in (6.0, 18.0):
        for shelter in (0.1, 1e-3):
            c = SprayCloud(HULL, 1, SprayCfg(foam=0.0, shelter=shelter))
            c.mass[0, 0], c.drop[0, 0], c.radius[0, 0], c.pos[0, 0, 2] = 0.05, 2e-4, 0.1, 30.0
            way = []
            for i in range(60):
                c.step(state, sea, i / 60, 1 / 60, (wind, 0.0))
                way.append(float(c.vel[0, 0, 0]))
            far[wind, shelter] = way
    assert far[6.0, 0.1] == far[6.0, 1e-3]
    assert far[18.0, 0.1][2] < 0.75 * far[18.0, 1e-3][2] and far[18.0, 0.1][-1] == pytest.approx(far[18.0, 1e-3][-1], rel=0.03)


def test_a_plunge_throws_more_and_a_shallow_hit_does_not_know_of_it():
    kg = lambda d, p: float([c for c, _ in fall(256, scale=(0.05, 0.05), stop=-d, seconds=0.8, plunge=p)][-1].thrown.mean())
    assert kg(0.7, 3.0) > 1.2 * kg(0.7, 0.0) and kg(0.3, 3.0) == kg(0.3, 0.0)                  # DEEP is 0.37 m for this boat


@pytest.mark.parametrize("inference", [False, True])
def test_the_sensors_never_see_an_old_cloud(inference):
    with torch.inference_mode(inference):
        c = [c for c, _ in fall(4, seconds=0.2)][-1]
        seen = c.balls()
        assert c.balls() is seen                                                              # worked out once for all sensors
        c.step(BodyState(torch.tensor([[0.6, 0.0, 3.0]]).expand(4, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(4, 4), torch.zeros(4, 3), torch.zeros(4, 3)), FlatWater(4), 0.21, 0.01)
        assert not torch.equal(c.balls().pos, seen.pos)
        seen = c.balls()
        c.reset([1])
        assert bool((c.balls().depth[1] == 0).all()) and bool((seen.depth[1] > 0).any())
    if not inference:
        c.pos += 1.0                                                                          # by hand
        assert not torch.equal(c.balls().pos[0], seen.pos[0])


SHAPES = get_args(get_type_hints(HullCfg)["shape"])                                       # all there are, so a new one is covered too


@pytest.mark.parametrize("source", ["beams", "wedge"])
@pytest.mark.parametrize("shape", SHAPES)
def test_every_hull_shape_goes_through_a_slam(shape, source):
    hull = replace(HULL, shape=shape)
    c = SprayCloud(hull, 4, SprayCfg(source=source), seed=1)
    for c, _ in fall(4, cloud=c):
        own = c._seen(c.pos, *c.boat)
        half, deck = outline(hull, own[..., 0], own[..., 2])
        assert not ((own[..., 1].abs() < half) & (own[..., 2] < deck) & (c.mass > 0)).any() and missing(c) < 1e-6
    assert c.slams.tolist() == [1] * 4 and (c.thrown > 0).all() and torch.isfinite(c.balls().pos).all()


@pytest.mark.parametrize("shape", SHAPES)
def test_the_solid_boat_has_the_volume_that_floats_it(shape):
    hull = replace(HULL, shape=shape)
    at = lambda n: (torch.arange(n, dtype=torch.float64) + 0.5) / n
    x, z = torch.meshgrid((at(800) - 0.5) * hull.length, -at(400) * hull.draft, indexing="ij")
    held = 2 * outline(hull, x, z)[0].clamp_min(0.0).mean() * hull.length * hull.draft
    assert float(held) == pytest.approx(HullGeometry(hull).volume, rel=0.01)
