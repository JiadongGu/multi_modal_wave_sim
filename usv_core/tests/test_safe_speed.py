"""Safe-speed labels (usv_core.safe_speed): hand-worked cases and a brute-force cross-check.

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_safe_speed.py -q
"""

import math

import torch

from usv_core import Traffic, WorldObjects, box, capsule, circle
from usv_core.safe_speed import SafeSpeedCfg, bounds, safe_speeds, vo_penalty

DT = torch.float64


def world(shapes, n=1):
    o = WorldObjects(n, max(1, len(shapes)), dtype=DT)
    for w in range(n):
        o.set(w, shapes)
    return o


def traffic(boats, n=1):
    """boats: list of (x, y, heading, speed, length, beam)."""
    tr = Traffic(n, max_vessels=max(1, len(boats)), dtype=DT)
    for w in range(n):
        for k, (x, y, h, s, length, beam) in enumerate(boats):
            tr.set_steady(w, k, x, y, h, s, length=length, beam=beam)
    return tr


def at_rest(n=1):
    return torch.zeros(n, 2, dtype=DT), torch.zeros(n, 2, dtype=DT)


def direction(ss, deg):
    d = ss.angles.shape[1]
    return int(round(deg / 360.0 * d)) % d


def test_empty_water_everything_safe():
    cfg = SafeSpeedCfg(directions=36, speeds=11)
    p, v = at_rest()
    ss = safe_speeds(cfg, p, v)
    assert bool(ss.safe.all())
    assert torch.allclose(ss.lo, torch.zeros_like(ss.lo)) and torch.allclose(ss.hi, torch.full_like(ss.hi, cfg.v_max))


def test_pillar_ahead_matches_the_ray_distance():
    """Pillar r = 1 at 20 m ahead, ego radius 3 (+0 margin): grown radius 4. Heading theta hits it at
    L = 20 cos - sqrt(16 - 400 sin^2); unsafe from speed L / horizon. Away from it: all safe."""
    cfg = SafeSpeedCfg(directions=360, speeds=201, v_max=5.0, horizon=10.0, ego_radius=3.0, margin=0.0)
    p, v = at_rest()
    ss = safe_speeds(cfg, p, v, objects=world([circle(20.0, 0.0, 1.0)]))
    step = cfg.v_max / (cfg.speeds - 1)
    for deg in (0, 5, 10):
        th = math.radians(deg)
        L = 20 * math.cos(th) - math.sqrt(16 - 400 * math.sin(th) ** 2)
        hi = float(ss.hi[0, direction(ss, deg)])
        assert L / cfg.horizon - step <= hi <= L / cfg.horizon + 1e-9, (deg, hi, L / cfg.horizon)
    for deg in (15, 90, 180, 270):                         # asin(4 / 20) = 11.5 deg: these miss it
        assert bool(ss.safe[0, direction(ss, deg)].all()), deg


def test_head_on_boat():
    """Boat 20 x 5 m at 50 m ahead coming at 3 m/s. Gap to the grown hull: 50 - 10 - 3 = 37 m.
    Standing still: 37 / 3 = 12.3 s > 10 s, safe. Ahead at s: unsafe once 37 / (3 + s) <= 10, s >= 0.7.
    Astern: always safe."""
    cfg = SafeSpeedCfg(directions=360, speeds=101, v_max=5.0, horizon=10.0, ego_radius=3.0, margin=0.0)
    p, v = at_rest()
    ss = safe_speeds(cfg, p, v, traffic=traffic([(50.0, 0.0, math.pi, 3.0, 20.0, 5.0)]))
    step = cfg.v_max / (cfg.speeds - 1)
    assert float(ss.lo[0, 0]) == 0.0
    assert 0.7 - step <= float(ss.hi[0, 0]) <= 0.7 + 1e-9, float(ss.hi[0, 0])
    assert bool(ss.safe[0, direction(ss, 180)].all())


def test_overtaking_boat_behind_forces_a_minimum_speed():
    """Boat 20 x 5 m centred 20 m astern at 4 m/s, same course. Gap 20 - 10 - 3 = 7 m: standing still it hits in
    1.75 s (unsafe). Ahead at s it closes at 4 - s: safe once 7 / (4 - s) > 10, i.e. s > 3.3."""
    cfg = SafeSpeedCfg(directions=360, speeds=101, v_max=5.0, horizon=10.0, ego_radius=3.0, margin=0.0)
    p, v = at_rest()
    ss = safe_speeds(cfg, p, v, traffic=traffic([(-20.0, 0.0, 0.0, 4.0, 20.0, 5.0)]))
    step = cfg.v_max / (cfg.speeds - 1)
    assert not bool(ss.safe[0, :, 0].any())                # standing still is unsafe in every direction
    lo, hi = float(ss.lo[0, 0]), float(ss.hi[0, 0])
    assert 3.3 <= lo <= 3.3 + step + 1e-9 and hi == cfg.v_max, (lo, hi)


def test_long_wall_is_a_wall_not_a_circle():
    """Wall along y at x = 15 (capsule, half-thickness 0.25) from y = -50 to 50. Straight at it: unsafe from
    (15 - 0.25 - 3) / 10 = 1.175 m/s. Along it (90 deg): safe at every speed. 60 deg towards it: hits at
    11.75 / cos(60) = 23.5 m, from 2.35 m/s. A circle at one end (TransitPilot's approximation) would miss these."""
    cfg = SafeSpeedCfg(directions=360, speeds=201, v_max=5.0, horizon=10.0, ego_radius=3.0, margin=0.0)
    p, v = at_rest()
    ss = safe_speeds(cfg, p, v, objects=world([capsule(15.0, -50.0, 15.0, 50.0, 0.25)]))
    step = cfg.v_max / (cfg.speeds - 1)
    assert 1.175 - step <= float(ss.hi[0, 0]) <= 1.175 + 1e-9
    assert 2.35 - step <= float(ss.hi[0, direction(ss, 60)]) <= 2.35 + 1e-9
    assert bool(ss.safe[0, direction(ss, 90)].all())


def test_body_frame_turns_with_the_ego():
    cfg_w = SafeSpeedCfg(directions=72, speeds=11, ego_radius=3.0, margin=0.0)
    cfg_b = SafeSpeedCfg(directions=72, speeds=11, ego_radius=3.0, margin=0.0, frame="body")
    p, v = at_rest()
    obj = world([circle(20.0, 0.0, 1.0)])
    heading = torch.tensor([math.radians(90.0)], dtype=DT)           # bow to +y: the pillar is 90 deg to starboard
    w = safe_speeds(cfg_w, p, v, objects=obj)
    b = safe_speeds(cfg_b, p, v, ego_heading=heading, objects=obj)
    assert torch.equal(b.safe[0], torch.roll(w.safe[0], -18, 0))     # body direction -90 deg = world 0 deg


def test_brute_force_agrees_on_random_scenes():
    """Every cell against a time-stepped check with the collision code's own signed distance (WorldObjects),
    shapes moving. Cells may differ only where the true closest distance is within 2 cm of the grown radius."""
    gen = torch.Generator().manual_seed(3)
    n, D, K, T = 6, 24, 9, 8.0
    cfg = SafeSpeedCfg(directions=D, speeds=K, v_max=4.0, horizon=T, ego_radius=2.5, margin=0.3)
    grow = cfg.ego_radius + cfg.margin
    objs = WorldObjects(n, 3, dtype=DT)
    tr = Traffic(n, max_vessels=2, dtype=DT)
    rnd = lambda lo, hi: float(lo + (hi - lo) * torch.rand(1, generator=gen, dtype=DT))
    for w in range(n):
        objs.set(w, [circle(rnd(-25, 25), rnd(-25, 25), rnd(0.5, 2.0)),
                     capsule(rnd(-25, 25), rnd(-25, 25), rnd(-25, 25), rnd(-25, 25), rnd(0.2, 1.0)),
                     box(rnd(-25, 25), rnd(-25, 25), rnd(1, 6), rnd(1, 3), yaw=rnd(-3, 3))])
        for k in range(2):
            tr.set_steady(w, k, rnd(-35, 35), rnd(-35, 35), rnd(-3.1, 3.1), rnd(0.5, 4.0), length=rnd(8, 20), beam=rnd(3, 5))
    pos = (torch.rand(n, 2, generator=gen, dtype=DT) - 0.5) * 6
    vel = (torch.rand(n, 2, generator=gen, dtype=DT) - 0.5) * 2
    ss = safe_speeds(cfg, pos, vel, objects=objs, traffic=tr)

    ts = torch.linspace(0.0, T, 1601, dtype=DT)
    v = torch.stack([torch.cos(ss.angles), torch.sin(ss.angles)], -1)[:, :, None, :] * ss.speeds[None, None, :, None]
    closest = torch.full((n, D, K), float("inf"), dtype=DT)
    for t in ts:
        p = pos[:, None, None, :] + v * t                                                   # [n, D, K, 2]
        pts = p.reshape(n, D * K, 2)
        d_obj = objs.signed_distance(pts)[0]
        moved = Traffic(n, max_vessels=2, dtype=DT)
        moved.pos, moved.heading, moved.speed = tr.pos + tr.velocity() * t, tr.heading, tr.speed
        moved.half_length, moved.half_beam, moved.active = tr.half_length, tr.half_beam, tr.active
        d_tr = moved.objects().signed_distance(pts)[0]
        closest = torch.minimum(closest, torch.minimum(d_obj, d_tr).reshape(n, D, K))
    brute = closest <= grow
    differ = brute != ss.contact
    assert bool(((closest[differ] - grow).abs() < 0.02).all()), (int(differ.sum()), closest[differ] - grow)
    assert 0.1 < float(ss.contact.double().mean()) < 0.9                  # the scenes are not trivial


def test_reachability_delays_and_limits():
    """With accel 0.5 m/s^2 from rest, 5 m/s takes 10 s: beyond a 6 s horizon, unreachable; 3 m/s (6 s) is
    reachable (2.5 m/s, 5 s: tested off the 6 s boundary). A huge accel gives the instant grid. Drifting at 2 m/s towards a pillar whose grown edge is 3.5 m
    ahead: stopping takes 4 s and carries the boat 2^2 / (2 x 0.5) = 4 m on, into it, so every astern velocity
    (which passes through that stop) is unsafe, though instantly reversing would be safe."""
    cfg = SafeSpeedCfg(directions=36, speeds=11, v_max=5.0, horizon=6.0, ego_radius=3.0, margin=0.0)
    p, v = at_rest()
    far = world([circle(20.0, 0.0, 1.0)])
    instant = safe_speeds(cfg, p, v, objects=far)
    fast = safe_speeds(SafeSpeedCfg(**{**cfg.__dict__, "accel": 1e9}), p, v, objects=far)
    assert torch.equal(instant.safe, fast.safe)
    slow = safe_speeds(SafeSpeedCfg(**{**cfg.__dict__, "accel": 0.5}), p, v, objects=far)
    assert not bool(slow.reachable[0, :, -1].any()) and bool(slow.reachable[0, :, :6].all())   # 2.5 m/s in 5 s: yes
    near = world([circle(7.5, 0.0, 1.0)])                                                    # grown edge 3.5 m ahead
    drifting = torch.tensor([[2.0, 0.0]], dtype=DT)
    d_inst = safe_speeds(cfg, p, drifting, objects=near)
    d_slow = safe_speeds(SafeSpeedCfg(**{**cfg.__dict__, "accel": 0.5, "pieces": 8}), p, drifting, objects=near)
    away = direction(d_inst, 180)
    assert bool(d_inst.safe[0, away].all())
    assert not bool(d_slow.safe[0, away].any())
    far_ok = safe_speeds(SafeSpeedCfg(**{**cfg.__dict__, "accel": 0.5, "pieces": 8}), p, drifting,
                         objects=world([circle(9.0, 0.0, 1.0)]))                            # edge 5 m: stops short
    assert bool(far_ok.safe[0, away, 0])


def test_reachability_path_matches_brute_force():
    """The curved transition path, against stepping the constant-acceleration motion finely (static and moving shapes)."""
    gen = torch.Generator().manual_seed(5)
    n, D, K, T, A = 4, 16, 7, 6.0, 0.6
    cfg = SafeSpeedCfg(directions=D, speeds=K, v_max=3.0, horizon=T, ego_radius=2.5, margin=0.0, accel=A, pieces=16)
    objs = WorldObjects(n, 2, dtype=DT)
    tr = Traffic(n, max_vessels=1, dtype=DT)
    rnd = lambda lo, hi: float(lo + (hi - lo) * torch.rand(1, generator=gen, dtype=DT))
    for w in range(n):
        objs.set(w, [circle(rnd(-12, 12), rnd(-12, 12), rnd(0.5, 2.0)),
                     box(rnd(-12, 12), rnd(-12, 12), rnd(1, 4), rnd(1, 2), yaw=rnd(-3, 3))])
        tr.set_steady(w, 0, rnd(-25, 25), rnd(-25, 25), rnd(-3.1, 3.1), rnd(0.5, 3.0), length=12.0, beam=4.0)
    pos = torch.zeros(n, 2, dtype=DT)
    vel = (torch.rand(n, 2, generator=gen, dtype=DT) - 0.5) * 4
    ss = safe_speeds(cfg, pos, vel, objects=objs, traffic=tr)
    target = torch.stack([torch.cos(ss.angles), torch.sin(ss.angles)], -1)[:, :, None, :] * ss.speeds[None, None, :, None]
    td = (target - vel[:, None, None, :]).norm(dim=-1) / A
    acc = (target - vel[:, None, None, :]) / td.clamp_min(1e-9)[..., None]
    closest = torch.full((n, D, K), float("inf"), dtype=DT)
    for t in torch.linspace(0.0, T, 1201, dtype=DT):
        tt = torch.minimum(td, t)[..., None]
        p = pos[:, None, None, :] + vel[:, None, None, :] * tt + 0.5 * acc * tt * tt + target * (t - tt)
        pts = p.reshape(n, D * K, 2)
        moved = Traffic(n, max_vessels=1, dtype=DT)
        moved.pos, moved.heading, moved.speed = tr.pos + tr.velocity() * t, tr.heading, tr.speed
        moved.half_length, moved.half_beam, moved.active = tr.half_length, tr.half_beam, tr.active
        d = torch.minimum(objs.signed_distance(pts)[0], moved.objects().signed_distance(pts)[0])
        closest = torch.minimum(closest, d.reshape(n, D, K))
    brute = (closest <= cfg.ego_radius) & ss.reachable
    differ = brute != (ss.contact & ss.reachable)
    # 16 straight pieces cut the curve's corners by at most |acc| (td / 16)^2 / 8 (<= ~0.1 m here)
    assert bool(((closest[differ] - cfg.ego_radius).abs() < 0.1).all()), (int(differ.sum()), closest[differ])


def test_wave_drift_towards_an_obstacle_lowers_the_safe_speed():
    cfg = SafeSpeedCfg(directions=36, speeds=101, v_max=5.0, horizon=10.0, ego_radius=3.0, margin=0.0)
    p, v = at_rest()
    obj = world([circle(20.0, 0.0, 1.0)])
    calm = safe_speeds(cfg, p, v, objects=obj)
    pushed = safe_speeds(cfg, p, v, objects=obj, drift=torch.tensor([[3.0, 0.0]], dtype=DT))   # 3 m towards it
    assert float(pushed.hi[0, 0]) < float(calm.hi[0, 0])
    assert abs((float(calm.hi[0, 0]) - float(pushed.hi[0, 0])) - 0.3) <= 0.05 + 1e-9           # 3 m / 10 s


def test_bounds_and_penalty():
    speeds = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=DT)
    safe = torch.tensor([[[False, True, True, False], [True, True, True, True], [False] * 4]])
    lo, hi = bounds(safe, speeds)
    assert lo[0, 0] == 1.0 and hi[0, 0] == 2.0 and lo[0, 1] == 0.0 and hi[0, 1] == 3.0
    assert torch.isnan(lo[0, 2]) and torch.isnan(hi[0, 2])
    cfg = SafeSpeedCfg(directions=360, speeds=101, v_max=5.0, horizon=10.0, ego_radius=3.0, margin=0.0)
    p, v = at_rest()
    ss = safe_speeds(cfg, p, v, traffic=traffic([(50.0, 0.0, math.pi, 3.0, 20.0, 5.0)]))   # ahead: safe up to 0.7
    pen = lambda vx, vy: float(vo_penalty(ss, torch.tensor([[vx, vy]], dtype=DT))[0])
    assert pen(0.5, 0.0) == 0.0                              # inside the range
    assert abs(pen(2.0, 0.0) - (0.7 - 2.0)) < 0.06           # 1.3 m/s too fast towards the boat
    assert pen(-3.0, 0.0) == 0.0                             # astern: safe at any speed
