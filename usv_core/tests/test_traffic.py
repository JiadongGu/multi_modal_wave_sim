"""Scripted traffic: courses, waypoint paths, encounters on demand, CPA/TCPA, riding the waves, lidar and clearance."""

import math
import time

import pytest
import torch

from usv_core import (BodyState, FlatWater, Fleet, LidarCfg, SeaCfg, SeaLidar, SineWaveField, Traffic, VesselGroup,
                      body_to_world, encounter, footprint_outline, quat_from_euler)
from usv_core.model import ZeroModel


def test_steady_course_moves_exactly_speed_times_time():
    tr = Traffic(1, 2)
    tr.set_steady(0, 0, 10.0, -5.0, heading=math.radians(30), speed=4.0)
    for _ in range(100):
        tr.step(0.1)                                                   # 10 s
    expect = torch.tensor([10.0 + 40 * math.cos(math.radians(30)), -5.0 + 40 * math.sin(math.radians(30))])
    assert torch.allclose(tr.pos[0, 0], expect, atol=1e-3)
    assert tr.heading[0, 0].item() == pytest.approx(math.radians(30))
    assert torch.equal(tr.pos[0, 1], torch.zeros(2))                  # inactive slot does not move


def test_waypoints_in_order_with_limited_turn_rate_and_looping():
    tr = Traffic(1, 1, max_waypoints=4)
    square = [(0.0, 0.0), (60.0, 0.0), (60.0, 60.0), (0.0, 60.0)]
    tr.set_waypoints(0, 0, square, speed=5.0, loop=True, turn_rate=0.3, arrive_radius=4.0)
    visited, last_heading, max_rate = [], tr.heading[0, 0].item(), 0.0
    for _ in range(1200):                                             # 120 s, about two and a half laps
        before = int(tr.next_wp[0, 0])
        tr.step(0.1)
        h = tr.heading[0, 0].item()
        max_rate = max(max_rate, abs(math.atan2(math.sin(h - last_heading), math.cos(h - last_heading))) / 0.1)
        last_heading = h
        if int(tr.next_wp[0, 0]) != before:
            visited.append(before)
    assert visited[:5] == [1, 2, 3, 0, 1]                              # in order, and wraps round
    assert max_rate <= 0.3 + 1e-4


def test_waypoint_path_without_loop_carries_on_straight_at_the_end():
    tr = Traffic(1, 1, max_waypoints=2)
    tr.set_waypoints(0, 0, [(0.0, 0.0), (20.0, 0.0)], speed=2.0)
    for _ in range(200):
        tr.step(0.1)
    assert tr.mode[0, 0].item() == 0 and tr.pos[0, 0, 0] > 20.0     # STEADY on its last heading


@pytest.mark.parametrize("kind,speed", [("head_on", 5.0), ("crossing_starboard", 4.0), ("crossing_port", 4.0),
                                        ("overtaking", 1.0)])
def test_encounters_meet_at_the_requested_distance_and_time(kind, speed):
    ego_pos, ego_heading, ego_speed = torch.tensor([[3.0, -2.0]]), torch.tensor([0.4]), torch.tensor([3.0])
    start, heading = encounter(kind, ego_pos, ego_heading, ego_speed, t_meet=torch.tensor([30.0]),
                               cpa=torch.tensor([15.0]), speed=torch.tensor([speed]))
    tr = Traffic(1, 1)
    tr.set_steady(0, 0, *start[0].tolist(), heading=heading[0].item(), speed=speed)
    ego_vel = ego_speed[:, None] * torch.stack([torch.cos(ego_heading), torch.sin(ego_heading)], -1)
    dcpa, tcpa = tr.cpa(ego_pos, ego_vel)
    assert dcpa.item() == pytest.approx(15.0, abs=1e-3) and tcpa.item() == pytest.approx(30.0, abs=1e-3)
    if kind == "crossing_starboard":                                  # starts on the ego's right (negative body y)
        rel = start[0] - ego_pos[0]
        assert (-math.sin(0.4) * rel[0] + math.cos(0.4) * rel[1]) < 0
    with pytest.raises(ValueError):
        encounter("overtaking", ego_pos, ego_heading, ego_speed, torch.tensor([10.0]), torch.tensor([5.0]), ego_speed)


def test_cpa_hand_example_and_vessels_already_past():
    tr = Traffic(1, 2)
    tr.set_steady(0, 0, 100.0, 10.0, heading=math.pi, speed=5.0)      # coming straight back, 10 m to port
    tr.set_steady(0, 1, -50.0, 0.0, heading=math.pi, speed=5.0)       # behind and moving away
    dcpa, tcpa = tr.cpa(torch.zeros(1, 2), torch.tensor([[5.0, 0.0]]))
    assert dcpa[0, 0].item() == pytest.approx(10.0) and tcpa[0, 0].item() == pytest.approx(10.0)   # closing at 10 m/s
    assert tcpa[0, 1].item() == 0.0 and dcpa[0, 1].item() == pytest.approx(50.0)                   # already past


def test_riding_the_waves():
    tr = Traffic(2, 1)
    tr.set_steady(0, 0, 0.0, 0.0, 0.0, 0.0, length=20.0, beam=6.0, ride=True)
    tr.set_steady(1, 0, 0.0, 0.0, 0.0, 0.0, length=20.0, beam=6.0, ride=True)
    pos, quat = tr.pose(FlatWater(2), 0.0)
    assert torch.count_nonzero(pos[..., 2]) == 0 and torch.allclose(quat[..., 3].abs(), torch.ones(2, 1))

    class BowCrest:                                                    # surface 1 m up under the bow (x > 0), level elsewhere
        def height(self, xy, t):
            return (xy[..., 0] > 5.0).float()

    pos, quat = tr.pose(BowCrest(), 0.0)
    assert pos[0, 0, 2].item() == pytest.approx(0.25)                 # mean of bow 1, stern 0, port 0, starboard 0
    bow = body_to_world(quat[:, 0], torch.tensor([[1.0, 0.0, 0.0]]).expand(2, 3))
    assert (bow[:, 2] > 0).all()                                       # bow pitched up


def test_quat_from_euler_round_trip_on_axes():
    q = quat_from_euler(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([math.pi / 2]))
    x = body_to_world(q, torch.tensor([[1.0, 0.0, 0.0]]))
    assert torch.allclose(x, torch.tensor([[0.0, 1.0, 0.0]]), atol=1e-6)


def test_each_world_keeps_its_traffic_and_clear_removes_it():
    tr = Traffic(3, 2)
    tr.set_steady(0, 0, 5.0, 0.0, 0.0, 1.0)
    tr.set_steady(2, 1, -5.0, 0.0, 0.0, 1.0, asset="ferry")
    assert tr.active.sum(-1).tolist() == [1, 0, 1]
    tr.clear([2])
    assert tr.active.sum(-1).tolist() == [1, 0, 0] and tr.asset[2] == ["", ""]


def test_ego_lidar_sees_moving_traffic_and_clearance_tracks_it():
    tr = Traffic(1, 1)
    tr.set_steady(0, 0, 40.0, 30.0, heading=-math.pi / 2, speed=3.0, length=20.0, beam=6.0, deck=3.0)
    for _ in range(100):                                               # 10 s: now centred at (40, 0), crossing ahead
        tr.step(0.1)
    ego = BodyState(pos=torch.zeros(1, 3), quat=torch.tensor([[0.0, 0.0, 0.0, 1.0]]), lin_vel=torch.zeros(1, 3),
                    ang_vel=torch.zeros(1, 3))
    lid = SeaLidar(LidarCfg(channels=1, vertical_fov=(0.0, 0.0), horizontal_res=90.0, mount=(0.0, 0.0, 1.5)))
    r = lid.scan(ego, FlatWater(1), 0.0, vessels=tr.boxes()).ranges[0]
    assert r[0].item() == pytest.approx(37.0, abs=1e-3)               # its side (beam 6 m) faces the ego: 40 - 3
    gap = tr.objects().clearance(ego.pos, ego.quat, footprint_outline(6.0, 2.0))[0]
    assert gap.item() == pytest.approx(37.0 - 3.0, abs=1e-3)          # minus the ego's own half length


def test_treadmill_does_not_move_traffic_in_the_sea():
    tr = Traffic(1, 1)
    tr.set_steady(0, 0, 50.0, 0.0, 0.0, 0.0)
    fleet = Fleet(1, [VesselGroup.per_world("ego", 1, 1, ZeroModel())])
    before = tr.pos.clone()
    fleet.apply_shift(torch.tensor([[12.0, 0.0, 0.0]]))
    assert torch.equal(tr.pos, before)
    plot = tr.pos[0, 0] - fleet.world_offset[0, :2]                    # where the scene would draw it
    assert torch.allclose(plot, torch.tensor([38.0, 0.0]))


def test_speed_4096_worlds_8_vessels():
    tr = Traffic(4096, 8, max_waypoints=4)
    tr.active[:] = True
    tr.ride[:] = True
    tr.speed[:] = 5.0
    tr.mode[:, ::2] = 1
    tr.n_waypoints[:] = 4
    tr.waypoints = torch.randn(4096, 8, 4, 2) * 100
    sea = SineWaveField(SeaCfg(hs=(1.0, 2.0)), 4096, seed=0)
    t0 = time.perf_counter()
    tr.step(1 / 30)
    pos, quat = tr.pose(sea, 1.0)
    dcpa, tcpa = tr.cpa(torch.zeros(4096, 2), torch.zeros(4096, 2))
    dt = time.perf_counter() - t0
    assert torch.isfinite(pos).all() and torch.isfinite(dcpa).all()
    print(f"traffic step + wave riding + CPA, 4,096 worlds x 8 vessels: {dt * 1e3:.1f} ms on CPU")


def test_set_steady_rows_matches_set_steady_and_meets_encounters():
    """The vectorised reset path: many worlds in one call give the same table as the per-world loop, and encounters
    built with it pass the ego at the requested distance and time."""
    from usv_core import VesselBoxes
    n = 6
    a, b = Traffic(n, 3), Traffic(n, 3)
    pos = torch.randn(n, 2) * 30
    hd, sp = torch.rand(n) * 6 - 3, torch.rand(n) * 3 + 1
    for w in range(n):
        a.set_steady(w, 1, float(pos[w, 0]), float(pos[w, 1]), float(hd[w]), float(sp[w]), length=12.0, beam=4.0,
                     deck=1.5, ride=True)
    b.set_steady_rows(torch.arange(n), 1, pos, hd, sp, length=12.0, beam=4.0, deck=1.5, ride=True)
    for f in ("pos", "heading", "speed", "half_length", "half_beam", "deck", "ride", "active", "mode"):
        assert torch.allclose(getattr(a, f).float(), getattr(b, f).float()), f

    ego_pos, ego_hd, ego_sp = torch.zeros(n, 2), torch.rand(n) * 6 - 3, torch.full((n,), 1.5)
    t_meet, cpa = torch.full((n,), 20.0), torch.linspace(0.0, 10.0, n)
    start, heading = encounter("crossing_starboard", ego_pos, ego_hd, ego_sp, t_meet, cpa, torch.full((n,), 4.0))
    tr = Traffic(n, 2)
    tr.set_steady_rows(torch.arange(n), 0, start, heading, 4.0)
    ego_vel = ego_sp[:, None] * torch.stack([torch.cos(ego_hd), torch.sin(ego_hd)], -1)
    d, t = tr.cpa(ego_pos, ego_vel)
    assert torch.allclose(d[:, 0], cpa, atol=1e-3) and torch.allclose(t[:, 0], t_meet, atol=1e-3)
    assert not bool(tr.active[:, 1].any())                              # the other slot untouched

    joined = VesselBoxes.cat(tr.boxes(), b.boxes())                     # [n, 2] + [n, 3]
    assert joined.active.shape == (n, 5)
    assert torch.equal(joined.centre[:, :2], tr.boxes().centre) and torch.equal(joined.centre[:, 2:], b.boxes().centre)


def test_course_conflicts_with_obstacles_and_other_boats():
    from usv_core import course_conflicts
    start = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    vel = torch.tensor([[4.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
    obst = (torch.tensor([[[60.0, 3.0]], [[60.0, 15.0]], [[60.0, 3.0]]]), torch.tensor([[2.0], [2.0], [2.0]]),
            torch.ones(3, 1, dtype=torch.bool))
    hit = course_conflicts(start, vel, 30.0, 6.0, obstacles=obst)
    assert hit.tolist() == [True, False, False]                 # 3 m off the course: hit; 15 m off, or sailing away: clear
    beyond = course_conflicts(start[:1], vel[:1], 10.0, 6.0, obstacles=tuple(o[:1] for o in obst))
    assert not bool(beyond[0])                                  # only 40 m sailed in 10 s: never reaches it
    other = (torch.tensor([[[40.0, -40.0]], [[40.0, 40.0]], [[0.0, 0.0]]]), torch.tensor([[[0.0, 4.0]], [[0.0, 4.0]], [[0.0, 0.0]]]),
             torch.tensor([[6.0], [6.0], [6.0]]), torch.tensor([[True], [True], [False]]))
    hit = course_conflicts(start, vel, 30.0, 6.0, others=other)
    assert hit.tolist() == [True, False, False]                 # crossing paths at the same time; apart; inactive


def test_waypoints_rows_matches_the_one_world_version():
    """set_waypoints_rows (batched, for resets) gives the same boats and the same paths as set_waypoints per world."""
    import torch as _t
    from usv_core import Traffic
    pts = [[(0.0, 0.0), (40.0, 5.0), (40.0, -20.0)], [(10.0, 10.0), (-30.0, 10.0), (-30.0, 40.0)]]
    a, b = Traffic(2, max_vessels=2, dtype=_t.float64), Traffic(2, max_vessels=2, dtype=_t.float64)
    for w in range(2):
        a.set_waypoints(w, 1, pts[w], speed=3.0 + w, loop=True, turn_rate=0.3, length=12.0, beam=4.0)
    b.set_waypoints_rows(_t.arange(2), 1, _t.tensor(pts, dtype=_t.float64), 3, speed=_t.tensor([3.0, 4.0]), loop=True,
                         turn_rate=0.3, length=12.0, beam=4.0)
    for name in ("pos", "heading", "speed", "next_wp", "n_waypoints", "mode", "loop", "half_length", "half_beam", "active"):
        assert _t.equal(getattr(a, name), getattr(b, name)), name
    for _ in range(600):                                                   # 60 s, through the loop
        a.step(0.1)
        b.step(0.1)
    assert _t.allclose(a.pos, b.pos) and _t.equal(a.next_wp, b.next_wp)
    # a start part-way along the path, heading for waypoint 2
    c = Traffic(1, max_vessels=1, dtype=_t.float64)
    c.set_waypoints_rows([0], 0, _t.tensor([pts[0]], dtype=_t.float64), 3, speed=2.0, start=_t.tensor([[40.0, 0.0]]),
                         next_wp=_t.tensor([2]))
    assert abs(float(c.heading[0, 0]) + math.pi / 2) < 1e-12 and int(c.next_wp[0, 0]) == 2
