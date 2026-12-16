"""Consistency audit of the corridor world (10 Dec): the sensor, the collision check, the safe-speed map and the
layout must agree, so nothing the boat can hit is invisible to it and nothing the map calls safe is a collision.
(Until 10 Dec the 1.4 m level lidar passed over every buoy even in calm water: no test checked sensor vs world.)

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_corridor_consistency.py -q
"""

import math
import re
from pathlib import Path

import torch

from usv_core import (BodyState, CorridorCfg, CorridorTrafficCfg, FlatWater, LidarCfg, SafeSpeedCfg, SeaLidar,
                      SineWaveField, Traffic, WorldObjects, build_corridor, corridor_ends, corridor_slots,
                      footprint_outline, place_corridor_traffic, safe_speeds, sea_state)
from usv_core.lidar import NONE, OBJECT, VESSEL, WATER

KW = {"dtype": torch.float64}
CFG_SRC = (Path(__file__).resolve().parents[2] / "usv_lab" / "usv_lab" / "tasks" / "corridor_cfg.py").read_text()
LIDAR_HEIGHT = float(re.search(r"^LIDAR_HEIGHT = ([0-9.]+)", CFG_SRC, re.M).group(1))
COM_BELOW = float(re.search(r"^COM_BELOW_WATER = ([0-9.]+)", CFG_SRC, re.M).group(1))
LIDAR = LidarCfg(channels=1, vertical_fov=(0.0, 0.0), horizontal_res=9.0, max_range=60.0,
                 mount=(0.0, 0.0, LIDAR_HEIGHT + COM_BELOW), level=True)
TRAFFIC_DECK = 1.5                                            # usv_env_cfg.TRAFFIC freeboard (traffic boxes' top)


def scene(n=48, seed=0, traffic=True):
    g = torch.Generator().manual_seed(seed)
    cfg = CorridorCfg(intrusions=(2, 5))
    psi = (torch.rand(n, generator=g, **KW) * 2 - 1) * math.pi
    u = torch.stack([torch.cos(psi), torch.sin(psi)], -1)
    origin = -7.5 * u
    objs = WorldObjects(n, corridor_slots(cfg), **KW)
    build_corridor(cfg, objs, torch.arange(n), origin, psi, g)
    start, goal = corridor_ends(cfg, origin, psi, inset=7.5)
    tr = Traffic(n, max_vessels=6, max_waypoints=8, **KW)
    if traffic:
        place_corridor_traffic(cfg, CorridorTrafficCfg(count=(2, 6), length=12.0, beam=4.0, deck=TRAFFIC_DECK), tr,
                               torch.arange(n), origin, psi, start, psi, footprint_outline(6.1, 2.72).double(), g,
                               objects=objs)
    return cfg, objs, tr, start, goal, psi, u


def at_rest(pos_xy, psi):
    n = pos_xy.shape[0]
    z = torch.zeros(n, **KW)
    pos = torch.cat([pos_xy, torch.full((n, 1), -COM_BELOW, **KW)], -1)
    return BodyState(pos=pos, quat=torch.stack([z, z, torch.sin(psi / 2), torch.cos(psi / 2)], -1),
                     lin_vel=torch.zeros(n, 3, **KW), ang_vel=torch.zeros(n, 3, **KW))


def tall(objs):
    t = WorldObjects(objs.active.shape[0], objs.active.shape[1], **KW)
    for name in ("kind", "a", "b", "radius", "yaw", "active"):
        setattr(t, name, getattr(objs, name).clone())
    t.top = torch.full_like(objs.top, 1e6)
    return t


def test_every_obstacle_kind_and_traffic_rises_above_the_lidar():
    c = CorridorCfg()
    tops = {"wall": c.wall_top, "moored/jetty": c.moored_top, "pile": c.pile_top, "buoy": c.buoy_top,
            "traffic deck": TRAFFIC_DECK}
    low = {k: v for k, v in tops.items() if v <= LIDAR_HEIGHT + 0.1}
    assert not low, f"level lidar at {LIDAR_HEIGHT} m passes over {low}"


def test_lidar_sees_every_obstacle_in_calm_water():
    """Every beam that meets an obstacle in 2D (heights ignored) gets an object return at that range."""
    n = 48
    _, objs, _, start, _, psi, u = scene(n, traffic=False)
    lid = SeaLidar(LIDAR, **KW)
    for d in (10.0, 60.0, 120.0):                              # along the channel
        st = at_rest(start + d * u, psi)
        real = lid.scan(st, FlatWater(n, **KW), 0.0, objects=objs)
        truth = lid.scan(st, FlatWater(n, **KW), 0.0, objects=tall(objs))
        has = torch.isfinite(truth.ranges) & (truth.ranges < LIDAR.max_range)
        seen = (real.source == OBJECT) & ((real.ranges - truth.ranges).abs() < 0.05)
        assert bool(seen[has].all()), f"{int((has & ~seen).sum())} of {int(has.sum())} obstacle beams missed at {d} m"


def test_lidar_sees_traffic_in_calm_water():
    from usv_core.world import VesselBoxes
    n = 48
    _, objs, tr, start, _, psi, u = scene(n)
    lid = SeaLidar(LIDAR, **KW)
    st = at_rest(start + 30.0 * u, psi)
    on = tr.active
    w = torch.arange(n)[:, None].expand_as(on)[on]
    pos3 = torch.cat([tr.pos[on], torch.zeros(int(on.sum()), 1, **KW)], -1)
    yaw = tr.heading[on]
    zq = torch.zeros_like(yaw)
    quat = torch.stack([zq, zq, torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)
    boxes, _ = VesselBoxes.build(n, w, pos3, quat, tr.half_length[on], tr.half_beam[on], TRAFFIC_DECK)
    real = lid.scan(st, FlatWater(n, **KW), 0.0, vessels=boxes)
    tall_boxes, _ = VesselBoxes.build(n, w, pos3, quat, tr.half_length[on], tr.half_beam[on], 1e6)
    truth = lid.scan(st, FlatWater(n, **KW), 0.0, vessels=tall_boxes)
    has = torch.isfinite(truth.ranges) & (truth.ranges < LIDAR.max_range)
    assert int(has.sum()) > 20
    seen = (real.source == VESSEL) & ((real.ranges - truth.ranges).abs() < 0.05)
    assert bool(seen[has].all())


def test_a_lidar_under_a_wave_reports_blocked_not_clear():
    """With the mount at 0.6 m a crest can cover the lidar (SS4-5): every beam then reads water at 0 m, never 'clear'."""
    n = 256
    sea = SineWaveField(sea_state(5, period="wind"), n, seed=1, **KW)
    lid = SeaLidar(LIDAR, **KW)
    st = at_rest(torch.zeros(n, 2, **KW), torch.zeros(n, **KW))
    eta = sea.height(torch.zeros(n, 1, 2, **KW), 10.0)[:, 0]
    under = eta > LIDAR_HEIGHT
    assert bool(under.any())
    sc = lid.scan(st, sea, 10.0)
    assert bool((sc.source[under] == WATER).all()) and float(sc.ranges[under].max()) == 0.0
    assert not bool((sc.source[under] == NONE).any())


def test_safe_speed_map_never_calls_a_colliding_velocity_safe():
    """Straight-line check of the map (no acceleration limit) against the collision test the env uses: a velocity the
    map marks safe never brings the hull's footprint into an obstacle within the horizon."""
    n = 24
    _, objs, _, start, _, psi, u = scene(n, traffic=False)
    pos = start + 40.0 * u
    lab = SafeSpeedCfg(directions=36, speeds=7, v_max=3.6, horizon=15.0, margin=0.0, frame="world",
                       ego_radius=0.5 * math.hypot(6.10, 2.72))
    ss = safe_speeds(lab, pos, torch.zeros(n, 2, **KW), psi, objects=objs)
    outline = footprint_outline(6.10, 2.72, n=12, style="ellipse").double()
    times = torch.linspace(0.0, lab.horizon, 61, **KW)
    for d in range(lab.directions):
        for k in range(1, lab.speeds):
            ok = ss.safe[:, d, k]
            if not bool(ok.any()):
                continue
            ang = ss.angles[:, d]
            v = ss.speeds[k] * torch.stack([torch.cos(ang), torch.sin(ang)], -1)
            for t in times:
                p = pos + v * t
                st = at_rest(p, ang)
                gap = objs.clearance(st.pos, st.quat, outline)[0]
                assert not bool((ok & (gap < 0)).any()), (d, k, float(t))


def test_start_and_goal_are_clear_of_every_obstacle():
    n = 64
    _, objs, _, start, goal, psi, u = scene(n, traffic=False)
    outline = footprint_outline(6.10, 2.72).double()
    for p in (start, goal):
        gap = objs.clearance(at_rest(p, psi).pos, at_rest(p, psi).quat, outline)[0]
        assert bool((gap > 1.0).all()), float(gap.min())
