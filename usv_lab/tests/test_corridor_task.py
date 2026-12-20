"""Usv-Corridor-v0 on the Mac with stand-in envs: the reward order in a real channel (walls and clutter from
usv_core.corridor, T2's reward terms and weights), and the corridor terms (reset, curriculum, observations).

    PYTHONPATH=usv_core python3 -m pytest usv_lab/tests/test_corridor_task.py -q
"""

import importlib
import math
import sys
import types
from pathlib import Path

import torch

from usv_core import (BodyState, CorridorCfg, CorridorTrafficCfg, Traffic, WorldObjects, build_corridor, circle,
                      corridor_slots, footprint_outline)

MDP = Path(__file__).resolve().parents[1] / "usv_lab" / "mdp"
if "mdp_under_test" not in sys.modules:
    pkg = types.ModuleType("mdp_under_test")
    pkg.__path__ = [str(MDP)]
    sys.modules["mdp_under_test"] = pkg
tr = importlib.import_module("mdp_under_test.transit")
al = importlib.import_module("mdp_under_test.alongside")
co = importlib.import_module("mdp_under_test.corridor")

DT = 1 / 30
W = {"progress": 10.0, "time": -0.2, "near": -0.5, "reached": 300.0, "hit": -3000.0}     # corridor_cfg.CorridorRewardsCfg
OUTLINE = footprint_outline(6.10, 2.72)                                                  # the Wigley


def channel(extra=()):
    """One world's channel along +x from the origin (no random clutter), plus `extra` shapes in the clutter slots."""
    cfg = CorridorCfg(clutter=(0, 0))
    objs = WorldObjects(1, 2 + max(1, len(extra)))
    build_corridor(cfg, objs, torch.tensor([0]), torch.zeros(1, 2), torch.zeros(1))
    for k, s in enumerate(extra):
        objs.kind[0, 2 + k], objs.a[0, 2 + k], objs.radius[0, 2 + k] = 0, torch.tensor(s.a), s.radius
        objs.top[0, 2 + k], objs.active[0, 2 + k] = s.top, True
    return cfg, objs


class FakeEnv:
    def __init__(self, objs):
        self.num_envs, self.device, self.step_dt = 1, "cpu", DT
        self.pos, self.vel = torch.tensor([[7.5, 0.0, 0.0]]), torch.zeros(1, 3)
        self.quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        self.goal_xy, self.goal_prev_dist = torch.tensor([[192.5, 0.0]]), torch.tensor([185.0])
        self.goal_start, self.sailed = torch.tensor([[7.5, 0.0]]), torch.zeros(1)
        self.cfg = types.SimpleNamespace(transit=types.SimpleNamespace(reach_radius=5.0, near_miss=3.0))
        self.terms = {}
        self.termination_manager = types.SimpleNamespace(get_term=lambda n: self.terms.get(n, torch.zeros(1, dtype=torch.bool)))
        self.objects, self.traffic = objs, None

    def boat_state(self):
        return BodyState(pos=self.pos.clone(), quat=self.quat.clone(), lin_vel=self.vel.clone(), ang_vel=torch.zeros(1, 3))

    def obstacle_gap(self):
        s = self.boat_state()
        return self.objects.clearance(s.pos, s.quat, OUTLINE)[0]


def path_episode(points, speed, objs, seconds=100.0, goal=(192.5, 0.0)):
    """Sail a polyline at `speed`, heading along each leg; T2's reward terms, x weight x dt, like the reward manager."""
    env, total = FakeEnv(objs), 0.0
    env.goal_xy = torch.tensor([goal])
    env.goal_prev_dist = (env.goal_xy - torch.tensor([[7.5, 0.0]])).norm(dim=-1)
    pts = [torch.tensor(p, dtype=torch.float32) for p in points]
    leg, k = 0, 0
    pos = pts[0].clone()
    for k in range(int(seconds / DT)):
        if leg < len(pts) - 1 and speed > 0:
            d = pts[leg + 1] - pos
            step = speed * DT
            if d.norm() <= step:
                pos, leg = pts[leg + 1].clone(), leg + 1
            else:
                pos = pos + d / d.norm() * step
            yaw = math.atan2(float(d[1]), float(d[0]))
            env.quat = torch.tensor([[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]])
        env.pos[0, :2] = pos
        env.vel[0, :2] = 0.0
        gap = float(env.obstacle_gap()[0])
        hit = gap < 0
        reached = bool(tr.goal_reached(env)[0])
        env.terms = {"goal_reached": torch.tensor([reached]), "hit_obstacle": torch.tensor([hit])}
        r = (W["progress"] * tr.goal_progress(env) + W["time"] * tr.time_spent(env) + W["near"] * tr.near_miss(env)
             + W["reached"] * al.ended_by(env, "goal_reached") + W["hit"] * al.ended_by(env, "hit_obstacle"))
        total += r.item() * DT
        if reached or hit:
            return total, env, reached, hit
    return total, env, False, False


def test_corridor_reward_order():
    """drive the axis > pass 1.6 m off a buoy > hug a quay wall all the way > dawdle > wait > crash (pillar or wall)."""
    start, goal = (7.5, 0.0), (192.5, 0.0)
    _, clear = channel()
    _, buoy = channel([circle(100.0, 4.0, 1.0, top=1.0)])            # 4 - 1 - 1.36 = 1.6 m off the axis path
    _, pillar = channel([circle(60.0, 0.0, 1.0, top=3.0)])           # on the axis
    r = {}
    r["drive"], env, ok, _ = path_episode([start, goal], 3.0, clear)
    assert ok
    r["brush"], _, ok, _ = path_episode([start, goal], 3.0, buoy)
    assert ok
    hug = 30.0 - 1.36 - 2.0                                           # 2 m off the quay face
    r["wall_hug"], _, ok, _ = path_episode([start, (20.0, hug), (170.0, hug), goal], 3.0, clear)
    assert ok
    _, centre = channel([circle(100.0, 0.0, 1.0, top=1.0)])           # a fairway intrusion on the axis
    r["detour"], _, ok, _ = path_episode([start, (85.0, 4.0), (115.0, 4.0), goal], 3.0, centre)
    assert ok                                                        # passes 4 - 1 - 1.36 = 1.6 m off it
    r["straight_into_buoy"], _, _, hit = path_episode([start, goal], 3.0, centre)
    assert hit
    r["dawdle"], _, ok, _ = path_episode([start, goal], 0.8, clear)
    assert not ok                                                    # 80 m in 100 s: never arrives
    r["wait"], *_ = path_episode([start, goal], 0.0, clear)
    r["crash"], _, _, hit = path_episode([start, goal], 3.0, pillar)
    assert hit
    r["crash_wall"], _, _, hit = path_episode([start, (100.0, 40.0)], 3.0, clear)
    assert hit
    assert r["drive"] > r["brush"] > r["wall_hug"] > r["dawdle"] > r["wait"] > max(r["crash"], r["crash_wall"]), r
    assert r["drive"] > r["detour"] > r["wall_hug"] and r["wait"] > r["straight_into_buoy"], r


# ---------------------------------------------------------------- the corridor terms

def corridor_cfg(levels=()):
    return types.SimpleNamespace(channel=CorridorCfg(intrusions=(2, 5)),
                                 traffic=CorridorTrafficCfg(count=(2, 6), p_ferry=0.2, p_jog=0.3), start_inset=7.5,
                                 goal_inset=7.5, levels=levels, lidar_history=5)


class ResetEnv:
    """Enough of UsvManagerEnv for mdp.place_corridor: boats at their plot centres, heading `yaw`."""

    def __init__(self, n=24, yaw=None, levels=()):
        self.num_envs, self.device, self.sim_time = n, "cpu", 0.0
        self.cfg = types.SimpleNamespace(corridor=corridor_cfg(levels),
                                         traffic=types.SimpleNamespace(hull=types.SimpleNamespace(length=12.0, beam=4.0, freeboard=1.5)),
                                         lidar=types.SimpleNamespace(channels=1, max_range=60.0))
        yaw = torch.linspace(-3.0, 3.0, n) if yaw is None else yaw
        q = torch.stack([torch.zeros(n), torch.zeros(n), torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)
        origins = torch.arange(n, dtype=torch.float32)[:, None].repeat(1, 3) * 150.0
        self.scene = types.SimpleNamespace(env_origins=origins)
        self.boat = types.SimpleNamespace(data=types.SimpleNamespace(root_com_pos_w=types.SimpleNamespace(torch=origins.clone()),
                                                                     root_link_quat_w=types.SimpleNamespace(torch=q)),
                                          _ALL_INDICES=torch.arange(n))
        self.sea_offset = torch.zeros(n, 3)
        self.objects = WorldObjects(n, corridor_slots(self.cfg.corridor.channel))
        self.traffic = Traffic(n, max_vessels=6, max_waypoints=8)
        self._ego_outline = OUTLINE
        self.lidar_stack = torch.zeros(n, 5, 40)
        self.drawn = None

    def draw_traffic(self, ids, t):
        self.drawn = ids


def test_place_corridor_lays_out_channel_goal_and_fair_traffic():
    torch.manual_seed(0)                                              # 1 draw in 12 has under 2 boats a world on average
    env = ResetEnv()
    co.place_corridor(env, None)
    n = env.num_envs
    yaw = torch.linspace(-3.0, 3.0, n)
    u = torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
    start = torch.zeros(n, 2)                                         # plot centre, no treadmill offset yet
    assert torch.allclose(env.corridor_origin, start - 7.5 * u, atol=1e-5)
    assert torch.allclose(env.goal_xy, env.corridor_origin + (200.0 - 7.5) * u, atol=1e-4)
    assert torch.allclose(env.goal_prev_dist, torch.full((n,), 185.0), atol=1e-3)
    assert bool(env.objects.active[:, :2].all())                      # both quay walls
    assert bool(torch.isinf(env.lidar_stack).all()) and env.drawn is not None
    boats = env.traffic.active.sum(-1)
    assert int(boats.max()) <= 6 and float(boats.float().mean()) >= 2
    assert float(env.objects.clearance(torch.cat([start, torch.zeros(n, 1)], -1),
                                       env.boat.data.root_link_quat_w.torch, OUTLINE)[0].min()) > 0   # starts clear


def test_curriculum_levels_set_counts_and_move_on_outcomes():
    levels = ((0, 0, 0, 0, 0, 0, 0.0, 0.0, 40.0), (2, 2, 1, 1, 1, 1, 0.0, 0.0, 80.0), (4, 4, 3, 3, 2, 2, 0.5, 0.5, 400.0))
    env = ResetEnv(n=6, levels=levels)
    env.termination_manager = types.SimpleNamespace(get_term=lambda name: torch.zeros(6, dtype=torch.bool))
    assert float(co.corridor_levels(env, None)) == 0.0                # creates the levels
    env.corridor_level = torch.tensor([0, 0, 1, 1, 2, 2])
    co.place_corridor(env, None)
    clutter_slots = env.cfg.corridor.channel.clutter[1]
    assert env.objects.active[:, 2:2 + clutter_slots].sum(-1).tolist() == [0, 0, 2, 2, 4, 4]
    assert env.objects.active[:, 2 + clutter_slots:].sum(-1).tolist() == [0, 0, 1, 1, 2, 2]
    # goal distance per level; a level asking beyond the far end gets the far end (185 m)
    assert torch.allclose(env.goal_prev_dist, torch.tensor([40.0, 40.0, 80.0, 80.0, 185.0, 185.0]), atol=1e-3)
    assert bool((env.traffic.active.sum(-1) <= torch.tensor([0, 0, 1, 1, 3, 3])).all())
    reached = torch.tensor([True, False, True, False, True, False])
    hit = torch.tensor([False, False, False, True, False, True])
    terms = {"goal_reached": reached, "hit_obstacle": hit, "hit_traffic": torch.zeros(6, dtype=torch.bool)}
    env.termination_manager = types.SimpleNamespace(get_term=lambda name: terms[name])
    co.corridor_levels(env, None)
    assert env.corridor_level.tolist() == [1, 0, 2, 0, 2, 1]          # up on a clean arrival, down on a hit, capped


def test_observations_lidar_clutter_and_channel_pose():
    env = ResetEnv(n=2, yaw=torch.zeros(2))
    co.place_corridor(env, None)
    env.lidar_stack = torch.full((2, 5, 40), float("inf"))
    env.lidar_stack[:, -1, 0] = 30.0
    obs = co.lidar_stack(env)
    assert obs.shape == (2, 200) and float(obs[0, 160]) == 0.5 and float(obs[0, 0]) == 1.0
    # the boat 100 m up the channel, 10 m to port, turned 0.3 rad off the axis
    yaw = 0.3
    env.boat_state = lambda: BodyState(pos=torch.tensor([[92.5, 10.0, 0.0]] * 2),
                                       quat=torch.tensor([[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]] * 2),
                                       lin_vel=torch.zeros(2, 3), ang_vel=torch.zeros(2, 3))
    pose = co.channel_pose(env)
    assert torch.allclose(pose[0], torch.tensor([0.5, 1 / 3, math.sin(yaw), math.cos(yaw)]), atol=1e-5)
    env.boat = types.SimpleNamespace(data=types.SimpleNamespace(root_link_quat_w=types.SimpleNamespace(
        torch=torch.tensor([[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]] * 2))))
    clutter = co.nearest_clutter(env, k=6).reshape(2, 6, 3)
    active = env.objects.active[:, 2:].sum(-1)
    for w in range(2):                                                # nearest first; walls not included; padding after
        edges = clutter[w, : int(active[w]), 2]
        assert bool((edges[1:] >= edges[:-1]).all())
        assert bool((clutter[w, int(active[w]):] == torch.tensor([5.0, 0.0, 5.0])).all())


def test_every_collision_scores_below_waiting_wherever_it_happens():
    """A crash late in the run keeps the progress paid on the way, so the collision cost must outweigh the most
    progress a run can collect: crash into a buoy on the axis at any distance, at full speed, against waiting."""
    start, goal = (7.5, 0.0), (192.5, 0.0)
    _, clear = channel()
    wait = path_episode([start, goal], 0.0, clear)[0]
    for x in (20.0, 60.0, 100.0, 140.0, 180.0):
        _, obj = channel([circle(x, 0.0, 1.0, top=1.0)])
        r, _, _, hit = path_episode([start, goal], 4.0, obj)
        assert hit and r < wait, (x, r, wait)


def test_reward_order_holds_at_every_goal_distance():
    """The order (arrive > dawdle > wait > crash) at each curriculum goal distance: at 40 m even dawdling arrives,
    but it still scores below driving, and every crash stays below waiting."""
    for dist in (40.0, 80.0, 120.0, 160.0, 185.0):
        start, goal = (7.5, 0.0), (7.5 + dist, 0.0)
        _, clear = channel()
        _, pillar = channel([circle(7.5 + dist / 2, 0.0, 1.0, top=3.0)])
        drive = path_episode([start, goal], 3.0, clear, goal=goal)[0]
        dawdle = path_episode([start, goal], 0.8, clear, goal=goal)[0]
        wait = path_episode([start, goal], 0.0, clear, goal=goal)[0]
        crash = path_episode([start, goal], 3.0, pillar, goal=goal)[0]
        assert drive > dawdle > wait > crash, (dist, drive, dawdle, wait, crash)
