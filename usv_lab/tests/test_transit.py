"""T2 transit rewards on the Mac with a stand-in env: reaching the goal beats waiting, waiting beats crashing, and
near misses cost. Same scale as the reward manager (each term x weight x dt per step).

    PYTHONPATH=usv_core python3 -m pytest usv_lab/tests/test_transit.py
"""

import importlib
import math
import sys
import types
from pathlib import Path

import torch

from usv_core import BodyState

MDP = Path(__file__).resolve().parents[1] / "usv_lab" / "mdp"
if "mdp_under_test" not in sys.modules:
    pkg = types.ModuleType("mdp_under_test")
    pkg.__path__ = [str(MDP)]
    sys.modules["mdp_under_test"] = pkg
tr = importlib.import_module("mdp_under_test.transit")
al = importlib.import_module("mdp_under_test.alongside")
DT = 1 / 30
W = {"progress": 10.0, "time": -0.2, "near": -0.5, "reached": 300.0, "hit_obstacle": -1200.0}


class FakeEnv:
    def __init__(self):
        self.num_envs, self.device, self.step_dt = 1, "cpu", DT
        self.pos, self.vel = torch.zeros(1, 3), torch.zeros(1, 3)
        self.quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        self.goal_xy, self.goal_prev_dist, self.sailed = torch.tensor([[80.0, 0.0]]), torch.tensor([80.0]), torch.zeros(1)
        self.cfg = types.SimpleNamespace(transit=types.SimpleNamespace(reach_radius=5.0, near_miss=3.0))
        self.gap = float("inf")
        self.terms = {}
        self.termination_manager = types.SimpleNamespace(get_term=lambda n: self.terms.get(n, torch.zeros(1, dtype=torch.bool)))
        self.objects = types.SimpleNamespace()                         # stands in for the obstacle table
        self.traffic = None

    def boat_state(self):
        return BodyState(pos=self.pos.clone(), quat=self.quat, lin_vel=self.vel.clone(), ang_vel=torch.zeros(1, 3))

    def obstacle_gap(self):
        return torch.tensor([self.gap])


def episode(policy):
    env, total = FakeEnv(), 0.0
    obstacle_x = 40.0
    for k in range(int(75 / DT)):
        if policy == "dawdle":
            env.vel[0, 0] = 0.8                                        # timid: never arrives in 75 s
        elif policy != "wait":
            env.vel[0, 0] = 3.0                                        # straight at the goal
        env.pos[0] += env.vel[0] * DT
        d = abs(env.pos[0, 0].item() - obstacle_x)
        # crash: an obstacle on the line; brush: one 2 m off the line; otherwise nothing nearby
        env.gap = {"crash": d - 3.0, "brush": max(2.0, d), "crash_now": -1.0}.get(policy, float("inf"))
        hit = policy in ("crash", "crash_now") and env.gap < 0
        reached = bool(tr.goal_reached(env)[0])
        env.terms = {"goal_reached": torch.tensor([reached]), "hit_obstacle": torch.tensor([hit])}
        r = (W["progress"] * tr.goal_progress(env) + W["time"] * tr.time_spent(env) + W["near"] * tr.near_miss(env)
             + W["reached"] * al.ended_by(env, "goal_reached") + W["hit_obstacle"] * al.ended_by(env, "hit_obstacle"))
        total += r.item() * DT
        if reached or hit:
            break
    return total, env


def test_reaching_beats_dawdling_beats_crashing_and_near_misses_cost():
    """v2 learned to run out the clock (64 % time-outs); a time cost fixes that, but must not make crashing early a
    cheaper way out than waiting: every collision scores below every time-out."""
    r = {p: episode(p)[0] for p in ("drive", "brush", "dawdle", "wait", "crash", "crash_now")}
    assert r["drive"] > r["brush"] > r["dawdle"] > r["wait"] > max(r["crash"], r["crash_now"]), r
    env = episode("drive")[1]
    assert 70.0 < env.sailed.item() < 80.0                             # stopped inside the 5 m reach radius


def test_observation_works_before_the_first_reset():
    """Isaac Lab samples every observation once while building the managers, before any goal is placed."""
    env = FakeEnv()
    del env.goal_xy, env.goal_prev_dist, env.sailed
    env.boat = types.SimpleNamespace(data=types.SimpleNamespace(root_link_quat_w=types.SimpleNamespace(torch=env.quat)))
    assert tr.goal_error(env).shape == (1, 3)
    tr.goal_reached(env)                                               # must not raise either


LEVELS = ((0, 0, 0.0, 0.0), (1, 1, 15.0, 20.0), (2, 2, 8.0, 15.0), (3, 3, 4.0, 12.0), (2, 4, 0.0, 12.0))


def test_traffic_plan_follows_each_worlds_level():
    level = torch.tensor([0, 1, 2, 3] + [4] * 400)
    used, lo, hi = tr.traffic_plan(LEVELS, level)
    assert used[:4].tolist() == [0, 1, 2, 3]
    assert lo[:4].tolist() == [0.0, 15.0, 8.0, 4.0] and hi[:4].tolist() == [0.0, 20.0, 15.0, 12.0]
    full = used[4:]
    assert int(full.min()) == 2 and int(full.max()) == 4 and set(full.tolist()) == {2, 3, 4}   # all of 2..4 drawn


def test_traffic_curriculum_promotes_clean_arrivals_and_demotes_collisions():
    env = types.SimpleNamespace(num_envs=4, device="cpu", cfg=types.SimpleNamespace(traffic=types.SimpleNamespace(levels=LEVELS)),
                                boat=types.SimpleNamespace(_ALL_INDICES=torch.arange(4)))
    terms = {}
    env.termination_manager = types.SimpleNamespace(get_term=lambda n: terms[n])
    first = tr.traffic_levels(env, None)                                   # the first reset: everyone at 0
    assert env.traffic_level.tolist() == [0, 0, 0, 0] and isinstance(first, torch.Tensor)
    env.traffic_level[:] = torch.tensor([0, 2, 4, 2])
    terms.update(goal_reached=torch.tensor([True, False, True, False]),
                 hit_obstacle=torch.tensor([False, True, False, False]),
                 hit_traffic=torch.tensor([False, False, False, False]))  # world 3 timed out
    mean = tr.traffic_levels(env, torch.arange(4))
    assert env.traffic_level.tolist() == [1, 1, 4, 2]                      # up, down, capped at the top, kept
    assert math.isclose(mean.item(), 2.0)


def test_critic_only_terms():
    """T2 v5's privileged critic inputs: time left, traffic level, wave height ([N, 1] each, scaled to ~0..1)."""
    from usv_core import FlatWater, SeaCfg, SineWaveField
    env = types.SimpleNamespace(num_envs=3, device="cpu", max_episode_length=2250,
                                episode_length_buf=torch.tensor([0, 1125, 2250]),
                                traffic_level=torch.tensor([0, 2, 4]),
                                cfg=types.SimpleNamespace(traffic=types.SimpleNamespace(levels=tuple(range(5)))),
                                sea=SineWaveField(SeaCfg(hs=(2.0, 2.0)), num_envs=3, seed=1))
    assert torch.allclose(tr.time_left(env), torch.tensor([[1.0], [0.5], [0.0]]))
    assert torch.allclose(tr.traffic_level_obs(env), torch.tensor([[0.0], [0.5], [1.0]]))
    assert torch.allclose(tr.sea_hs(env), torch.full((3, 1), 0.4), atol=1e-6)
    env.sea, env.traffic_level = FlatWater(3), None                          # flat water, no curriculum: zeros
    assert torch.equal(tr.sea_hs(env), torch.zeros(3, 1)) and torch.equal(tr.traffic_level_obs(env), torch.zeros(3, 1))
