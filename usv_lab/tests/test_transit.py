"""T2 transit rewards on the Mac with a stand-in env: reaching the goal beats waiting, waiting beats crashing, and
near misses cost. Same scale as the reward manager (each term x weight x dt per step).

    PYTHONPATH=usv_core python3 -m pytest usv_lab/tests/test_transit.py
"""

import importlib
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
W = {"progress": 10.0, "near": -1.0, "reached": 300.0, "hit_obstacle": -600.0}


class FakeEnv:
    def __init__(self):
        self.num_envs, self.device, self.step_dt = 1, "cpu", DT
        self.pos, self.vel = torch.zeros(1, 3), torch.zeros(1, 3)
        self.quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        self.goal_xy, self.goal_prev_dist, self.sailed = torch.tensor([[80.0, 0.0]]), torch.tensor([80.0]), torch.zeros(1)
        self.cfg = types.SimpleNamespace(transit=types.SimpleNamespace(reach_radius=5.0, near_miss=5.0))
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
        if policy != "wait":
            env.vel[0, 0] = 3.0                                        # straight at the goal
        env.pos[0] += env.vel[0] * DT
        d = abs(env.pos[0, 0].item() - obstacle_x)
        # crash: an obstacle on the line; brush: one 2 m off the line; otherwise nothing nearby
        env.gap = {"crash": d - 3.0, "brush": max(2.0, d)}.get(policy, float("inf"))
        hit = policy == "crash" and env.gap < 0
        reached = bool(tr.goal_reached(env)[0])
        env.terms = {"goal_reached": torch.tensor([reached]), "hit_obstacle": torch.tensor([hit])}
        r = (W["progress"] * tr.goal_progress(env) + W["near"] * tr.near_miss(env)
             + W["reached"] * al.ended_by(env, "goal_reached") + W["hit_obstacle"] * al.ended_by(env, "hit_obstacle"))
        total += r.item() * DT
        if reached or hit:
            break
    return total, env


def test_reaching_beats_waiting_beats_crashing_and_near_misses_cost():
    drive, env = episode("drive")
    wait, _ = episode("wait")
    crash, _ = episode("crash")
    brush, _ = episode("brush")
    assert drive > brush > wait > crash, (drive, brush, wait, crash)
    assert abs(wait) < 1e-6
    assert 70.0 < env.sailed.item() < 80.0                             # stopped inside the 5 m reach radius


def test_observation_works_before_the_first_reset():
    """Isaac Lab samples every observation once while building the managers, before any goal is placed."""
    env = FakeEnv()
    del env.goal_xy, env.goal_prev_dist, env.sailed
    env.boat = types.SimpleNamespace(data=types.SimpleNamespace(root_link_quat_w=types.SimpleNamespace(torch=env.quat)))
    assert tr.goal_error(env).shape == (1, 3)
    tr.goal_reached(env)                                               # must not raise either
