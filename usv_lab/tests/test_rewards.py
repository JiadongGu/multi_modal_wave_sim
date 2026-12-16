"""Reward pieces, on the Mac, with a stand-in env (no Isaac): the incentives point the right way.

    PYTHONPATH=usv_core python3 -m pytest usv_lab/tests/test_rewards.py

The 30 Nov path-following run learned to sit still because a per-step payment for being on the line outweighed
finishing (bug_log 2026-12-01). These tests sum the real reward functions along scripted trajectories.
"""

import importlib
import math
import sys
import types
from pathlib import Path

import torch

from usv_core import BodyState

MDP = Path(__file__).resolve().parents[1] / "usv_lab" / "mdp"
pkg = types.ModuleType("mdp_under_test")
pkg.__path__ = [str(MDP)]
sys.modules["mdp_under_test"] = pkg
obs = importlib.import_module("mdp_under_test.observations")
rew = importlib.import_module("mdp_under_test.rewards")


class FakeEnv:
    """Just what the reward and observation pieces read: boat state, its attitude, a few task buffers."""

    def __init__(self, n=1):
        self.num_envs, self.device = n, "cpu"
        self.pos = torch.zeros(n, 3)
        self.quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1)
        data = types.SimpleNamespace(root_link_quat_w=types.SimpleNamespace(torch=self.quat))
        self.boat = types.SimpleNamespace(data=data)

    def boat_state(self):
        return BodyState(pos=self.pos.clone(), quat=self.quat, lin_vel=torch.zeros(self.num_envs, 3),
                         ang_vel=torch.zeros(self.num_envs, 3))


def test_station_progress_pays_for_closing_from_any_distance():
    env = FakeEnv()
    env.station_target = torch.tensor([[10.0, 0.0, 0.0]])
    env.station_prev_dist = torch.tensor([10.0])               # what sample_station sets at reset
    assert rew.track_station(env).item() < 1e-10                 # the old reward alone: no signal at 10 m
    env.pos[0, 0] = 1.0
    assert math.isclose(rew.station_progress(env).item(), 1.0, abs_tol=1e-6)   # 1 m closer: +1
    env.pos[0, 0] = 0.5
    assert math.isclose(rew.station_progress(env).item(), -0.5, abs_tol=1e-6)  # moved away: negative
    assert math.isclose(rew.station_progress(env).item(), 0.0, abs_tol=1e-6)   # still: nothing


def test_station_driving_in_beats_sitting_still():
    def episode(drive):
        env = FakeEnv()
        env.station_target = torch.tensor([[10.0, 0.0, 0.0]])
        env.station_prev_dist = torch.tensor([10.0])
        total = 0.0
        for k in range(1200):                                    # 40 s at 30 Hz
            if drive:
                env.pos[0, 0] = min(10.0, 2.0 * (k + 1) / 30)     # 2 m/s, then hold on the target
            total += rew.station_progress(env).item() + rew.track_station(env, sigma=2.0).item()
        return total
    assert episode(drive=True) > 100 * max(episode(drive=False), 1e-3)


def line_env(pos_xy):
    env = FakeEnv()
    env.waypoint_start = torch.tensor([[0.0, 0.0]])
    env.waypoint_xy = torch.tensor([[[20.0, 0.0], [40.0, 0.0], [60.0, 0.0], [80.0, 0.0]]])
    env.waypoint_index = torch.tensor([0])
    env.waypoint_prev_dist = torch.tensor([20.0])
    env.pos[0, :2] = torch.tensor(pos_xy)
    return env


def test_line_distance_is_exact_and_finite():
    assert math.isclose(rew.line_distance(line_env([5.0, 3.0])).item(), 3.0, abs_tol=1e-6)
    assert math.isclose(rew.line_distance(line_env([-4.0, 3.0])).item(), 5.0, abs_tol=1e-6)   # behind the start
    d = rew.line_distance(line_env([7.0, 0.0])).item()
    assert d == 0.0 and math.isfinite(d)                          # the old eval took sqrt(log(1)) here and got nan


def path_return(policy, weights, drift=0.0):
    """Sum of the path-following reward over a 60 s episode that ends when the 4th waypoint is reached."""
    env = line_env([0.0, 0.0])
    total = 0.0
    for k in range(1800):
        if policy == "drive":
            env.pos[0, 0] = 3.0 * (k + 1) / 30                     # 3 m/s straight along the line
        env.pos[0, 1] = min(drift, drift * (k + 1) / 300)          # wave drift pushes it sideways, up to `drift` m
        r = weights.get("progress", 1.0) * rew.waypoint_progress(env, reach_radius=4.0, bonus=10.0).item()
        r += weights["on_line"] * rew.cross_track(env, sigma=1.5).item() + \
            weights["off_line"] * rew.off_line(env, deadband=weights.get("deadband", 0.0)).item()
        total += r
        if env.waypoint_index.item() >= 4:                         # the success ending
            break
    return total


def test_path_following_finishing_beats_waiting_with_the_new_reward():
    old = {"on_line": 0.5, "off_line": 0.0}
    new = {"on_line": 0.0, "off_line": -0.2}
    assert path_return("wait", old) > path_return("drive", old)   # the loophole the first run found
    assert path_return("drive", new) > path_return("wait", new)
    assert path_return("wait", new) == 0.0                         # waiting earns nothing now


def test_path_following_driving_through_drift_beats_freezing():
    """The 1 Dec retrain froze: with 0.2 per metre, ordinary wave drift cost several times what progress paid.
    3 m of drift: beyond the 1 m dead band, still inside the 4 m reach radius, so the waypoints are reached."""
    heavy = {"on_line": 0.0, "off_line": -0.2}
    light = {"on_line": 0.0, "off_line": -0.02, "deadband": 1.0}
    assert path_return("drive", heavy, drift=3.0) < path_return("wait", heavy, drift=0.0)   # the freeze incentive
    assert path_return("drive", light, drift=3.0) > path_return("wait", light, drift=0.0)    # gone
    assert path_return("drive", light, drift=3.0) > path_return("wait", light, drift=3.0)    # and drifting idle costs
    assert rew.off_line(line_env([5.0, 0.5]), deadband=1.0).item() == 0.0                    # inside the dead band
    assert math.isclose(rew.off_line(line_env([5.0, 3.0]), deadband=1.0).item(), 2.0, abs_tol=1e-6)


def test_nearest_traffic_reads_boats_in_the_body_frame_nearest_first():
    from usv_core import Traffic
    env = FakeEnv(1)
    yaw = math.pi / 2                                                  # ego faces +y
    env.quat[0] = torch.tensor([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])
    env.traffic = Traffic(1, 3)
    env.traffic.set_steady_rows([0], 0, torch.tensor([[0.0, 30.0]]), 0.0, 2.0)    # 30 m ahead, moving to starboard
    env.traffic.set_steady_rows([0], 1, torch.tensor([[-10.0, 0.0]]), 0.0, 0.0)   # 10 m to port, still
    o = obs.nearest_traffic(env, k=3).reshape(3, 5)
    assert torch.allclose(o[0], torch.tensor([0.0, 0.5, 0.0, 0.0, 0.5]), atol=1e-6)      # nearest: port boat
    assert torch.allclose(o[1], torch.tensor([1.5, 0.0, 0.0, -0.4, 1.5]), atol=1e-6)     # ahead, drifting starboard
    assert torch.allclose(o[2], torch.tensor([5.0, 0.0, 0.0, 0.0, 5.0]), atol=1e-6)      # empty slot


def test_path_following_rescaled_rewards_keep_the_order():
    """2 Dec: progress x10 and off-line x5 (0.1 per metre beyond 1 m). Driving the course, even 3 m off the line,
    beats stopping after 2 waypoints, which beats waiting; and staying on the line beats drifting off it."""
    w = {"progress": 10.0, "on_line": 0.0, "off_line": -0.1, "deadband": 1.0}
    on, off, wait = path_return("drive", w, drift=0.0), path_return("drive", w, drift=3.0), path_return("wait", w)
    assert on > off > wait, (on, off, wait)
    assert off > 0.5 * on                                         # the line cost stays a nudge, not a wall
