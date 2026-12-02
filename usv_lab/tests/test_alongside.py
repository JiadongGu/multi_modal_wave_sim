"""T1 refuel pieces on the Mac with a stand-in env (no Isaac): the slot moves with the tanker, the reward pays for
holding it more than for hanging back or ending early, and the sea-state curriculum moves worlds the right way.

    PYTHONPATH=usv_core python3 -m pytest usv_lab/tests/test_alongside.py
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
al = importlib.import_module("mdp_under_test.alongside")

DT = 1 / 30


def yaw_quat(psi):
    return torch.tensor([0.0, 0.0, math.sin(psi / 2), math.cos(psi / 2)])


class FakeEnv:
    """Ego and tanker states, the alongside settings, and what the reward and curriculum pieces read."""

    def __init__(self, n=1):
        self.num_envs, self.device, self.step_dt = n, "cpu", DT
        self.pos = torch.zeros(n, 3)
        self.vel = torch.zeros(n, 3)
        self.quat = yaw_quat(0.0).repeat(n, 1)
        self.t_pos = torch.tensor([[0.0, 25.0, 0.0]]).repeat(n, 1)
        self.t_vel = torch.zeros(n, 3)
        self.t_quat = yaw_quat(0.0).repeat(n, 1)
        self.boat = types.SimpleNamespace(data=types.SimpleNamespace(
            root_link_quat_w=types.SimpleNamespace(torch=self.quat)), _ALL_INDICES=torch.arange(n))
        self.cfg = types.SimpleNamespace(alongside=types.SimpleNamespace(slot=(0.0, -25.0), tolerance=2.0,
                                                                         heading_tolerance=math.radians(10)))
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.termination_manager = types.SimpleNamespace(time_outs=torch.zeros(n, dtype=torch.bool),
                                                         terminated=torch.zeros(n, dtype=torch.bool), terms={})
        self.termination_manager.get_term = lambda name: self.termination_manager.terms.get(
            name, torch.zeros(n, dtype=torch.bool))

    def boat_state(self):
        return BodyState(pos=self.pos.clone(), quat=self.quat, lin_vel=self.vel.clone(), ang_vel=torch.zeros(self.num_envs, 3))

    def tanker_state(self):
        return BodyState(pos=self.t_pos.clone(), quat=self.t_quat, lin_vel=self.t_vel.clone(),
                         ang_vel=torch.zeros(self.num_envs, 3))

    def tanker_gap(self):
        return (self.t_pos[:, 1] - self.pos[:, 1]).abs() - 5.0 - 1.36


def test_slot_turns_with_the_tanker():
    env = FakeEnv()
    assert torch.allclose(al.slot(env)[0], torch.tensor([0.0, 0.0, 0.0]), atol=1e-5)          # 25 m to starboard
    env.t_quat[0] = yaw_quat(math.pi / 2)                                                     # tanker heads +y
    assert torch.allclose(al.slot(env)[0], torch.tensor([25.0, 25.0, math.pi / 2]), atol=1e-5)


def test_observation_reads_the_slot_from_the_ego():
    env = FakeEnv()
    env.pos[0, :2] = torch.tensor([-4.0, 3.0])                                                # 4 m behind, 3 m to port
    o = al.alongside_error(env)[0]
    assert torch.allclose(o[:2], torch.tensor([0.4, -0.3]), atol=1e-6)                       # slot ahead, to starboard
    assert math.isclose(o[3].item(), 1.0, abs_tol=1e-6)                                       # same heading: cos = 1


def episode(policy, steps=2700):
    """90 s alongside a tanker at 3 m/s heading +x. Returns the summed reward with the refuel weights."""
    env = FakeEnv()
    env.t_vel[0, 0] = 3.0
    env.pos[0, 0] = -10.0                                                                     # start 10 m behind the slot
    env.slot_prev_dist = torch.tensor([10.0])
    w = {"progress": 10.0, "position": 1.0, "heading": 0.3, "speed": 0.3, "hold": 0.5, "ended": -50.0, "touched": -150.0}
    total = 0.0
    for k in range(steps):
        env.t_pos[0, 0] += 3.0 * DT
        if policy == "close_and_hold":
            gap = env.t_pos[0, 0] - env.pos[0, 0]
            env.vel[0, 0] = 3.0 + min(1.0, max(-1.0, 0.5 * gap))
        elif policy == "hang_back":
            env.vel[0, 0] = 3.0                                                               # matches speed, never closes
        elif policy == "ram":
            env.vel[0, 1] = 2.0
        env.pos[0] += env.vel[0] * DT
        touched = bool(env.tanker_gap()[0] < 0)
        lost = bool((env.t_pos[0, :2] - env.pos[0, :2]).norm() > 60.0)
        ended = touched or lost
        env.termination_manager.terminated[0] = ended
        env.termination_manager.terms["touched_tanker"] = torch.tensor([touched])
        r = (w["progress"] * al.slot_progress(env) + w["position"] * al.slot_position(env) + w["heading"] * al.slot_heading(env)
             + w["speed"] * al.slot_speed(env) + w["hold"] * al.slot_hold(env) + w["ended"] * al.ended_badly(env)
             + w["touched"] * al.ended_by(env, "touched_tanker"))
        total += r.item() * DT                                                                # the reward manager scales by dt
        if ended:
            break
    return total, env


def test_holding_the_slot_beats_hanging_back_and_ramming():
    hold, env = episode("close_and_hold")
    back, _ = episode("hang_back")
    ram, _ = episode("ram")
    idle, _ = episode("idle")                                                                 # falls behind until lost
    assert hold > 2 * back > 0
    assert ram < idle < back                                     # ramming is the worst way out (it was not: bug_log)
    assert env.slot_time[0].item() > 60.0                                                     # the slot clock ran


def test_sea_state_curriculum_promotes_holders_and_demotes_failures():
    env = FakeEnv(4)
    al.sea_state_levels(env, None)                                                            # first reset: all at 3
    assert env.sea_level.tolist() == [3, 3, 3, 3]
    env.episode_length_buf[:] = 2700                                                          # 90 s ran
    env.slot_time = torch.tensor([70.0, 70.0, 10.0, 40.0])                                    # held 78 %, 78 %, 11 %, 44 %
    env.termination_manager.time_outs[:] = torch.tensor([True, False, True, True])            # world 1 ended early
    env.sea_level[:] = torch.tensor([3, 5, 5, 4])
    mean = al.sea_state_levels(env, torch.arange(4))
    assert env.sea_level.tolist() == [4, 4, 4, 4]                                             # up, down, down, stay
    assert isinstance(mean, torch.Tensor) and math.isclose(mean.item(), 4.0)   # a tensor: skrl drops floats
    env.sea_level[:] = 6
    env.slot_time[:] = 80.0
    env.termination_manager.time_outs[:] = True
    al.sea_state_levels(env, torch.arange(4))
    assert env.sea_level.tolist() == [6, 6, 6, 6]                                             # capped at the top level
