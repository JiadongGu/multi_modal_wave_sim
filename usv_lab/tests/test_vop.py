"""Safe-speed map terms (usv_lab/mdp/vop.py) on the Mac with a stand-in env: input shape and range, penalty sign,
rebuild schedule (every period, and at once for reset worlds), wave-aware maps marking fewer cells safe.

    PYTHONPATH=usv_core:usv_lab python3 -m pytest usv_lab/tests/test_vop.py -q
"""

from __future__ import annotations

import importlib
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import torch

from usv_core import (BodyState, CorridorCfg, CorridorTrafficCfg, HullCfg, SineWaveField, Traffic, WorldObjects,
                      build_corridor, corridor_ends, corridor_slots, footprint_outline, place_corridor_traffic, sea_state)

MDP = Path(__file__).resolve().parents[1] / "usv_lab" / "mdp"
if "mdp_under_test" not in sys.modules:
    pkg = types.ModuleType("mdp_under_test")
    pkg.__path__ = [str(MDP)]
    sys.modules["mdp_under_test"] = pkg
vop = importlib.import_module("mdp_under_test.vop")


@dataclass
class Vop:                                         # corridor_cfg.VopCfg defaults (no Isaac import here)
    directions: int = 72
    speeds: int = 13
    v_max: float = 3.6
    horizon: float = 15.0
    margin: float = 1.0
    accel: float | None = 0.4
    period: float = 0.5
    wave_k: float = 0.0


class Env:
    def __init__(self, n=32, seed=0, wave_k=0.0, sea=None, speed=3.0):
        g = torch.Generator().manual_seed(seed)
        cfg = CorridorCfg(intrusions=(2, 5))
        psi = (torch.rand(n, generator=g) * 2 - 1) * math.pi
        u = torch.stack([torch.cos(psi), torch.sin(psi)], -1)
        origin = -7.5 * u
        self.objects = WorldObjects(n, corridor_slots(cfg))
        build_corridor(cfg, self.objects, torch.arange(n), origin, psi, g)
        start, _ = corridor_ends(cfg, origin, psi, inset=7.5)
        self.traffic = Traffic(n, max_vessels=6, max_waypoints=8)
        place_corridor_traffic(cfg, CorridorTrafficCfg(count=(2, 6), length=12.0, beam=4.0, deck=1.5), self.traffic,
                               torch.arange(n), origin, psi, start, psi, footprint_outline(6.1, 2.72), g,
                               objects=self.objects)
        self.num_envs, self.device, self.step_dt, self.common_step_counter = n, "cpu", 1 / 30, 0
        self.cfg = types.SimpleNamespace(vop=Vop(wave_k=wave_k))
        self.geo = types.SimpleNamespace(cfg=HullCfg())
        self.sea = sea if sea is not None else types.SimpleNamespace()
        z = torch.zeros(n)
        self.state = BodyState(pos=torch.cat([start + 30 * u, torch.zeros(n, 1)], -1),
                               quat=torch.stack([z, z, torch.sin(psi / 2), torch.cos(psi / 2)], -1),
                               lin_vel=torch.cat([speed * u, torch.zeros(n, 1)], -1), ang_vel=torch.zeros(n, 3))
        self.u, self.psi = u, psi

    def boat_state(self):
        return self.state


def test_map_shape_range_and_penalty_sign():
    env = Env()
    m = vop.vop_map(env)
    assert m.shape == (32, 144) and bool(torch.isfinite(m).all())
    assert float(m.min()) >= -1.0 and float(m.max()) <= 1.0
    r = vop.vop_reward(env)
    assert r.shape == (32,) and bool((r <= 0).all())


def test_heading_at_a_wall_is_penalised():
    """Sailing at 3 m/s straight into the quay wall a few metres away: outside the safe range, so negative."""
    env = Env(n=8)
    side = torch.stack([-env.u[:, 1], env.u[:, 0]], -1)                   # towards the port quay (t > 0)
    env.state.pos[:, :2] = env.state.pos[:, :2] + 24.0 * side             # ~6 m from the wall face (60 m channel)
    env.state.lin_vel[:, :2] = 3.0 * side
    assert float(vop.vop_reward(env).mean()) < -0.5


def test_rebuilt_on_schedule_and_at_once_after_a_reset():
    env = Env(n=8)
    vop.vop_map(env)
    first = env._vop["lo"].clone()
    env.state.pos[:, :2] += 25.0 * env.u                                   # moved, but the next rebuild is not due
    env.common_step_counter = 3
    vop.vop_map(env)
    assert torch.equal(torch.nan_to_num(env._vop["lo"], nan=-9), torch.nan_to_num(first, nan=-9))
    vop.vop_mark_reset(env, torch.tensor([2]))                             # world 2 reset: neutral until the rebuild
    env.common_step_counter = 4
    m = vop.vop_map(env)
    others = torch.tensor([0, 1, 3, 4, 5, 6, 7])
    assert torch.equal(torch.nan_to_num(env._vop["lo"][others], nan=-9), torch.nan_to_num(first[others], nan=-9))
    assert bool((m[2, :72] == 0).all()) and bool((m[2, 72:] == 1).all())    # every speed allowed
    assert float(vop.vop_reward(env)[2]) == 0.0
    env.common_step_counter = 15                                           # 0.5 s later: every world rebuilt
    vop.vop_map(env)
    assert env._vop["built"] == 15 and not bool(env._vop["dirty"].any())


def test_wave_aware_maps_mark_fewer_cells_safe():
    sea = SineWaveField(sea_state(4, period="wind"), 32, seed=0)
    plain, wavy = Env(sea=sea), Env(sea=sea, wave_k=1.9)
    safe = lambda e: (~torch.isnan(vop.vop_labels(e)["lo"])).float().mean()
    span = lambda e: torch.nan_to_num(vop.vop_labels(e)["hi"] - vop.vop_labels(e)["lo"], nan=0.0).mean()
    assert float(span(wavy)) < float(span(plain))
    assert float(safe(wavy)) <= float(safe(plain))
