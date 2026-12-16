"""Moving: the thrust + hydrodynamics action term (every physics substep).

Imported by task settings files BEFORE Isaac starts: nothing in usv_lab.mdp may import isaaclab.envs (it loads USD
too early and breaks Kit's libraries; see bug_log 2026-11-30). The env appears only as a type hint.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from usv_core import ModelContext

if TYPE_CHECKING:
    from usv_lab.tasks.usv_manager_env import UsvManagerEnv


class UsvThrustAction(ActionTerm):
    """(surge, turn) in [-1, 1] -> actuators -> usv_core forces on the boat, every physics substep."""

    cfg: "UsvThrustActionCfg"
    _env: "UsvManagerEnv"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._raw = torch.zeros(env.num_envs, 2, device=env.device)
        env.slot_keeper = env.base_command = None
        if cfg.residual_scale is not None:                 # refuel: the policy corrects a SlotKeeper baseline
            from usv_core import SlotKeeper
            env.slot_keeper = SlotKeeper(env.num_envs, env.geo, env.cfg.damping, env.cfg.thruster, device=env.device)
            env.base_command = torch.zeros(env.num_envs, 2, device=env.device)

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._env.requested

    def process_actions(self, actions: torch.Tensor):
        env = self._env
        self._raw[:] = actions
        if env.slot_keeper is None:
            env.requested = actions.clamp(-1.0, 1.0)
        else:
            from .alongside import slot
            s, tk, sl = env.boat_state(), env.tanker_state(), slot(env)
            env.base_command = env.slot_keeper(s, sl[:, :2], sl[:, 2], tk.lin_vel_body[:, 0], env.step_dt)
            # the policy's output is an unbounded Gaussian: cap it, or the "correction" can override the baseline
            # (refuel v3 sent ~2.4 x the intended range; bug_log 2026-12-01)
            env.requested = (env.base_command + self.cfg.residual_scale * actions.clamp(-1.0, 1.0)).clamp(-1.0, 1.0)
        with env.timer("lidar"):
            env.update_lidar()
        with env.timer("treadmill"):
            env.recenter()
        if env.traffic is not None:
            with env.timer("traffic"):
                env.update_traffic()                 # after the treadmill: drawn with this step's offset
        if env.water is not None:
            with env.timer("water"):
                env.water.update(env.sea, env.sim_time + env.step_dt, env.plot_position()[:, :2], env.sea_offset)

    def apply_actions(self):
        env = self._env
        dt = env.physics_dt
        with env.timer("forces"):
            commands = env.actuators.step(env.requested, dt)
            ctx = ModelContext(t=env.sim_time, dt=dt, sea=env.sea, actions=commands)
            w = env.model(env.boat_state(), ctx)
            env.boat.permanent_wrench_composer.set_forces_and_torques_index(
                forces=w.force[:, None, :], torques=w.torque[:, None, :], is_global=True
            )
        if env.tanker is not None:
            with env.timer("tanker"):
                t = env.tanker_state()
                cmd = env.tanker_actuators.step(env.tanker_autopilot(t, dt), dt)
                wt = env.fleet["tanker"].wrench(t, ModelContext(t=env.sim_time, dt=dt, actions=cmd), env.sea)
                env.tanker.permanent_wrench_composer.set_forces_and_torques_index(
                    forces=wt.force[:, None, :], torques=wt.torque[:, None, :], is_global=True
                )
        env.sim_time += dt


@configclass
class UsvThrustActionCfg(ActionTermCfg):
    class_type: type = UsvThrustAction
    asset_name: str = "boat"
    # None: the policy's action is the command. A number: command = SlotKeeper baseline + residual_scale x action
    # (Usv-Refuel-Residual-v0); the policy then learns a correction, and action 0 is the plain controller.
    residual_scale: float | None = None
