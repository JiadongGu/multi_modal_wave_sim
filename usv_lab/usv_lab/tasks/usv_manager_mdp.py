"""The pieces (terms) of the manager-based boat environment: action, observations, terminations, reward, events.

Imported by the settings file BEFORE Isaac starts, so nothing here may import an env class (isaaclab.envs
loads USD, and USD loaded before the app breaks Kit's own libraries). The env is only a type hint here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import sample_uniform

from usv_core import ModelContext, world_to_body

if TYPE_CHECKING:
    from .usv_manager_env import UsvManagerEnv


# ---------------------------------------------------------------- action term

class UsvThrustAction(ActionTerm):
    """(surge, turn) in [-1, 1] -> actuators -> usv_core forces on the boat, every physics substep."""

    cfg: "UsvThrustActionCfg"
    _env: "UsvManagerEnv"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._raw = torch.zeros(env.num_envs, 2, device=env.device)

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
        env.requested = actions.clamp(-1.0, 1.0)
        with env.timer("lidar"):
            env.update_lidar()
        with env.timer("treadmill"):
            env.recenter()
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
        env.sim_time += dt


@configclass
class UsvThrustActionCfg(ActionTermCfg):
    class_type: type = UsvThrustAction
    asset_name: str = "boat"


# ---------------------------------------------------------------- observation terms

def body_lin_vel(env: UsvManagerEnv) -> torch.Tensor:
    return env.boat_state().lin_vel_body


def body_ang_vel(env: UsvManagerEnv) -> torch.Tensor:
    return env.boat_state().ang_vel_body


def gravity_in_body(env: UsvManagerEnv) -> torch.Tensor:
    return world_to_body(env.boat.data.root_link_quat_w.torch, env._down)


def actuator_state(env: UsvManagerEnv) -> torch.Tensor:
    return env.actuators.state


# ---------------------------------------------------------------- termination and reward terms

def capsized(env: UsvManagerEnv) -> torch.Tensor:
    up_z = -world_to_body(env.boat.data.root_link_quat_w.torch, env._down)[:, 2]
    return up_z < env.cfg.capsize_up_z


def not_finite(env: UsvManagerEnv) -> torch.Tensor:
    return ~torch.isfinite(env.boat_state().pos).all(-1)


def time_out(env: UsvManagerEnv) -> torch.Tensor:
    return env.episode_length_buf >= env.max_episode_length - 1          # same rule as the direct env


def zero_reward(env: UsvManagerEnv) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


# ---------------------------------------------------------------- event terms

def create_water(env: UsvManagerEnv, env_ids=None) -> None:
    """Prestartup: the water meshes must exist before the simulation first starts, or they are never drawn."""
    if env.cfg.draw_water_envs <= 0:
        return
    from .water_visual import WaterPatches

    n = env.scene.num_envs
    env.water = WaterPatches(list(range(min(env.cfg.draw_water_envs, n))), env.cfg.water_patch_size,
                             env.cfg.water_resolution, env.cfg.recenter_radius, env.scene.env_origins.device,
                             gpu=env.cfg.water_gpu)


def reset_boats(env: UsvManagerEnv, env_ids) -> None:
    """New sea, treadmill offset cleared, boat at its plot centre on the local wave surface (as usv_env.py)."""
    with env.timer("reset"):
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = env.boat._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        n = env_ids.numel()
        env.reset_count += n
        env.sea.resample(env_ids)
        env.sea_offset[env_ids] = 0.0
        eta = env.sea.height(torch.zeros(env.num_envs, 1, 2, device=env.device), env.sim_time)[env_ids, 0]
        pose = env.boat.data.default_root_pose.torch[env_ids].clone()
        pose[:, :3] += env.scene.env_origins[env_ids]
        pose[:, 2] += eta
        yaw = sample_uniform(*env.cfg.reset_yaw, (n,), env.device)
        pose[:, 3:7] = torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)
        env.boat.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        env.boat.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=env_ids)
        env.actuators.reset(env_ids)
        env.model.reset(env_ids)
        env.requested[env_ids] = 0.0
