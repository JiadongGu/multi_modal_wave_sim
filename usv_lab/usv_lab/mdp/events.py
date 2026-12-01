"""Starting: water meshes, boat reset, and per-episode course targets.

Imported by task settings files BEFORE Isaac starts: nothing in usv_lab.mdp may import isaaclab.envs (it loads USD
too early and breaks Kit's libraries; see bug_log 2026-11-30). The env appears only as a type hint.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import math

from isaaclab.utils.math import sample_uniform

if TYPE_CHECKING:
    from usv_lab.tasks.usv_manager_env import UsvManagerEnv


def create_water(env: "UsvManagerEnv", env_ids=None) -> None:
    """Called by the env just before the simulation first starts: water meshes made later are never drawn."""
    if env.cfg.draw_water_envs <= 0:
        return
    if not env.sim.is_rendering:
        # Nothing draws it (headless training without --video): the meshes would never reach Fabric, so the GPU
        # path finds none and the CPU fallback costs time every step for no picture.
        print("[water] not drawn: nothing is rendering", flush=True)
        return
    from usv_lab.tasks.water_visual import WaterPatches

    n = env.scene.num_envs
    env.water = WaterPatches(list(range(min(env.cfg.draw_water_envs, n))), env.cfg.water_patch_size,
                             env.cfg.water_resolution, env.cfg.recenter_radius, env.scene.env_origins.device,
                             gpu=env.cfg.water_gpu)


def reset_boats(env: "UsvManagerEnv", env_ids) -> None:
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
        if env.tanker is not None:
            env.place_tanker(env_ids, yaw)


def sample_course(env: "UsvManagerEnv", env_ids, speed=(0.5, 3.0), heading=(-math.pi, math.pi)) -> None:
    """Reset: a new target (speed [m/s], heading [rad, voyage frame]) for each restarted boat."""
    from .observations import course
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = env.boat._ALL_INDICES
    env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    target = course(env)
    target[env_ids, 0] = sample_uniform(*speed, (env_ids.numel(),), env.device)
    target[env_ids, 1] = sample_uniform(*heading, (env_ids.numel(),), env.device)
