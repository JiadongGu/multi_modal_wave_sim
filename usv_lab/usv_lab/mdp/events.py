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
                             gpu=env.cfg.water_gpu, stretch=getattr(env.cfg, "water_stretch", 0.0),
                             roughness=getattr(env.cfg, "water_roughness", None),
                             foam=getattr(env.cfg, "water_foam", False))
    if getattr(env.cfg, "sky", None) is not None:          # render-only: painted sky texture on the dome, sun aimed
        import isaaclab.sim as sim_utils
        from usv_lab.tasks.sky import apply_sky
        print(f"[sky] {apply_sky(sim_utils.get_current_stage(), env.cfg.sky)}", flush=True)


def reset_boats(env: "UsvManagerEnv", env_ids) -> None:
    """New sea, treadmill offset cleared, boat at its plot centre on the local wave surface (as usv_env.py)."""
    with env.timer("reset"):
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = env.boat._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        n = env_ids.numel()
        env.reset_count += n
        env.resample_sea(env_ids)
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
        if env.traffic is not None:
            env.place_traffic(env_ids, yaw)


def sample_course(env: "UsvManagerEnv", env_ids, speed=(0.5, 3.0), heading=(-math.pi, math.pi)) -> None:
    """Reset: a new target (speed [m/s], heading [rad, voyage frame]) for each restarted boat."""
    from .observations import course
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = env.boat._ALL_INDICES
    env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    target = course(env)
    target[env_ids, 0] = sample_uniform(*speed, (env_ids.numel(),), env.device)
    target[env_ids, 1] = sample_uniform(*heading, (env_ids.numel(),), env.device)


def sample_station(env: "UsvManagerEnv", env_ids, radius=(2.0, 10.0)) -> None:
    """Reset: a station target 2-10 m from the boat's start in a random direction, with a random heading."""
    from .observations import station
    env_ids = _ids(env, env_ids)
    n = env_ids.numel()
    start = env.sea_offset[env_ids, :2]                 # the boat starts at its plot centre: voyage = the world offset
    r = sample_uniform(*radius, (n,), env.device)
    a = sample_uniform(-math.pi, math.pi, (n,), env.device)
    t = station(env)
    t[env_ids, 0] = start[:, 0] + r * torch.cos(a)
    t[env_ids, 1] = start[:, 1] + r * torch.sin(a)
    t[env_ids, 2] = sample_uniform(-math.pi, math.pi, (n,), env.device)
    env.station_prev_dist = getattr(env, "station_prev_dist", None)
    if env.station_prev_dist is None:
        env.station_prev_dist = torch.zeros(env.num_envs, device=env.device)
    env.station_prev_dist[env_ids] = r                    # the boat starts r metres from its new target


def sample_waypoints(env: "UsvManagerEnv", env_ids, count: int = 4, spacing=(15.0, 25.0), turn: float = 1.0) -> None:
    """Reset: `count` waypoints in a chain from the boat's start: each leg spacing m long, turning up to +-turn rad."""
    from .observations import waypoints
    env_ids = _ids(env, env_ids)
    n = env_ids.numel()
    pts, _ = waypoints(env)
    if pts.shape[1] != count:
        env.waypoint_xy = torch.zeros(env.num_envs, count, 2, device=env.device)
        env.waypoint_index = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    p = env.sea_offset[env_ids, :2].clone()             # start: the plot centre (voyage = the world offset)
    env.waypoint_start = getattr(env, "waypoint_start", torch.zeros(env.num_envs, 2, device=env.device))
    env.waypoint_start[env_ids] = p
    heading = sample_uniform(-math.pi, math.pi, (n,), env.device)
    for k in range(count):
        heading = heading + sample_uniform(-turn, turn, (n,), env.device)
        leg = sample_uniform(*spacing, (n,), env.device)
        p = p + torch.stack([leg * torch.cos(heading), leg * torch.sin(heading)], -1)
        env.waypoint_xy[env_ids, k] = p
    env.waypoint_index[env_ids] = 0
    env.waypoint_prev_dist = getattr(env, "waypoint_prev_dist", torch.zeros(env.num_envs, device=env.device))
    env.waypoint_prev_dist[env_ids] = (env.waypoint_xy[env_ids, 0] - env.waypoint_start[env_ids]).norm(dim=-1)
    env.waypoints_reached = getattr(env, "waypoints_reached", torch.zeros(env.num_envs, device=env.device))
    env.waypoints_reached[env_ids] = 0.0


def _ids(env, env_ids) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = env.boat._ALL_INDICES
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)


def place_obstacles(env: "UsvManagerEnv", env_ids) -> None:
    """Reset: use the first n slots (n drawn per world from cfg.obstacles.count), each at a random bearing and a
    distance in cfg.obstacles.ring from the boat's start, random yaw; write the table, then draw the bodies there."""
    from usv_core.world import BOX, CIRCLE
    env_ids = _ids(env, env_ids)
    n = env_ids.numel()
    c, o = env.cfg.obstacles, env.objects
    start = env.sea_offset[env_ids, :2]
    lo, hi = c.count
    used = torch.randint(lo, hi + 1, (n,), device=env.device)
    for k, slot in enumerate(env.obstacle_slots):
        r = sample_uniform(*c.ring, (n,), env.device)
        a = sample_uniform(-math.pi, math.pi, (n,), env.device)
        o.a[env_ids, k] = start + torch.stack([r * torch.cos(a), r * torch.sin(a)], -1)
        o.yaw[env_ids, k] = sample_uniform(-math.pi, math.pi, (n,), env.device)
        o.top[env_ids, k] = slot.top
        o.active[env_ids, k] = k < used
        if slot.kind == "pillar":
            o.kind[env_ids, k] = CIRCLE
            o.radius[env_ids, k] = slot.radius
            o.b[env_ids, k] = 0.0
        else:
            o.kind[env_ids, k] = BOX
            o.radius[env_ids, k] = 0.0
            o.b[env_ids, k] = torch.tensor(slot.half, device=env.device, dtype=o.b.dtype)
    env.place_obstacle_bodies(env_ids)
