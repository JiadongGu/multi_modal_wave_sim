"""Endings: return [N] booleans; time_out marks a truncation, the others a failure.

Imported by task settings files BEFORE Isaac starts: nothing in usv_lab.mdp may import isaaclab.envs (it loads USD
too early and breaks Kit's libraries; see bug_log 2026-11-30). The env appears only as a type hint.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from usv_core import world_to_body

if TYPE_CHECKING:
    from usv_lab.tasks.usv_manager_env import UsvManagerEnv



def capsized(env: "UsvManagerEnv") -> torch.Tensor:
    up_z = -world_to_body(env.boat.data.root_link_quat_w.torch, env._down)[:, 2]
    return up_z < env.cfg.capsize_up_z


def not_finite(env: "UsvManagerEnv") -> torch.Tensor:
    """The physics blew up: a non-finite position or velocity, or one no boat here reaches (> 100 km from the world
    origin, > 100 m/s): such a world is ended before its numbers grow into the observations."""
    s = env.boat_state()
    bad = ~torch.isfinite(s.pos).all(-1) | ~torch.isfinite(s.lin_vel).all(-1)
    return bad | (s.pos.abs() > 1.0e5).any(-1) | (s.lin_vel.norm(dim=-1) > 100.0)


def time_out(env: "UsvManagerEnv") -> torch.Tensor:
    return env.episode_length_buf >= env.max_episode_length - 1          # same rule as the direct env


def touched_vessel(env: "UsvManagerEnv") -> torch.Tensor:
    """The ego's footprint reaches the tanker's hull (no contact physics: the hulls would pass through)."""
    if env.tanker is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env.tanker_gap() < 0.0


def vessel_too_far(env: "UsvManagerEnv", max_distance: float = 80.0) -> torch.Tensor:
    """Ego and tanker centres more than max_distance apart: the scenario is lost (and the tanker leaves its tile)."""
    if env.tanker is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return (env.tanker_state().pos[:, :2] - env.boat_state().pos[:, :2]).norm(dim=-1) > max_distance


def all_waypoints_reached(env: "UsvManagerEnv") -> torch.Tensor:
    """Success: the last waypoint of the chain was reached."""
    if getattr(env, "waypoint_xy", None) is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env.waypoint_index >= env.waypoint_xy.shape[1]


def left_station(env: "UsvManagerEnv", max_distance: float = 40.0) -> torch.Tensor:
    """Failure: more than max_distance from the station target."""
    if getattr(env, "station_target", None) is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return (env.station_target[:, :2] - env.boat_state().pos[:, :2]).norm(dim=-1) > max_distance


def hit_obstacle(env: "UsvManagerEnv") -> torch.Tensor:
    """The ego's footprint reaches an obstacle (distance check against the WorldObjects table; no contact physics)."""
    if getattr(env, "objects", None) is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env.obstacle_gap() < 0.0


def hit_traffic(env: "UsvManagerEnv") -> torch.Tensor:
    """The ego's footprint reaches a traffic boat's hull box (distance check on usv_core.Traffic; no contact physics)."""
    if getattr(env, "traffic", None) is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env.traffic_gap() < 0.0
