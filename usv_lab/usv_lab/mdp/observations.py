"""Sensing: what a policy can observe (privileged state for now: no sensor noise).

Imported by task settings files BEFORE Isaac starts: nothing in usv_lab.mdp may import isaaclab.envs (it loads USD
too early and breaks Kit's libraries; see bug_log 2026-11-30). The env appears only as a type hint.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from usv_core import world_to_body

if TYPE_CHECKING:
    from usv_lab.tasks.usv_manager_env import UsvManagerEnv



def body_lin_vel(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 3] velocity in the body frame (forward, port, up) [m/s]."""
    return env.boat_state().lin_vel_body


def body_ang_vel(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 3] angular velocity in the body frame [rad/s]."""
    return env.boat_state().ang_vel_body


def gravity_in_body(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 3] unit 'down' vector in the body frame: the boat's tilt."""
    return world_to_body(env.boat.data.root_link_quat_w.torch, env._down)


def actuator_state(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 2] (surge, turn) the actuators deliver now (they lag the command)."""
    return env.actuators.state


def yaw(env: "UsvManagerEnv") -> torch.Tensor:
    """[N] heading [rad] from the orientation (x, y, z, w)."""
    q = env.boat.data.root_link_quat_w.torch
    x, y, z, w = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def course(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 2] target (speed m/s, heading rad), set per episode by events.sample_course (zeros until then)."""
    if getattr(env, "course_target", None) is None:
        env.course_target = torch.zeros(env.num_envs, 2, device=env.device)
    return env.course_target


def course_error(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 3] (forward speed - target speed, sin and cos of the heading error)."""
    target = course(env)
    err = target[:, 1] - yaw(env)
    return torch.stack([env.boat_state().lin_vel_body[:, 0] - target[:, 0], torch.sin(err), torch.cos(err)], -1)


def to_body_xy(env: "UsvManagerEnv", target_xy: torch.Tensor) -> torch.Tensor:
    """[N, 2] a voyage-frame point seen from the boat: (ahead, to port) [m]."""
    s = env.boat_state()
    d = target_xy - s.pos[:, :2]
    psi = yaw(env)
    c, sn = torch.cos(psi), torch.sin(psi)
    return torch.stack([c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]], -1)


def station(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 3] station target (x, y, heading) in the voyage frame, set per episode by events.sample_station."""
    if getattr(env, "station_target", None) is None:
        env.station_target = torch.zeros(env.num_envs, 3, device=env.device)
    return env.station_target


def station_error(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 5] target in the body frame (2, scaled by 1/10 m), distance / 10 m, sin and cos of the heading error."""
    t = station(env)
    rel = to_body_xy(env, t[:, :2])
    e = t[:, 2] - yaw(env)
    return torch.cat([rel / 10.0, rel.norm(dim=-1, keepdim=True) / 10.0, torch.sin(e)[:, None], torch.cos(e)[:, None]], -1)


def waypoints(env: "UsvManagerEnv") -> tuple[torch.Tensor, torch.Tensor]:
    """(points [N, K, 2] voyage frame, index of the current one [N]); set per episode by events.sample_waypoints."""
    if getattr(env, "waypoint_xy", None) is None:
        env.waypoint_xy = torch.zeros(env.num_envs, 1, 2, device=env.device)
        env.waypoint_index = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    return env.waypoint_xy, env.waypoint_index


def waypoint_targets(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 5] current and next waypoint in the body frame (scaled by 1/20 m), and 1 if the current is the last."""
    pts, idx = waypoints(env)
    k = pts.shape[1]
    rows = torch.arange(env.num_envs, device=env.device)
    cur = pts[rows, idx.clamp(max=k - 1)]
    nxt = pts[rows, (idx + 1).clamp(max=k - 1)]
    last = (idx >= k - 1).float()[:, None]
    return torch.cat([to_body_xy(env, cur) / 20.0, to_body_xy(env, nxt) / 20.0, last], -1)
