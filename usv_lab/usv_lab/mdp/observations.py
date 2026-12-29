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


WIND_SENSOR_HEIGHT = 3.0                       # [m] above the water: on the arch


def felt_wind(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 2] the wind sensor: air moving past the boat towards its bow and towards its left, the boat's own speed included [10 m/s]."""
    s = env.boat_state()
    if env.windage is not None:
        return env.windage.felt(s, env.sim_time, WIND_SENSOR_HEIGHT) / 10.0
    psi, v = yaw(env), s.lin_vel
    c, sn = torch.cos(psi), torch.sin(psi)
    return -torch.stack([c * v[:, 0] + sn * v[:, 1], -sn * v[:, 0] + c * v[:, 1]], -1) / 10.0


def camera_picture(env: "UsvManagerEnv", size: tuple[int, int] = (48, 64)) -> torch.Tensor:
    """[N, 3, rows, columns] what the boat's camera shows in its scenario, averaged down to `size`, 0 to 1. Give it an observation group of its own."""
    if env.boat_view is None:
        raise ValueError("camera_picture needs a scenario with `boat.camera: training` or `video`")
    return torch.nn.functional.adaptive_avg_pool2d(env.boat_view.rgb.permute(0, 3, 1, 2).float() / 255.0, size)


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


def nearest_obstacles(env: "UsvManagerEnv", k: int = 3) -> torch.Tensor:
    """[N, 3k] the k nearest active obstacles seen from the boat: (centre ahead / 20 m, centre to port / 20 m,
    distance / 20 m), nearest first; the distance is to a pillar's edge but to a pontoon's centre (approximation).
    Unused entries read (5, 0, 5): far ahead."""
    o = env.objects
    n, s = o.a.shape[:2]
    rel = torch.stack([to_body_xy(env, o.a[:, j]) for j in range(s)], 1)               # [N, S, 2]
    edge = (rel.norm(dim=-1) - o.radius).clamp_min(0.0)
    edge = torch.where(o.active, edge, torch.full_like(edge, 1e6))
    order = edge.argsort(dim=1)[:, :k]
    rows = torch.arange(n, device=env.device)[:, None]
    rel_k, edge_k = rel[rows, order], edge[rows, order]
    far = edge_k > 1e5
    rel_k = torch.where(far[..., None], torch.tensor([100.0, 0.0], device=env.device), rel_k)
    edge_k = torch.where(far, torch.full_like(edge_k, 100.0), edge_k)
    return torch.cat([rel_k / 20.0, edge_k[..., None] / 20.0], -1).reshape(n, 3 * k)


def nearest_traffic(env: "UsvManagerEnv", k: int = 2) -> torch.Tensor:
    """[N, 5k] the k nearest active traffic boats seen from the boat, nearest first: centre (ahead, to port) / 20 m,
    velocity relative to the ego (ahead, to port) / 5 m/s, centre distance / 20 m. Unused entries read
    (5, 0, 0, 0, 5): far ahead, keeping pace."""
    tr = env.traffic
    n, m = tr.pos.shape[:2]
    s = env.boat_state()
    psi = yaw(env)
    c, sn = torch.cos(psi)[:, None], torch.sin(psi)[:, None]
    rot = lambda v: torch.stack([c * v[..., 0] + sn * v[..., 1], -sn * v[..., 0] + c * v[..., 1]], -1)
    rel = rot(tr.pos - s.pos[:, None, :2])                                             # [N, M, 2]
    vel = rot(tr.velocity() - s.lin_vel[:, None, :2])
    dist = torch.where(tr.active, rel.norm(dim=-1), torch.full((n, m), 1e6, device=rel.device))
    order = dist.argsort(dim=1)[:, :k]
    rows = torch.arange(n, device=rel.device)[:, None]
    rel_k, vel_k, dist_k = rel[rows, order], vel[rows, order], dist[rows, order]
    far = dist_k > 1e5
    rel_k = torch.where(far[..., None], torch.tensor([100.0, 0.0], device=rel.device), rel_k)
    vel_k = torch.where(far[..., None], torch.zeros_like(vel_k), vel_k)
    dist_k = torch.where(far, torch.full_like(dist_k, 100.0), dist_k)
    return torch.cat([rel_k / 20.0, vel_k / 5.0, dist_k[..., None] / 20.0], -1).reshape(n, 5 * k)
