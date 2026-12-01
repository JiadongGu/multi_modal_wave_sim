"""Rewards: each returns [N], the manager multiplies by its weight and the step time.

Imported by task settings files BEFORE Isaac starts: nothing in usv_lab.mdp may import isaaclab.envs (it loads USD
too early and breaks Kit's libraries; see bug_log 2026-11-30). The env appears only as a type hint.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .observations import course, yaw

if TYPE_CHECKING:
    from usv_lab.tasks.usv_manager_env import UsvManagerEnv



def zero_reward(env: "UsvManagerEnv") -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def track_speed(env: "UsvManagerEnv", sigma: float = 0.5) -> torch.Tensor:
    """1 at the target forward speed, falling off over ~sigma m/s."""
    err = env.boat_state().lin_vel_body[:, 0] - course(env)[:, 0]
    return torch.exp(-(err / sigma) ** 2)


def track_heading(env: "UsvManagerEnv", sigma: float = 0.3) -> torch.Tensor:
    """1 on the target heading, falling off over ~sigma rad (wrapped, so 359 deg and 1 deg are close)."""
    err = course(env)[:, 1] - yaw(env)
    err = torch.atan2(torch.sin(err), torch.cos(err))
    return torch.exp(-(err / sigma) ** 2)


def action_rate(env: "UsvManagerEnv") -> torch.Tensor:
    """Squared change of the command since the last step (smooth throttle and helm)."""
    return (env.action_manager.action - env.action_manager.prev_action).pow(2).sum(-1)


def track_station(env: "UsvManagerEnv", sigma: float = 2.0) -> torch.Tensor:
    """1 on the station target, falling off over ~sigma m."""
    from .observations import station
    d = (station(env)[:, :2] - env.boat_state().pos[:, :2]).norm(dim=-1)
    return torch.exp(-(d / sigma) ** 2)


def station_heading(env: "UsvManagerEnv", sigma: float = 0.5) -> torch.Tensor:
    """1 on the station heading; only counts near the target (within ~3 sigma_pos) so it does not fight the approach."""
    from .observations import station
    t = station(env)
    near = torch.exp(-(((t[:, :2] - env.boat_state().pos[:, :2]).norm(dim=-1)) / 4.0) ** 2)
    e = t[:, 2] - yaw(env)
    e = torch.atan2(torch.sin(e), torch.cos(e))
    return near * torch.exp(-(e / sigma) ** 2)


def waypoint_progress(env: "UsvManagerEnv", reach_radius: float = 4.0, bonus: float = 10.0) -> torch.Tensor:
    """Metres closer to the current waypoint since the last step, plus `bonus` on reaching it (then the next one).
    Stateful: the reward manager calls it once per policy step; events.sample_waypoints resets its memory."""
    from .observations import waypoints
    pts, idx = waypoints(env)
    k = pts.shape[1]
    rows = torch.arange(env.num_envs, device=env.device)
    pos = env.boat_state().pos[:, :2]
    d = (pts[rows, idx.clamp(max=k - 1)] - pos).norm(dim=-1)
    prev = getattr(env, "waypoint_prev_dist", d.clone())
    active = idx < k
    r = torch.where(active, prev - d, torch.zeros_like(d))
    reached = active & (d < reach_radius)
    r = r + bonus * reached.float()
    env.waypoints_reached = getattr(env, "waypoints_reached", torch.zeros_like(d)) + reached.float()
    env.waypoint_index = idx + reached.long()
    new_d = (pts[rows, env.waypoint_index.clamp(max=k - 1)] - pos).norm(dim=-1)
    env.waypoint_prev_dist = torch.where(reached, new_d, d)
    return r


def line_distance(env: "UsvManagerEnv") -> torch.Tensor:
    """[N] metres from the straight line between the previous waypoint (or the start) and the current one."""
    from .observations import waypoints
    pts, idx = waypoints(env)
    k = pts.shape[1]
    rows = torch.arange(env.num_envs, device=env.device)
    b = pts[rows, idx.clamp(max=k - 1)]
    a = torch.where((idx > 0)[:, None], pts[rows, (idx - 1).clamp(min=0)], getattr(env, "waypoint_start", b))
    pos = env.boat_state().pos[:, :2]
    ab = b - a
    t = ((pos - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-6)
    closest = a + t.clamp(0, 1)[:, None] * ab
    return (pos - closest).norm(dim=-1)


def cross_track(env: "UsvManagerEnv", sigma: float = 1.5) -> torch.Tensor:
    """1 on the line between waypoints, falling off over ~sigma m. Do NOT use as a positive per-step reward in a
    task that ends on success: it pays for waiting (bug_log 2026-12-01). Use off_line (a cost) instead."""
    return torch.exp(-(line_distance(env) / sigma) ** 2)


def off_line(env: "UsvManagerEnv", deadband: float = 1.0) -> torch.Tensor:
    """Metres off the line between waypoints beyond a dead band: a COST (give it a negative weight). Zero within
    `deadband` of the line (wave drift wobble is free), so sitting still earns nothing and finishing sooner is better.
    Keep the weight well below progress (~0.1 m per step at 3 m/s): at -0.2 per metre the cost of ordinary drift
    swamped progress and the policy learned to freeze (bug_log 2026-12-01)."""
    return (line_distance(env) - deadband).clamp_min(0.0)


def station_progress(env: "UsvManagerEnv") -> torch.Tensor:
    """Metres closer to the station target since the last step (negative when moving away): a signal from any
    distance, where track_station is ~0 beyond ~5 m. Memory reset by events.sample_station."""
    from .observations import station
    d = (station(env)[:, :2] - env.boat_state().pos[:, :2]).norm(dim=-1)
    prev = getattr(env, "station_prev_dist", None)
    r = (prev - d) if prev is not None else torch.zeros_like(d)
    env.station_prev_dist = d.clone()
    return r
