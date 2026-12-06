"""Transit through obstacles and traffic (T2): reach a goal 60-100 m away without touching an obstacle or a boat.

Settings read from env.cfg.transit (tasks/transit_cfg.py TransitCfg): distance, bearing, reach_radius,
route_band, route_gap, near_miss.
The goal lies roughly ahead of the boat's start heading, so the traffic encounters (planned on that heading by
TrafficCfg) and the obstacles (placed along the start-goal line) are in the way.

Imported by task settings files BEFORE Isaac starts: nothing here may import isaaclab.envs.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from usv_core import yaw_of

from .observations import yaw

if TYPE_CHECKING:
    from usv_lab.tasks.usv_manager_env import UsvManagerEnv


def _ids(env, env_ids) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = env.boat._ALL_INDICES
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)


def _u(lo_hi, n, device):
    return lo_hi[0] + (lo_hi[1] - lo_hi[0]) * torch.rand(n, device=device)


def _goal_buffers(env: "UsvManagerEnv") -> None:
    """Create the goal buffers on first use: Isaac Lab calls every observation once while building the managers,
    before the first reset has placed a goal (Usv-Transit-v0 crashed on it, bug_log 2026-12-02)."""
    if getattr(env, "goal_xy", None) is None:
        env.goal_xy = torch.zeros(env.num_envs, 2, device=env.device)
        env.goal_start = torch.zeros(env.num_envs, 2, device=env.device)
        env.goal_prev_dist = torch.zeros(env.num_envs, device=env.device)
        env.sailed = torch.zeros(env.num_envs, device=env.device)


def goal_distance(env: "UsvManagerEnv") -> torch.Tensor:
    _goal_buffers(env)
    return (env.goal_xy - env.boat_state().pos[:, :2]).norm(dim=-1)


def nearest_gap(env: "UsvManagerEnv") -> torch.Tensor:
    """[N] smallest gap from the boat's footprint to any obstacle or traffic boat [m] (inf with neither)."""
    gap = torch.full((env.num_envs,), float("inf"), device=env.device)
    if getattr(env, "objects", None) is not None:
        gap = torch.minimum(gap, env.obstacle_gap())
    if getattr(env, "traffic", None) is not None:
        gap = torch.minimum(gap, env.traffic_gap())
    return gap


# ---------------------------------------------------------------- reset

def sample_goal(env: "UsvManagerEnv", env_ids) -> None:
    """After reset_boats: a goal at cfg.transit.distance, within +- cfg.transit.bearing of the start heading."""
    env_ids = _ids(env, env_ids)
    c, n = env.cfg.transit, env_ids.numel()
    _goal_buffers(env)
    psi = yaw_of(env.boat.data.root_link_quat_w.torch[env_ids]) + _u((-c.bearing, c.bearing), n, env.device)
    r = _u(c.distance, n, env.device)
    start = env.sea_offset[env_ids, :2]                       # the boat's voyage position at reset
    env.goal_start[env_ids] = start
    env.goal_xy[env_ids] = start + torch.stack([r * torch.cos(psi), r * torch.sin(psi)], -1)
    env.goal_prev_dist[env_ids] = r
    env.sailed[env_ids] = 0.0


def place_obstacles_on_route(env: "UsvManagerEnv", env_ids) -> None:
    """After sample_goal: the first n obstacle slots (n from cfg.obstacles.count) along the start-goal line, at a
    random fraction of the way, up to cfg.transit.route_band m to either side, and at least cfg.transit.route_gap m
    clear of the start and the goal, and off every traffic boat's course (re-drawn up to cfg.transit.obstacle_tries
    times, else left out). Random yaw."""
    from usv_core.world import BOX, CIRCLE
    env_ids = _ids(env, env_ids)
    n, dev = env_ids.numel(), env.device
    c, t, o = env.cfg.obstacles, env.cfg.transit, env.objects
    start, goal = env.goal_start[env_ids], env.goal_xy[env_ids]
    line = goal - start
    length = line.norm(dim=-1).clamp_min(1e-6)
    along_dir = line / length[:, None]
    side_dir = torch.stack([-along_dir[:, 1], along_dir[:, 0]], -1)
    used = torch.randint(c.count[0], c.count[1] + 1, (n,), device=dev)
    tr = getattr(env, "traffic", None)
    for k, slot in enumerate(env.obstacle_slots):
        lo = (t.route_gap / length).clamp(max=0.5)
        extent = slot.radius if slot.kind == "pillar" else math.hypot(*slot.half)
        todo = k < used
        for _ in range(t.obstacle_tries if tr is not None else 1):
            rows = todo.nonzero(as_tuple=False).squeeze(-1)
            if rows.numel() == 0:
                break
            m = rows.numel()
            frac = lo[rows] + (1 - 2 * lo[rows]) * torch.rand(m, device=dev)
            side = _u((-t.route_band, t.route_band), m, dev)
            cand = start[rows] + frac[:, None] * line[rows] + side[:, None] * side_dir[rows]
            o.a[env_ids[rows], k] = cand
            bad = torch.zeros(m, dtype=torch.bool, device=dev)
            if tr is not None:                   # traffic never steers: keep obstacles off every boat's course
                from usv_core import course_conflicts
                vel = tr.velocity()[env_ids[rows]]
                for j in range(tr.max_vessels):
                    hits = course_conflicts(tr.pos[env_ids[rows], j], vel[:, j], env.cfg.episode_length_s,
                                            float(tr.half_length[0, j]), obstacles=(
                                                cand[:, None], torch.full((m, 1), extent, device=dev),
                                                torch.ones(m, 1, dtype=torch.bool, device=dev)))
                    bad |= hits & tr.active[env_ids[rows], j]
            todo[rows[~bad]] = False
        o.yaw[env_ids, k] = _u((-math.pi, math.pi), n, dev)
        o.top[env_ids, k] = slot.top
        o.active[env_ids, k] = (k < used) & ~todo          # still on a traffic course after the tries: left out
        if slot.kind == "pillar":
            o.kind[env_ids, k] = CIRCLE
            o.radius[env_ids, k] = slot.radius
            o.b[env_ids, k] = 0.0
        else:
            o.kind[env_ids, k] = BOX
            o.radius[env_ids, k] = 0.0
            o.b[env_ids, k] = torch.tensor(slot.half, device=dev, dtype=o.b.dtype)
    env.place_obstacle_bodies(env_ids)


def replace_traffic(env: "UsvManagerEnv", env_ids) -> None:
    """After place_obstacles_on_route: place the traffic again, now that this episode's obstacles are known, so no
    boat's course crosses one (reset_boats placed it before the obstacles moved)."""
    ids = _ids(env, env_ids)
    env.place_traffic(ids, yaw_of(env.boat.data.root_link_quat_w.torch[ids]))


def time_spent(env: "UsvManagerEnv") -> torch.Tensor:
    """1 every step: with a negative weight, a cost for time, so running out the clock is never the safe choice."""
    return torch.ones(env.num_envs, device=env.device)


# ---------------------------------------------------------------- observation

def time_left(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 1] share of the episode still to run (1 at the start, 0 at the time-out). Critic only: a real boat's
    policy has no episode clock."""
    left = (env.max_episode_length - env.episode_length_buf).float() / float(env.max_episode_length)
    return left.clamp(0.0, 1.0)[:, None]


def traffic_level_obs(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 1] each world's traffic curriculum level / top level (0 without a curriculum). Critic only."""
    level = getattr(env, "traffic_level", None)
    levels = getattr(getattr(env.cfg, "traffic", None), "levels", ()) or ()
    if level is None or len(levels) < 2:
        return torch.zeros(env.num_envs, 1, device=env.device)
    return (level.float() / (len(levels) - 1))[:, None]


def sea_hs(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 1] each world's significant wave height / 5 m (0 in flat water). Critic only."""
    state = getattr(env.sea, "sea_state", None)
    if state is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    return (state()["hs"].float().to(env.device) / 5.0).reshape(env.num_envs, 1)


def goal_error(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 3] the goal seen from the boat: (ahead, to port) / 50 m, distance / 50 m."""
    _goal_buffers(env)
    s = env.boat_state()
    d = env.goal_xy - s.pos[:, :2]
    psi = yaw(env)
    c, sn = torch.cos(psi), torch.sin(psi)
    body = torch.stack([c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]], -1)
    return torch.cat([body / 50.0, d.norm(dim=-1, keepdim=True) / 50.0], -1)


# ---------------------------------------------------------------- rewards

def goal_progress(env: "UsvManagerEnv") -> torch.Tensor:
    """Metres closer to the goal since the last step; also adds this step's distance sailed to env.sailed."""
    _goal_buffers(env)
    s = env.boat_state()
    d = (env.goal_xy - s.pos[:, :2]).norm(dim=-1)
    r = env.goal_prev_dist - d
    env.goal_prev_dist = d.clone()
    env.sailed = env.sailed + s.lin_vel[:, :2].norm(dim=-1) * env.step_dt
    return r


def near_miss(env: "UsvManagerEnv") -> torch.Tensor:
    """How far inside cfg.transit.near_miss metres of an obstacle or boat the footprint is (0 when clear)."""
    return (env.cfg.transit.near_miss - nearest_gap(env)).clamp(min=0.0)


# ---------------------------------------------------------------- endings

def goal_reached(env: "UsvManagerEnv") -> torch.Tensor:
    """Success: the boat's centre within cfg.transit.reach_radius of the goal."""
    if getattr(env, "goal_xy", None) is None:              # before the first reset: no goal yet
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return goal_distance(env) < env.cfg.transit.reach_radius



# ---------------------------------------------------------------- traffic curriculum

def traffic_plan(levels, level: torch.Tensor):
    """For each world's level: (boats used [n], passing distance lo [n], hi [n]) from the level table
    (rows: boats lo, boats hi, distance lo, distance hi)."""
    table = torch.tensor(levels, dtype=torch.float32, device=level.device)[level.clamp(0, len(levels) - 1)]
    lo, hi = table[:, 0].long(), table[:, 1].long()
    used = lo + (torch.rand(level.numel(), device=level.device) * (hi - lo + 1).float()).long().clamp_max(hi - lo)
    return used, table[:, 2], table[:, 3]


def traffic_levels(env: "UsvManagerEnv", env_ids) -> torch.Tensor:
    """Per-world traffic curriculum over cfg.traffic.levels, decided as each episode ends (before the next traffic
    is placed). Up one level after reaching the goal without touching anything, down one after any collision;
    a time-out keeps the level. Every world starts at level 0. Returns the mean level (a tensor: skrl logs tensors).
    The evaluation switches curricula off, so it always scores the full task (cfg.traffic.count / cpa)."""
    top = len(env.cfg.traffic.levels) - 1
    if getattr(env, "traffic_level", None) is None:
        env.traffic_level = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        return torch.tensor(0.0, device=env.device)
    ids = _ids(env, env_ids)
    tm = env.termination_manager
    reached = tm.get_term("goal_reached")[ids]
    hit = tm.get_term("hit_obstacle")[ids] | tm.get_term("hit_traffic")[ids]
    lv = env.traffic_level[ids] + (reached & ~hit).long() - hit.long()
    env.traffic_level[ids] = lv.clamp(0, top)
    return env.traffic_level.float().mean()
