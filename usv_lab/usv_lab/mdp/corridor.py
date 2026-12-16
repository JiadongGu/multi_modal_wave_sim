"""Terms of Usv-Corridor-v0: a harbour channel with quay walls, clutter and lane traffic (usv_core.corridor).

Reset (after reset_boats, which put the boat at its plot centre heading cfg.reset_yaw): the channel is laid out so
the boat starts on its axis `start_inset` metres inside the start end, heading up the channel; the goal sits on the
axis near the far end (mdp.transit goal buffers, so goal_progress / goal_reached / near_miss work unchanged); the
traffic is placed fair to the boat and clear of every object (usv_core.place_corridor_traffic). Per-world curriculum
levels set the clutter, traffic and fairway-intrusion counts, the ferry / overtaker shares and how far up the channel
the goal is (cfg.corridor.levels): PPO seed 1 (8 Dec) never found a 185 m goal from scratch and learned to sit still.

Observations: lidar_stack (the last scans as 40 sector ranges each, env.lidar_stack), previous_action; for the critic
nearest_clutter (edge distances, skipping the two walls) and channel_pose (where the boat is in its channel).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from usv_core import build_corridor, corridor_ends, place_corridor_traffic, yaw_of

from .transit import _goal_buffers, _ids

if TYPE_CHECKING:
    from usv_lab.tasks.usv_manager_env import UsvManagerEnv


def _level_counts(env: "UsvManagerEnv", ids: torch.Tensor):
    """Per-world draws from each world's level row (clutter lo, hi, traffic lo, hi, intrusions lo, hi, p_ferry, p_jog,
    goal distance [m]): (clutter, traffic, intrusions, p_ferry, p_jog, goal distance) [n] each; Nones without levels
    (the config's ranges, the full-length run)."""
    c = env.cfg.corridor
    level = getattr(env, "corridor_level", None)
    if not c.levels or level is None:
        return None, None, None, None, None, None
    rows = torch.tensor(c.levels, device=env.device, dtype=torch.float32)[level[ids]]       # [n, 9]
    draw = lambda lo, hi: (lo + torch.floor((hi - lo + 1) * torch.rand(ids.numel(), device=env.device))).long()
    return (draw(rows[:, 0], rows[:, 1]), draw(rows[:, 2], rows[:, 3]), draw(rows[:, 4], rows[:, 5]),
            rows[:, 6], rows[:, 7], rows[:, 8])


def place_corridor(env: "UsvManagerEnv", env_ids) -> None:
    """Reset: channel, start, goal and traffic of the worlds `env_ids`."""
    ids = _ids(env, env_ids)
    c, n, dev = env.cfg.corridor, ids.numel(), env.device
    _goal_buffers(env)
    if getattr(env, "corridor_origin", None) is None:
        env.corridor_origin = torch.zeros(env.num_envs, 2, device=dev)
        env.corridor_heading = torch.zeros(env.num_envs, device=dev)
    start = env.sea_offset[ids, :2] + (env.boat.data.root_com_pos_w.torch[ids, :2] - env.scene.env_origins[ids, :2])
    heading = yaw_of(env.boat.data.root_link_quat_w.torch[ids])
    u = torch.stack([torch.cos(heading), torch.sin(heading)], -1)
    origin = start - c.start_inset * u
    env.corridor_origin[ids], env.corridor_heading[ids] = origin, heading
    clutter, boats, intrusions, p_ferry, p_jog, goal_dist = _level_counts(env, ids)
    build_corridor(c.channel, env.objects, ids, origin, heading, count=clutter, intrusions=intrusions)
    _, goal = corridor_ends(c.channel, origin, heading, inset=c.goal_inset)
    if goal_dist is not None:                  # a closer goal on the axis at low levels: findable by a beginner
        full = (goal - start).norm(dim=-1)
        goal = start + torch.minimum(goal_dist, full)[:, None] * u
    env.goal_start[ids], env.goal_xy[ids] = start, goal
    env.goal_prev_dist[ids] = (goal - start).norm(dim=-1)
    env.sailed[ids] = 0.0
    if env.traffic is not None:
        h = env.cfg.traffic.hull
        tcfg = c.traffic
        tcfg.length, tcfg.beam, tcfg.deck = h.length, h.beam, h.freeboard
        place_corridor_traffic(c.channel, tcfg, env.traffic, ids, origin, heading, start, heading, env._ego_outline,
                               count=boats, objects=env.objects, p_ferry=p_ferry, p_jog=p_jog)
        env.draw_traffic(ids, env.sim_time)
    if getattr(env, "lidar_stack", None) is not None:
        env.lidar_stack[ids] = float("inf")                   # no scan of this episode yet: reads as "far"
    from .vop import vop_mark_reset
    vop_mark_reset(env, ids)                                  # safe-speed map: rebuilt at once for these worlds


def corridor_levels(env: "UsvManagerEnv", env_ids) -> torch.Tensor:
    """Per-world curriculum over cfg.corridor.levels, decided as each episode ends: up one after reaching the goal
    without touching anything, down one after a collision, a time-out keeps it. Returns the mean level (a tensor)."""
    top = len(env.cfg.corridor.levels) - 1
    if getattr(env, "corridor_level", None) is None:
        env.corridor_level = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        return torch.tensor(0.0, device=env.device)
    ids = _ids(env, env_ids)
    tm = env.termination_manager
    reached = tm.get_term("goal_reached")[ids]
    hit = tm.get_term("hit_obstacle")[ids] | tm.get_term("hit_traffic")[ids]
    lv = env.corridor_level[ids] + (reached & ~hit).long() - hit.long()
    env.corridor_level[ids] = lv.clamp(0, top)
    return env.corridor_level.float().mean()


def corridor_sea_levels(env: "UsvManagerEnv", env_ids, levels: tuple[int, ...] = (2, 3, 4, 5)) -> torch.Tensor:
    """Per-world sea-state curriculum in wind seas (sea_state(code, period="wind"): ECKV-consistent chop), decided as
    each episode ends, before the next sea is drawn (env.resample_sea reads env.sea_level / env.sea_level_cfgs). A world
    starts at levels[0]; it goes up one after a clean arrival while its corridor level is the full task (so it learns
    the channel first, then waves), down one after a collision. The env's sea must be a wind sea too (same number of
    waves). Returns the mean sea state (a tensor)."""
    from usv_core import sea_state
    if getattr(env, "sea_level", None) is None:
        env.sea_level = torch.full((env.num_envs,), levels[0], dtype=torch.long, device=env.device)
        env.sea_level_cfgs = {lv: sea_state(lv, period="wind") for lv in levels}
        return torch.tensor(float(levels[0]), device=env.device)
    ids = _ids(env, env_ids)
    tm = env.termination_manager
    reached = tm.get_term("goal_reached")[ids]
    hit = tm.get_term("hit_obstacle")[ids] | tm.get_term("hit_traffic")[ids]
    lv_c = getattr(env, "corridor_level", None)
    full = (lv_c[ids] == len(env.cfg.corridor.levels) - 1) if lv_c is not None and env.cfg.corridor.levels else \
        torch.ones_like(reached)
    lv = env.sea_level[ids] + (reached & ~hit & full).long() - hit.long()
    env.sea_level[ids] = lv.clamp(levels[0], levels[-1])
    return env.sea_level.float().mean()


# ---------------------------------------------------------------- observations

def lidar_stack(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, H x S] the last H lidar scans (oldest first) as S sector ranges / max_range in [0, 1] (1: nothing seen)."""
    st = getattr(env, "lidar_stack", None)
    if st is None:                                            # before the env set it up (first observation sampling)
        h, s = env.cfg.corridor.lidar_history, env.lidar.num_rays // env.cfg.lidar.channels if env.lidar else 40
        return torch.ones(env.num_envs, h * s, device=env.device)
    r = env.cfg.lidar.max_range
    return (torch.nan_to_num(st, posinf=r).clamp(max=r) / r).reshape(env.num_envs, -1)


def previous_action(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 2] the (surge, turn) command of the last step."""
    return env.action_manager.action.clone()


def nearest_clutter(env: "UsvManagerEnv", k: int = 6, skip: int = 2) -> torch.Tensor:
    """[N, 3k] the k nearest clutter items (object slots from `skip` on: the walls come first) seen from the boat:
    (centre ahead / 20 m, centre to port / 20 m, edge distance / 20 m), nearest first; unused (5, 0, 5). Critic only."""
    from usv_core.world import BOX
    from .observations import to_body_xy
    o, n = env.objects, env.num_envs
    s = o.a.shape[1] - skip
    rel = torch.stack([to_body_xy(env, o.a[:, skip + j]) for j in range(s)], 1)                # [N, S, 2]
    extent = torch.where(o.kind[:, skip:] == BOX, o.b[:, skip:].norm(dim=-1), o.radius[:, skip:])
    edge = (rel.norm(dim=-1) - extent).clamp_min(0.0)
    edge = torch.where(o.active[:, skip:], edge, torch.full_like(edge, 1e6))
    kk = min(k, s)
    order = edge.argsort(dim=1)[:, :kk]
    rows = torch.arange(n, device=env.device)[:, None]
    rel_k, edge_k = rel[rows, order], edge[rows, order]
    far = edge_k > 1e5
    rel_k = torch.where(far[..., None], torch.tensor([100.0, 0.0], device=env.device), rel_k)
    edge_k = torch.where(far, torch.full_like(edge_k, 100.0), edge_k)
    out = torch.cat([rel_k / 20.0, edge_k[..., None] / 20.0], -1).reshape(n, 3 * kk)
    if kk < k:
        pad = torch.tensor([5.0, 0.0, 5.0], device=env.device).repeat(n, k - kk)
        out = torch.cat([out, pad], -1)
    return out


def channel_pose(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 4] where the boat is in its channel: (s / length, t / half width, sin and cos of its heading off the axis).
    Critic only (the policy has to find the walls with its lidar)."""
    c = env.cfg.corridor.channel
    if getattr(env, "corridor_origin", None) is None:
        return torch.zeros(env.num_envs, 4, device=env.device)
    s0 = env.boat_state()
    rel = s0.pos[:, :2] - env.corridor_origin
    h = env.corridor_heading
    along = torch.cos(h) * rel[:, 0] + torch.sin(h) * rel[:, 1]
    across = -torch.sin(h) * rel[:, 0] + torch.cos(h) * rel[:, 1]
    off = yaw_of(s0.quat) - h
    return torch.stack([along / c.length, across / (c.width / 2), torch.sin(off), torch.cos(off)], -1)
