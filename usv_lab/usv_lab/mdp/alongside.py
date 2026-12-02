"""Alongside a moving vessel (T1, refuelling): the 'slot' is a point fixed in the tanker's frame, so it moves and
turns with the tanker. The pieces mirror station keeping, with the station replaced by the slot.

Settings read from env.cfg.alongside (tasks/refuel_cfg.py AlongsideCfg): slot (ahead, to port of the tanker) [m],
tolerance [m], heading_tolerance [rad].

Imported by task settings files BEFORE Isaac starts: nothing here may import isaaclab.envs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from usv_core import yaw_of

from .observations import yaw

if TYPE_CHECKING:
    from usv_lab.tasks.usv_manager_env import UsvManagerEnv


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def slot(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 3] the slot (x, y, heading) in the voyage frame: cfg.alongside.slot in the tanker's frame, tanker heading."""
    t = env.tanker_state()
    psi = yaw_of(t.quat)
    sx, sy = env.cfg.alongside.slot
    c, s = torch.cos(psi), torch.sin(psi)
    xy = t.pos[:, :2] + torch.stack([c * sx - s * sy, s * sx + c * sy], -1)
    return torch.cat([xy, psi[:, None]], -1)


def slot_errors(env: "UsvManagerEnv"):
    """(distance to the slot [N] m, heading error [N] rad (tanker heading - ego heading), relative velocity
    (tanker - ego) [N, 2] m/s, voyage frame)."""
    s, ego = slot(env), env.boat_state()
    d = (s[:, :2] - ego.pos[:, :2]).norm(dim=-1)
    e = _wrap(s[:, 2] - yaw(env))
    rel_v = env.tanker_state().lin_vel[:, :2] - ego.lin_vel[:, :2]
    return d, e, rel_v


def in_slot(env: "UsvManagerEnv") -> torch.Tensor:
    """[N] bool: within cfg.alongside.tolerance of the slot and heading_tolerance of the tanker's heading."""
    c = env.cfg.alongside
    d, e, _ = slot_errors(env)
    return (d < c.tolerance) & (e.abs() < c.heading_tolerance)


# ---------------------------------------------------------------- observation

def alongside_error(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 7] seen from the ego: slot (ahead, to port) / 10 m, heading error sin and cos, tanker velocity relative
    to the ego (ahead, to port) / 3 m/s, gap to the tanker's hull / 25 m."""
    s, ego = slot(env), env.boat_state()
    psi = yaw(env)
    c, sn = torch.cos(psi), torch.sin(psi)
    rot = lambda v: torch.stack([c * v[:, 0] + sn * v[:, 1], -sn * v[:, 0] + c * v[:, 1]], -1)
    _, e, rel_v = slot_errors(env)
    return torch.cat([rot(s[:, :2] - ego.pos[:, :2]) / 10.0, torch.sin(e)[:, None], torch.cos(e)[:, None],
                      rot(rel_v) / 3.0, env.tanker_gap()[:, None] / 25.0], -1)


def base_command(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 2] the baseline controller's (surge, turn) this step, under a residual action (zeros otherwise)."""
    b = getattr(env, "base_command", None)
    return b if b is not None else torch.zeros(env.num_envs, 2, device=env.device)


# ---------------------------------------------------------------- rewards

def slot_progress(env: "UsvManagerEnv") -> torch.Tensor:
    """Metres closer to the slot since the last step (negative when falling away): a signal from any distance."""
    d, _, _ = slot_errors(env)
    prev = getattr(env, "slot_prev_dist", None)
    r = (prev - d) if prev is not None else torch.zeros_like(d)
    env.slot_prev_dist = d.clone()
    return r


def slot_position(env: "UsvManagerEnv", sigma: float = 2.0) -> torch.Tensor:
    """1 on the slot, falling off over ~sigma m."""
    d, _, _ = slot_errors(env)
    return torch.exp(-(d / sigma) ** 2)


def slot_heading(env: "UsvManagerEnv", sigma: float = 0.3) -> torch.Tensor:
    """1 on the tanker's heading; only near the slot (within ~8 m) so it does not fight the approach."""
    d, e, _ = slot_errors(env)
    return torch.exp(-(d / 4.0) ** 2) * torch.exp(-(e / sigma) ** 2)


def slot_speed(env: "UsvManagerEnv", sigma: float = 0.5) -> torch.Tensor:
    """1 when moving with the tanker; only near the slot."""
    d, _, rel_v = slot_errors(env)
    return torch.exp(-(d / 4.0) ** 2) * torch.exp(-(rel_v.norm(dim=-1) / sigma) ** 2)


def slot_hold(env: "UsvManagerEnv") -> torch.Tensor:
    """1 while in the slot (in_slot). Also adds this step to env.slot_time [N] s, which the sea-state curriculum
    and the evaluation read (reset by reset_alongside)."""
    ok = in_slot(env)
    if not hasattr(env, "slot_time"):
        env.slot_time = torch.zeros(env.num_envs, device=env.device)
    env.slot_time += ok.float() * env.step_dt
    return ok.float()


def residual_size(env: "UsvManagerEnv") -> torch.Tensor:
    """Squared size of the policy's correction to the baseline (residual action): keeps it a correction."""
    return env.action_manager.action.pow(2).sum(-1)


def ended_badly(env: "UsvManagerEnv") -> torch.Tensor:
    """1 on the step an episode ends other than by its time limit (touched or lost the tanker, capsized)."""
    return env.termination_manager.terminated.float()


def ended_by(env: "UsvManagerEnv", term: str) -> torch.Tensor:
    """1 on the step the named termination fires. Lets touching the tanker cost more than losing it: with one shared
    penalty, ramming it ended the episode at less cost than falling behind until lost (test_alongside)."""
    return env.termination_manager.get_term(term).float()


# ---------------------------------------------------------------- reset and curriculum

def reset_alongside(env: "UsvManagerEnv", env_ids, start_speed: tuple[float, float] = (2.0, 3.5)) -> None:
    """After reset_boats: the ego already moving ahead at a random speed (screws turning to match), slot buffers
    cleared. Without a running start the tanker opens a gap the ego spends the first seconds closing."""
    from usv_core import cruise_command
    env_ids = torch.as_tensor(env.boat._ALL_INDICES if env_ids is None or isinstance(env_ids, slice) else env_ids,
                              device=env.device, dtype=torch.long)
    n = env_ids.numel()
    u = start_speed[0] + (start_speed[1] - start_speed[0]) * torch.rand(n, device=env.device)
    q = env.boat.data.root_link_quat_w.torch[env_ids]
    psi = yaw_of(q)
    vel = torch.zeros(n, 6, device=env.device)
    vel[:, 0], vel[:, 1] = u * torch.cos(psi), u * torch.sin(psi)
    env.boat.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
    env.actuators.state[env_ids, 0] = cruise_command(env.geo, env.cfg.damping, env.cfg.thruster, u).to(
        env.actuators.state.dtype)
    for name in ("slot_time", "slot_prev_dist"):
        if not hasattr(env, name):
            setattr(env, name, torch.zeros(env.num_envs, device=env.device))
    env.slot_time[env_ids] = 0.0
    if getattr(env, "slot_keeper", None) is not None:
        env.slot_keeper.reset(env_ids)
    d, _, _ = slot_errors(env)
    env.slot_prev_dist[env_ids] = d[env_ids]


def sea_state_levels(env: "UsvManagerEnv", env_ids, levels: tuple[int, ...] = (3, 4, 5, 6), promote: float = 0.6,
                     demote: float = 0.2) -> torch.Tensor:
    """Per-world sea-state curriculum, decided as each episode ends (before the next sea is drawn).

    A world moves up one level when its episode ran to the time limit with the ego in the slot for at least
    `promote` of it; down one when the episode ended early (touched, lost, capsized) or it held the slot less than
    `demote` of the time. Every world starts at the first level. Returns the mean level as a tensor (skrl logs only
    tensors from extras["log"]: a float was silently dropped, bug_log 2026-12-01)."""
    from usv_core import sea_state
    if not hasattr(env, "sea_level"):
        env.sea_level = torch.full((env.num_envs,), levels[0], dtype=torch.long, device=env.device)
        env.sea_level_cfgs = {lv: sea_state(lv) for lv in levels}
        return torch.tensor(float(levels[0]), device=env.device)
    env_ids = torch.as_tensor(env.boat._ALL_INDICES if env_ids is None or isinstance(env_ids, slice) else env_ids,
                              device=env.device, dtype=torch.long)
    ran = env.episode_length_buf[env_ids].float() * env.step_dt
    started = ran > 1.0                                        # skip the very first reset (nothing ran)
    held = getattr(env, "slot_time", torch.zeros(env.num_envs, device=env.device))[env_ids] / ran.clamp_min(1e-6)
    timed_out = env.termination_manager.time_outs[env_ids]
    up = started & timed_out & (held >= promote)
    down = started & ((~timed_out) | (held < demote))
    lo, hi = levels[0], levels[-1]
    lv = env.sea_level[env_ids] + up.long() - down.long()
    env.sea_level[env_ids] = lv.clamp(lo, hi)
    return env.sea_level.float().mean()
