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
    return ~torch.isfinite(env.boat_state().pos).all(-1)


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
