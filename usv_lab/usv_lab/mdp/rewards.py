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
