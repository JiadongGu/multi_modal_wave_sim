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
