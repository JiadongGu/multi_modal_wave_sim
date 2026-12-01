"""A plain autopilot for vessels that are not learning (a tanker on passage): hold a speed and a heading.

    commands = autopilot(state)            # [N, 2] (surge, turn) in [-1, 1], the same commands a policy sends

surge = cruise feed-forward + PI on forward speed;  turn = P on heading error - D on yaw rate.
The feed-forward is the command that balances the calm-water drag at the target speed (`cruise_command`), so a
heavy hull started at its cruise speed stays there instead of sagging while the integral term builds up.
Positive turn yaws to port (counter-clockwise seen from above), the TwinThruster convention.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .conventions import BodyState
from .damping import DampingCfg, derived_coefficients
from .hull import HullGeometry
from .propulsion import ThrusterCfg


@dataclass
class AutopilotCfg:
    speed_gain: float = 0.5          # surge command per m/s of speed error
    speed_integral: float = 0.02     # surge command per m/s·s of accumulated speed error
    heading_gain: float = 2.0        # turn command per rad of heading error
    yaw_rate_gain: float = 60.0      # turn command per rad/s of yaw rate (damps the swing of a long hull)


def cruise_command(geometry: HullGeometry, damping: DampingCfg, thruster: ThrusterCfg, speed) -> torch.Tensor:
    """Surge command that balances calm-water surge drag at `speed` [m/s] with both screws ahead."""
    lin, quad = derived_coefficients(geometry, damping)
    u = torch.as_tensor(speed, dtype=torch.float64)
    return ((lin[0] * u + quad[0] * u * u) / (2.0 * thruster.max_thrust)).clamp(-1.0, 1.0)


def yaw_of(quat: torch.Tensor) -> torch.Tensor:
    """Heading [rad] from (x, y, z, w)."""
    x, y, z, w = quat.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Autopilot:
    def __init__(self, num: int, cfg: AutopilotCfg | None = None, device="cpu", dtype=torch.float32):
        self.cfg = cfg or AutopilotCfg()
        kw = {"device": device, "dtype": dtype}
        self.speed = torch.zeros(num, **kw)            # target forward speed [m/s]
        self.heading = torch.zeros(num, **kw)          # target heading [rad]
        self.feedforward = torch.zeros(num, **kw)      # cruise surge command
        self._integral = torch.zeros(num, **kw)

    def set(self, ids, speed, heading, feedforward=0.0) -> None:
        self.speed[ids] = torch.as_tensor(speed, dtype=self.speed.dtype, device=self.speed.device)
        self.heading[ids] = torch.as_tensor(heading, dtype=self.speed.dtype, device=self.speed.device)
        self.feedforward[ids] = torch.as_tensor(feedforward, dtype=self.speed.dtype, device=self.speed.device)
        self._integral[ids] = 0.0

    def __call__(self, state: BodyState, dt: float) -> torch.Tensor:
        c = self.cfg
        e_u = self.speed - state.lin_vel_body[:, 0].to(self.speed)
        # anti-windup: keep the integral's own contribution within the command range
        limit = 1.0 / max(c.speed_integral, 1e-9)
        self._integral = (self._integral + e_u * dt).clamp(-limit, limit)
        surge = self.feedforward + c.speed_gain * e_u + c.speed_integral * self._integral
        err = self.heading - yaw_of(state.quat).to(self.speed)
        err = torch.atan2(torch.sin(err), torch.cos(err))
        turn = c.heading_gain * err - c.yaw_rate_gain * state.ang_vel_body[:, 2].to(self.speed)
        return torch.stack([surge, turn], -1).clamp(-1.0, 1.0)

    def reset(self, ids=None) -> None:
        if ids is None:
            self._integral.zero_()
        else:
            self._integral[ids] = 0.0
