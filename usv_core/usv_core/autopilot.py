"""A plain autopilot for vessels that are not learning (a tanker on passage): hold a speed and a heading.

    commands = autopilot(state)            # [N, 2] (surge, turn) in [-1, 1], the same commands a policy sends

surge = cruise feed-forward + PI on forward speed;  turn = P on heading error - D on yaw rate.
The feed-forward is the command that balances the calm-water drag at the target speed (`cruise_command`), so a
heavy hull started at its cruise speed stays there instead of sagging while the integral term builds up.
Positive turn yaws to port (counter-clockwise seen from above), the TwinThruster convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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


@dataclass
class SlotKeeperCfg:
    along_gain: float = 0.3          # extra speed [m/s] per metre the slot is ahead
    along_integral: float = 0.02     # extra speed per m·s of accumulated along error
    max_closing: float = 1.5         # most the commanded speed may differ from the leader's [m/s]
    lookahead: float = 20.0          # [m] steer for a point this far ahead on the slot's track: 2 m off -> 5.7 deg
    cross_integral: float = 0.01     # [1/s] accumulated cross error added to it: cancels a steady sideways drift
    max_offset: float = 0.5          # most the heading command may differ from the leader's [rad]
    integral_limit: float = 100.0    # [m s] each accumulated error is kept within this
    # Tuned on the 6.1 m ego in Mac simulation (tests/test_slotkeeper.py; bug_log 2026-12-01): heading gain 1.5 left a
    # slow ~35 s sideways swing, 3 settles it; a lookahead under ~15 m oscillates.
    pilot: AutopilotCfg = field(default_factory=lambda: AutopilotCfg(speed_gain=0.5, speed_integral=0.05,
                                                                     heading_gain=3.0, yaw_rate_gain=1.0))


class SlotKeeper:
    """Hold a slot fixed in a moving leader's frame (refuelling alongside a tanker): a plain controller baseline.

        commands = keeper(state, slot_xy, leader_heading, leader_speed, dt)     # [N, 2] (surge, turn)

    Errors are taken in the leader's frame: along (slot ahead of us) and across (slot to port of us).
    speed   = leader speed + PI on the along error (within max_closing)
    heading = leader heading + atan((cross + cross_integral * its integral) / lookahead)   (line of sight)
    An Autopilot (cruise feed-forward + PI on speed, P on heading - D on yaw rate) turns those into commands."""

    def __init__(self, num: int, geometry: HullGeometry, damping: DampingCfg, thruster: ThrusterCfg,
                 cfg: SlotKeeperCfg | None = None, device="cpu", dtype=torch.float32):
        self.cfg = cfg or SlotKeeperCfg()
        self.pilot = Autopilot(num, self.cfg.pilot, device=device, dtype=dtype)
        self._hull = (geometry, damping, thruster)
        self._along = torch.zeros(num, device=device, dtype=dtype)
        self._cross = torch.zeros(num, device=device, dtype=dtype)

    def reset(self, ids=None) -> None:
        ids = slice(None) if ids is None else ids
        self._along[ids] = 0.0
        self._cross[ids] = 0.0
        self.pilot.reset(None if isinstance(ids, slice) else ids)

    def errors(self, state: BodyState, slot_xy: torch.Tensor, leader_heading: torch.Tensor):
        """(along, cross) [N] m: the slot ahead of / to port of the vessel, in the leader's frame."""
        d = slot_xy.to(self._along) - state.pos[:, :2].to(self._along)
        c, s = torch.cos(leader_heading.to(self._along)), torch.sin(leader_heading.to(self._along))
        return c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]

    def __call__(self, state: BodyState, slot_xy: torch.Tensor, leader_heading: torch.Tensor,
                 leader_speed: torch.Tensor, dt: float) -> torch.Tensor:
        c, lim = self.cfg, self.cfg.integral_limit
        along, cross = self.errors(state, slot_xy, leader_heading)
        self._along = (self._along + along * dt).clamp(-lim, lim)
        self._cross = (self._cross + cross * dt).clamp(-lim, lim)
        closing = (c.along_gain * along + c.along_integral * self._along).clamp(-c.max_closing, c.max_closing)
        speed = (leader_speed.to(self._along) + closing).clamp_min(0.0)
        offset = torch.atan((cross + c.cross_integral * self._cross) / c.lookahead).clamp(-c.max_offset, c.max_offset)
        self.pilot.speed = speed
        self.pilot.heading = leader_heading.to(self._along) + offset
        self.pilot.feedforward = cruise_command(*self._hull, speed).to(self._along)
        return self.pilot(state, dt)
