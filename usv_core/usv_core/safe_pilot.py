"""SafeSpeedPilot: a velocity-obstacle controller on the exact safe-speed labels (safe_speed.py), the plain reference
a VOP-Nav-style policy is compared with (the paper compares ORCA).

    commands = pilot(state, goal_xy, objects, traffic, dt)          # [N, 2] (surge, turn), like TransitPilot

Every `replan` seconds it asks safe_speeds() which (heading, speed) cells touch nothing within `horizon` seconds
(walls, clutter and traffic hulls by their exact shapes, traffic holding course), and picks the safe cell nearest the
preferred velocity (cruise speed straight at the goal), with a small cost for turning away from its current heading.
With no safe cell it slows towards a stop, heading for the goal. The autopilot (the same as TransitPilot's) then
holds that heading and speed. Like TransitPilot it ignores traffic's intentions and does not implement COLREGs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .autopilot import Autopilot, AutopilotCfg, cruise_command, yaw_of
from .conventions import BodyState
from .damping import DampingCfg
from .hull import HullGeometry
from .propulsion import ThrusterCfg
from .safe_speed import SafeSpeedCfg, safe_speeds


@dataclass
class SafeSpeedPilotCfg:
    speed: float = 3.0                  # preferred speed towards the goal [m/s]
    replan: float = 0.5                 # [s] between safe-speed evaluations
    turn_cost: float = 1.0              # [(m/s)^2 per rad] for heading away from the current heading (no dithering)
    # 15 s look-ahead with the acceleration limit: the best of the Mac variants (corridor, 24 scenes, 8 Dec:
    # 10 s instant 75 % / 25 % hit by traffic; + accel 0.4 75 / 21; + horizon 15 83 / 17; 0 % objects in all)
    labels: SafeSpeedCfg = field(default_factory=lambda: SafeSpeedCfg(directions=72, speeds=13, v_max=3.6,
                                                                      horizon=15.0, margin=1.0, accel=0.4))
    pilot: AutopilotCfg = field(default_factory=lambda: AutopilotCfg(speed_gain=0.5, speed_integral=0.05,
                                                                     heading_gain=3.0, yaw_rate_gain=1.0))


class SafeSpeedPilot:
    def __init__(self, num: int, geometry: HullGeometry, damping: DampingCfg, thruster: ThrusterCfg,
                 cfg: SafeSpeedPilotCfg | None = None, device="cpu", dtype=torch.float32):
        self.cfg = cfg or SafeSpeedPilotCfg()
        self.pilot = Autopilot(num, self.cfg.pilot, device=device, dtype=dtype)
        self._hull = (geometry, damping, thruster)
        lab = self.cfg.labels
        if lab.ego_radius == SafeSpeedCfg().ego_radius:                  # default: this hull's bounding circle
            lab.ego_radius = 0.5 * math.hypot(geometry.cfg.length, geometry.cfg.beam)
        self._heading = torch.zeros(num, device=device, dtype=dtype)
        self._speed = torch.zeros(num, device=device, dtype=dtype)
        self._clock = torch.full((num,), math.inf, device=device, dtype=dtype)    # time since the last plan
        self.unsafe = torch.zeros(num, dtype=torch.bool, device=device)            # no safe cell at the last plan

    def reset(self, ids=None) -> None:
        self.pilot.reset(ids)
        if ids is None:
            self._clock.fill_(math.inf)
        else:
            self._clock[ids] = math.inf

    def plan(self, state: BodyState, goal_xy: torch.Tensor, objects=None, traffic=None, rows=None, margin=None):
        """(heading [N], speed [N]) of the chosen safe velocity, for every row."""
        c = self.cfg
        pos, vel = state.pos[:, :2], state.lin_vel[:, :2]
        psi = yaw_of(state.quat)
        ss = safe_speeds(c.labels, pos, vel, psi, objects=objects, traffic=traffic, rows=rows, margin=margin)
        d = goal_xy.to(pos) - pos
        bearing = torch.atan2(d[:, 1], d[:, 0])
        want = min(c.speed, c.labels.v_max)
        pref = want * torch.stack([torch.cos(bearing), torch.sin(bearing)], -1)                   # [N, 2]
        u = torch.stack([torch.cos(ss.angles), torch.sin(ss.angles)], -1)                         # [N, D, 2]
        cell = u[:, :, None, :] * ss.speeds[None, None, :, None]                                  # [N, D, K, 2]
        turn = (torch.remainder(ss.angles - psi[:, None] + math.pi, 2 * math.pi) - math.pi).abs()  # [N, D]
        cost = ((cell - pref[:, None, None]) ** 2).sum(-1) + c.turn_cost * turn[:, :, None] * (ss.speeds > 0)
        cost = torch.where(ss.safe, cost, torch.full_like(cost, math.inf))
        flat = cost.reshape(cost.shape[0], -1)
        best = flat.argmin(-1)
        ok = torch.isfinite(flat.gather(1, best[:, None]))[:, 0]
        di, ki = best // ss.speeds.numel(), best % ss.speeds.numel()
        heading = torch.where(ok, ss.angles.gather(1, di[:, None])[:, 0], bearing)
        speed = torch.where(ok, ss.speeds[ki], torch.zeros_like(bearing))                       # nothing safe: stop
        heading = torch.where(ok & (speed == 0), psi, heading)                                  # stopping: keep heading
        self.unsafe = ~ok
        return heading, speed

    def __call__(self, state: BodyState, goal_xy: torch.Tensor, objects=None, traffic=None, dt: float = 1 / 30,
                 margin=None):
        """margin: [N] extra growth of every shape [m] (wave-aware maps: k sqrt(Hs)); None: the plain map."""
        due = self._clock >= self.cfg.replan
        if bool(due.any()):
            h, v = self.plan(state, goal_xy, objects, traffic, margin=margin)
            self._heading = torch.where(due, h.to(self._heading), self._heading)
            self._speed = torch.where(due, v.to(self._speed), self._speed)
            self._clock = torch.where(due, torch.zeros_like(self._clock), self._clock)
        self._clock = self._clock + dt
        self.pilot.speed, self.pilot.heading = self._speed, self._heading
        self.pilot.feedforward = cruise_command(*self._hull, self._speed).to(self._speed)
        return self.pilot(state, dt)
