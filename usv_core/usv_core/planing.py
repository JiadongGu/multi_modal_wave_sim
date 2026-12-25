"""Planing: the lift a hull with a cut-off stern gets from running over the water, and the buoyancy it loses.

Used through AddedMass (added_mass.py): `AddedMassCfg(planing=PlaningCfg())` on a hull of shape "planing". The formulas are
Savitsky's (Marine Technology 1(1), 1964) for prismatic hulls, tests from speed coefficient Cv = V / sqrt(g b) 0.6 to 13, trim
tau 2 to 15 deg, mean wetted length lam up to 4 beams b; deadrise B in degrees:

    flat   c = tau^1.1 (0.0120 lam^0.5 + 0.0055 lam^2.5 / Cv^2)            lift / (rho V^2 b^2 / 2)
    V      c - 0.0065 B c^0.6
    centre lam b (0.75 - 1 / (5.21 Cv^2 / lam^2 + 2.39)) ahead of the stern

How they are used
-----------------
The formula adds a part from speed (0.0120) and one from gravity (0.0055). For a boat in waves the second must follow the
water that is there, so it is not taken from the trim but from the buoyancy columns:

    buoyancy   what the columns give, times 0.43 lam^0.42 (at most 1). That is the formula's second part over the true
               buoyancy of the wet prism; the ratio hardly depends on trim, deadrise or speed. The stern and the chines are
               dry, so the pressure there is gone (Shuford 1957 and Zarnick 1978 take one half). It pushes square to the
               keel, not straight up: the part of a hull's drag that grows with trim.
               The stern runs dry only from speed / sqrt(g x its depth) = 2.5 (`DRY_STERN`); below that the loss is taken
               as the square of the speed, as Bernoulli's drop of the water behind it. So a heavy boat that is slow for
               its depth keeps its buoyancy, and there the lift is above Savitsky's formula, on purpose: with the full
               loss a 4.5 t boat sits 14 cm deeper at 4 m/s, and the rise in Fridsma's tests at Froude 0.6 came out worse.
    lift       the formula's first part, with the deadrise rule, at 0.75 lam b ahead of the end of the wet bottom
    lam        wet area of the bottom seen from below / b^2. Water piles up by pi/2 at the sides, as in Savitsky's own rule
               for the chines (Wagner 1932)
    tau        the angle at which water meets the bottom: every section's speed through the moving water, across over along,
               averaged with most weight at the front, where the pressure is. So heave, pitch and waves change the lift.
               The bow's rising keel counts: it meets the water at a steeper angle.

    rolling    a hull that rolls while it planes meets the water at a steeper angle on the side that goes down, by y p / U at y
               to the side. The same lift, spread evenly over the wet breadth w, then resists the roll with
               dlift/dtau w^2 / 12 p / U. Without it boats running before the waves at 10-12 m/s rolled over: the box drag
               in damping.py leaves roll with 5 % of critical damping at any speed.

Not counted twice (this is why it lives in AddedMass): in strip theory the lift of a planing hull is the momentum the water
gets while it passes under it, U d(m v)/dx (Zarnick 1978, DTNSRDC 78/032). Order of things at full planing speed:

    from AddedMass, kept        -m dv/dt and its turning terms at the full speed U; the slam, but only for the part of the
                                wetting that is not the hull's steady passage: m'(h) v dh/dt with dh/dt at a point of the
                                hull, entering only
    replaced by the lift above  the steady passage: -m'(h) v U dh/dx and U v dm/dx
    gone                        the waves made by bobbing, the stern's share of the momentum (the flow leaves its edge)

The two sets of forces are blended with a smooth step between volume Froude numbers (speed / sqrt(g x cube root of the volume the
boat displaces)) of 0.85 and 1.0: a common rule of thumb has planing hulls leave the displacement range at about 1. For hulls 5 beams long
that is Froude 0.31-0.44 on length, and for a 6.1 m, 4.5 t workboat 3.4-4.0 m/s; below it nothing here acts. The numbers were
chosen on Fridsma's calm-water tests (report 1275): strip theory alone, carried on to Froude 0.42, tips a light stern-heavy
hull over backwards. A boat with its deck under water does not plane: the blend goes back to 0 as the water over it reaches the
hull's own height. No lift at zero or negative angle.

Against Fridsma's towing tank (24 hulls, calm water, Froude 0.6-1.8): trim within 12 % typically, the rise 0.01-0.03 beam low, as
Savitsky's own method is; in regular head waves the motions near resonance are too small above Froude 1, and our hulls do not
porpoise where seven of his did. A blind comparison with footage of one small inflatable failed: in waves that pitch it like the
real one our boat sits 11 deg bow up and none of its bow slams fell on the real splashes. Use it for trim and rise in calm water;
its slams in waves are not proven. Its drag is too low: at Froude 1.8 by a fifth for his heavy hulls and by half for the light
ones, at Froude 0.6 by half for the heavy ones; near Froude 0.9-1.2 it is within a sixth on average.

Left out: side forces and heeling moments of planing, spray drag, steps, trim tabs. Over 15 deg the lift grows as sin(2 tau).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .conventions import Wrench
from .hull import HullGeometry


# speed / sqrt(g x depth of the stern) from which the water leaves the stern dry (Robards & Doctors 2003, Starke et al. 2007, as
# quoted by Korkmaz et al. 2022, Ocean Engineering 266, 112590)
DRY_STERN = 2.5


@dataclass
class PlaningCfg:
    """froude   volume Froude numbers between which the forces go over from AddedMass's to planing's"""

    froude: tuple[float, float] = (0.85, 1.0)


def savitsky(cv: float, tau: float, lam: float, deadrise: float) -> tuple[float, float]:
    """(lift / (rho V^2 b^2 / 2), centre ahead of the stern / (lam b)): the formulas above, whole. For checks."""
    c = tau**1.1 * (0.0120 * lam**0.5 + 0.0055 * lam**2.5 / cv**2)
    return c - 0.0065 * deadrise * c**0.6, 0.75 - 1 / (5.21 * cv**2 / lam**2 + 2.39)


class PlaningLift:
    """The forces above for one hull. `x` [S]: where its sections are, from the CoM; `dx` their length."""

    def __init__(self, geometry: HullGeometry, cfg: PlaningCfg, x, dx: float):
        c = geometry.cfg
        if c.shape != "planing":
            raise ValueError('planing needs a hull with a cut-off stern: HullCfg(shape="planing")')
        self.geo, self.cfg, self.dx = geometry, cfg, dx
        self.unit_speed = math.sqrt(c.gravity * geometry.volume ** (1 / 3))
        self.height = c.draft + c.freeboard
        self.lever = geometry.center_of_buoyancy[2] - c.com[2]
        self.roll_inertia = geometry.inertia()[0]

    def share(self, ahead: torch.Tensor, over: torch.Tensor) -> torch.Tensor:
        """[N, 1] 0: AddedMass alone, 1: planing."""
        lo, hi = self.cfg.froude
        s = ((ahead.mean(-1, keepdim=True) / self.unit_speed - lo) / (hi - lo)).clamp(0.0, 1.0)
        return s * s * (3 - 2 * s) * (1 - over.amax(-1, keepdim=True) / self.height).clamp_min(0.0)

    def lift(self, lam: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """The formula's part from speed, over rho V^2 b^2 / 2; tau in radians."""
        flat = 0.0120 * lam**0.5 * torch.rad2deg(tau) ** 1.1
        return (flat - 0.0065 * self.geo.cfg.deadrise * flat**0.6).clamp_min(0.0)

    def __call__(self, P, k, h, ahead, v, roll, dt: float, buoyancy: Wrench, axes) -> tuple[Wrench, torch.Tensor]:
        """What to add to the forces of buoyancy, and the share of the buoyancy that is left [N, 1].

        P the share above; h water height over the keel [N, S]; ahead, v speeds of the sections through the water, along
        and square to the keel [N, S]; roll its rate [N, 1]; axes [N, 3, 3] body to world."""
        c, (axis_x, pitch_axis, up) = self.geo.cfg, axes.unbind(-1)
        b = c.beam
        # wet bottom: each section's share of a beam, times its length, in beams. Sections run from the stern to the bow
        wet = (math.pi / 2 * h / k["chine_height"]).clamp(max=1.0) * k["wide"] * (self.dx / b)
        lam = wet.sum(-1, keepdim=True).clamp_min(1e-6)
        front = wet.flip(-1).cumsum(-1).flip(-1)                                  # wet length from the front to the section's end
        third = lambda q: (q / lam).clamp_min(0.0) ** (1 / 3)
        weight = third(front) - third(front - wet)                                # load ~ (length from the front)^(-2/3)
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-6)
        down, on = (-v).clamp_min(0.0), ahead.clamp_min(1e-3)
        tau = (weight * torch.atan2(down, on)).sum(-1, keepdim=True)
        low = tau.clamp(max=math.radians(15))
        steep = torch.where(tau > low, torch.sin(2 * tau) / 0.5, 1.0)
        lift = self.lift(lam, low) * steep / torch.cos(low)
        speed2 = (weight * (down * down + on * on)).sum(-1, keepdim=True)
        lift = P * lift * (c.density / 2 * b * b) * speed2                          # [N, 1], square to the keel
        at = (wet * k["x"]).sum(-1, keepdim=True) / lam + 0.25 * lam * b           # 0.75 of the wet length from its aft end

        some = low.clamp_min(math.radians(2))                                      # rolling is resisted at small trim too
        wide = (weight * (wet / self.dx * b).square()).sum(-1, keepdim=True)       # (wet breadth / beam)^2
        resist = P * c.density / 2 * b**4 / 12 * wide * on.mean(-1, keepdim=True) * 1.1 * self.lift(lam, some) / some
        resist = resist * roll / (1 + resist * dt / self.roll_inertia)

        left = (0.43 * lam**0.42).clamp(max=1.0)
        gone = P * (on.square()[:, :1] / (DRY_STERN**2 * c.gravity * h[:, :1].clamp_min(1e-3 * b))).clamp(max=1.0)
        lost = gone * (1 - left)
        square = (buoyancy.force * up).sum(-1, keepdim=True)
        ahead_part = (buoyancy.force * axis_x).sum(-1, keepdim=True)
        along = -gone * ahead_part
        pitch = (buoyancy.torque * pitch_axis).sum(-1, keepdim=True) - self.lever * ahead_part
        force = (lift - lost * square) * up + along * axis_x
        torque = (-at * lift - lost * pitch + self.lever * along) * pitch_axis - resist * axis_x
        return Wrench(force, torque), 1 - lost
