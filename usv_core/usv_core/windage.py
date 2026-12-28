"""The push of the wind on the part of the boat above the water.

    model = Composite({..., "wind": Windage(geometry, weather.wind)})

The boat feels the wind at the middle of its side, minus its own motion. Force and turning moment from that by Blendermann's
formulas (1994, J. Wind Eng. Ind. Aerodyn. 51, 339-351), with his row "speed boat", the smallest craft in his table; formulas and
table as printed in the MSS toolbox (github.com/cybergalactic/MSS, LIBRARY/environment/blendermann94.m). g: angle from the bow the air
comes from, q = 1/2 rho V^2, D = 1 - delta / 2 (1 - ahead front / (side area side)) sin(2 g)^2:

    along the boat     q front ahead cos(g) / D            ahead = 0.55 with the wind from the front, 0.60 from behind
    across             q side_area side sin(g) / D         side = 0.90
    where it pushes    0.18 length (90 deg - g) ahead of the side's middle: a wind from ahead turns the bow away, one from behind
                       swings the stern away
    heel               the push across acts at 1.1 times the height of the side's middle

Areas and centres are those of our ASV as drawn (usv_lab/asv_mesh.py; usv_lab/tests/test_scenario_boat.py measures them again), with its
raised bow: the hull of the physics changes nothing here. Not in it: the boat's heel, waves that shelter it, a boat under water, lift
of the wind, other vessels. A boat in a world without wind but with this model still feels the air it drives through.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .autopilot import yaw_of
from .conventions import BodyState, Wrench
from .hull import HullGeometry
from .model import HullModel, ModelContext


@dataclass
class WindageCfg:
    side_area: float = 5.64                      # [m^2] seen from the side, above the still water
    front_area: float = 2.68                     # [m^2] seen from ahead
    side_height: float = 0.535                   # [m] middle of the side area above the still water
    front_height: float = 0.646
    side_ahead: float = 0.03                     # [m] middle of the side area ahead of midship
    length: float = 6.17                         # [m] over all
    side: float = 0.90                           # Blendermann, "speed boat": CD_t
    ahead: float = 0.55                          # CD_l,AF with the wind from ahead
    behind: float = 0.60                         # and from behind
    delta: float = 0.60
    kappa: float = 1.1
    air_density: float = 1.225                   # [kg/m^3] at 15 C


class Windage(HullModel):
    def __init__(self, geometry: HullGeometry, wind, cfg: WindageCfg | None = None) -> None:
        """wind: weather.Wind, or anything with `at(points, t, height)`."""
        self.cfg, self.wind, self.com = cfg or WindageCfg(), wind, geometry.cfg.com

    def felt(self, state: BodyState, t, height: float) -> torch.Tensor:
        """[N, 2] how the air moves past the boat at this height over the water: (towards its bow, towards its left) [m/s]."""
        return self._felt(state, t, height)[0]

    def _felt(self, state, t, height):
        """`felt`, and the cosine and sine of the heading."""
        air = self.wind.at(state.pos[:, None], t, height)[:, 0, :2].to(state.pos) - state.lin_vel[:, :2]
        yaw = yaw_of(state.quat)
        c, s = torch.cos(yaw), torch.sin(yaw)
        return torch.stack([c * air[:, 0] + s * air[:, 1], -s * air[:, 0] + c * air[:, 1]], -1), c, s

    def wrench(self, state: BodyState, ctx: ModelContext) -> Wrench:
        c = self.cfg
        air, cos, sin = self._felt(state, ctx.t, c.side_height)
        ax, ay = air.unbind(-1)
        speed = torch.sqrt(ax * ax + ay * ay).clamp_min(1e-6)
        along = torch.where(ax < 0, c.ahead, c.behind) * c.front_area                                    # [m^2]
        twice = 2 * ax * ay / speed**2                                                                   # sin(2 g), up to its sign
        push = 0.5 * c.air_density * speed / (1 - c.delta / 2 * (1 - along / (c.side * c.side_area)) * twice**2)
        fx, fy = push * along * ax, push * c.side * c.side_area * ay
        lever = c.side_ahead - self.com[0] + 0.18 * c.length * (math.pi / 2 - torch.atan2(ay.abs(), -ax))
        roll = -fy * (c.kappa * c.side_height - self.com[2])                                             # about the centre of mass
        pitch = fx * (c.front_height - self.com[2])
        turn = lambda x, y, z: torch.stack([cos * x - sin * y, sin * x + cos * y, z], -1)
        return Wrench(turn(fx, fy, torch.zeros_like(fx)), turn(roll, pitch, lever * fy))
