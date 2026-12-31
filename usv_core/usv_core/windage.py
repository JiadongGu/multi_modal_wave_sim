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
    """Horizontal vectors are complex numbers here (ahead + i left, or x + i y): turning one is a single product. This runs four times a step,
    and on a graphics card the number of operations is the cost."""

    def __init__(self, geometry: HullGeometry, wind, cfg: WindageCfg | None = None) -> None:
        """wind: weather.Wind, or anything with `at(points, t, height)`. cfg None: the areas of the hull's model, if it has one
        (hull_mesh.py), or our ASV's."""
        self.cfg, self.wind, self.com = cfg or getattr(geometry.cfg, "windage", None) or WindageCfg(), wind, geometry.cfg.com

    def _felt(self, state, t, height):
        """(air moving past the boat, ahead + i left; heading, cos + i sin), [N] each."""
        air = self.wind.at(state.pos[:, None], t, height)[:, 0, :2].to(state.pos) - state.lin_vel[:, :2]
        quat = state.quat.clone(memory_format=torch.contiguous_format)                             # a copy: Isaac's own memory is not where complex numbers may lie
        square = torch.view_as_complex(quat.unflatten(-1, (2, 2))) ** 2                             # (x + iy)^2, (z + iw)^2
        heading = torch.sgn(square[:, 0] - square[:, 1].conj())                                    # where the bow points, from above
        return torch.view_as_complex(air.contiguous()) * heading.conj(), heading

    def felt(self, state: BodyState, t, height: float) -> torch.Tensor:
        """[N, 2] how the air moves past the boat at this height over the water: (towards its bow, towards its left) [m/s]."""
        return torch.view_as_real(self._felt(state, t, height)[0].resolve_conj())

    def wrench(self, state: BodyState, ctx: ModelContext) -> Wrench:
        c = self.cfg
        air, heading = self._felt(state, ctx.t, c.side_height)
        speed, across = air.abs().clamp_min(1e-6), c.side * c.side_area                                  # [m/s], [m^2]
        along = torch.where(air.real < 0, c.ahead * c.front_area, c.behind * c.front_area)               # [m^2]
        way = air / speed
        twice = way.real * way.imag                                                                      # sin(2 g) / 2, up to its sign
        push = 0.5 * c.air_density * speed / (1 + (along * (2 * c.delta / across) - 2 * c.delta) * twice**2)
        fx, fy = push * along * air.real, push * across * air.imag
        lever = c.side_ahead - self.com[0] + 0.18 * c.length * (math.pi / 2 - torch.atan2(air.imag.abs(), -air.real))
        force = torch.view_as_real(torch.complex(fx, fy) * heading)
        # about the centre of mass: heel to the lee side, bow up or down
        tilt = torch.view_as_real(torch.complex(fy * (self.com[2] - c.kappa * c.side_height), fx * (c.front_height - self.com[2])) * heading)
        return Wrench(torch.nn.functional.pad(force, (0, 1)), torch.cat([tilt, (lever * fy)[:, None]], -1))
