"""A small CPU 6-DOF simulator for controller tests: the env's force model (column buoyancy + damping + twin
thrusters + actuator lag), semi-implicit Euler at 120 Hz, the controller at 30 Hz (as the Isaac env)."""

import math

import torch

from usv_core import (ActuatorCfg, Actuators, AddedMass, BodyState, ColumnBuoyancy, Composite, DampingCfg, FlatWater, HullCfg,
                      HullGeometry, HydroDamping, ModelContext, SineWaveField, ThrusterCfg, TwinThruster, sea_state,
                      without_heave_pitch)
from usv_core.conventions import body_to_world, world_to_body

EGO = HullCfg(shape="wigley", length=6.10, beam=2.72, draft=0.60, freeboard=0.40, columns=(8, 4), com=(0.0, 0.0, -0.1))
THRUST = ThrusterCfg(max_thrust=1000.0)
G, DT, DECIM = 9.81, 1 / 120, 4
KW = {"dtype": torch.float64}


def quat_mul(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


class Boats:
    """n boats (the ego hull unless given) at the origin, heading psi0 [n], moving at u0 [n] m/s, in sea state
    `code` (0: flat). added_mass: with the water's inertia, wave making and slams (an AddedMassCfg)."""

    def __init__(self, n, psi0, u0, code=0, seed=0, hull=EGO, added_mass=None):
        self.n, self.geo = n, HullGeometry(hull)
        drag = DampingCfg() if added_mass is None else without_heave_pitch(self.geo, DampingCfg())
        self.model = Composite({"b": ColumnBuoyancy(self.geo, slanted=added_mass is not None), "d": HydroDamping(self.geo, drag),
                                "t": TwinThruster(self.geo, THRUST)})
        if added_mass is not None:
            self.model = AddedMass(self.geo, self.model, added_mass)
        self.sea = SineWaveField(sea_state(code), n, dtype=torch.float64, seed=seed) if code > 0 else FlatWater(n, **KW)
        self.act = Actuators(n, ActuatorCfg(), **KW)
        self.quat = torch.stack([torch.zeros(n, **KW), torch.zeros(n, **KW), torch.sin(psi0 / 2), torch.cos(psi0 / 2)], -1)
        self.pos = torch.zeros(n, 3, **KW)
        self.pos[:, 2] = hull.com[2]
        self.vel = torch.stack([u0 * torch.cos(psi0), u0 * torch.sin(psi0), torch.zeros(n, **KW)], -1)
        self.omega = torch.zeros(n, 3, **KW)
        self.inertia = torch.tensor(self.geo.inertia(), **KW)
        self.t, self.cmd = 0.0, torch.zeros(n, 2, **KW)

    @property
    def state(self):
        return BodyState(pos=self.pos, quat=self.quat, lin_vel=self.vel, ang_vel=self.omega)

    def step(self, controller):
        """One 1/30 s control step: controller(state) -> commands, then 4 physics substeps."""
        self.cmd = controller(self.state)
        for _ in range(DECIM):
            w = self.model(self.state, ModelContext(t=self.t, dt=DT, sea=self.sea, actions=self.act.step(self.cmd, DT)))
            self.vel = self.vel + (w.force / self.geo.mass + torch.tensor([0.0, 0.0, -G], **KW)) * DT
            wb, tb = world_to_body(self.quat, self.omega), world_to_body(self.quat, w.torque)
            wb = wb + (tb - torch.cross(wb, self.inertia * wb, dim=-1)) / self.inertia * DT
            self.omega = body_to_world(self.quat, wb)
            self.pos = self.pos + self.vel * DT
            self.quat = self.quat + 0.5 * quat_mul(torch.cat([self.omega, torch.zeros(self.n, 1, **KW)], -1), self.quat) * DT
            self.quat = self.quat / self.quat.norm(dim=-1, keepdim=True)
            self.t += DT
