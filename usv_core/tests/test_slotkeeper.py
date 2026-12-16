"""SlotKeeper (the refuel baseline): the ego boat holds a slot 25 m off a tanker steaming at 3 m/s, in waves.

Sailed on the CPU with the same force model the env uses (column buoyancy + damping + twin thrusters + actuator
lag), a small 6-DOF semi-implicit integrator at 120 Hz and the controller at 30 Hz, as in Usv-Refuel-v0. The tanker
is scripted (steady course and speed): the slot's own motion is what the controller has to follow.
Success as eval_task.py: within 2 m and 10 deg for >= 90 % of the last 60 s of 90 s.
"""

import math

import torch

from usv_core import (ActuatorCfg, Actuators, BodyState, ColumnBuoyancy, Composite, DampingCfg, HullCfg, HullGeometry,
                      HydroDamping, ModelContext, SineWaveField, SlotKeeper, SlotKeeperCfg, ThrusterCfg, TwinThruster,
                      sea_state, yaw_of)
from usv_core.conventions import body_to_world, world_to_body

EGO = HullCfg(shape="wigley", length=6.10, beam=2.72, draft=0.60, freeboard=0.40, columns=(8, 4), com=(0.0, 0.0, -0.1))
THRUST = ThrusterCfg(max_thrust=1000.0)
G, DT, DECIM = 9.81, 1 / 120, 4
SLOT = (0.0, -25.0)


def quat_mul(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def alongside(cfg=None, code=3, n=32, seconds=90.0, seed=0, hold_s=60.0):
    """Returns (fraction of boats that succeed, mean in-tolerance fraction, RMS slot error [m], RMS heading error
    [deg]) over the last hold_s seconds."""
    torch.manual_seed(seed)
    kw = {"dtype": torch.float64}
    geo = HullGeometry(EGO)
    model = Composite({"b": ColumnBuoyancy(geo), "d": HydroDamping(geo, DampingCfg()), "t": TwinThruster(geo, THRUST)})
    sea = SineWaveField(sea_state(code), n, dtype=torch.float64, seed=seed) if code > 0 else None
    act = Actuators(n, ActuatorCfg(), dtype=torch.float64)
    keeper = SlotKeeper(n, geo, DampingCfg(), THRUST, cfg, dtype=torch.float64)
    psi0 = (torch.rand(n, **kw) * 2 - 1) * math.pi
    c0, s0 = torch.cos(psi0), torch.sin(psi0)
    quat = torch.stack([torch.zeros(n, **kw), torch.zeros(n, **kw), torch.sin(psi0 / 2), torch.cos(psi0 / 2)], -1)
    pos = torch.zeros(n, 3, **kw)
    pos[:, 2] = EGO.com[2]
    u0 = 2.0 + 1.5 * torch.rand(n, **kw)
    vel = torch.stack([u0 * c0, u0 * s0, torch.zeros(n, **kw)], -1)
    omega = torch.zeros(n, 3, **kw)
    inertia = torch.tensor(geo.inertia(), **kw)
    ox, oy = 0.0 + 10.0 * (torch.rand(n, **kw) * 2 - 1), 25.0 + 5.0 * (torch.rand(n, **kw) * 2 - 1)
    tanker = torch.stack([c0 * ox - s0 * oy, s0 * ox + c0 * oy], -1)                 # tanker centre, steaming at psi0
    t_vel = 3.0 * torch.stack([c0, s0], -1)
    slot_off = torch.stack([c0 * SLOT[0] - s0 * SLOT[1], s0 * SLOT[0] + c0 * SLOT[1]], -1)
    from usv_core import FlatWater
    water = sea if sea is not None else FlatWater(n, dtype=torch.float64)
    steps, last = int(seconds / DT), int(hold_s / DT)
    ok_time = torch.zeros(n, **kw)
    sq, sqh = torch.zeros(n, **kw), torch.zeros(n, **kw)
    cmd = torch.zeros(n, 2, **kw)
    for k in range(steps):
        state = BodyState(pos=pos, quat=quat, lin_vel=vel, ang_vel=omega)
        slot = tanker + slot_off
        if k % DECIM == 0:
            cmd = keeper(state, slot, psi0, torch.full((n,), 3.0, **kw), DT * DECIM)
        w = model(state, ModelContext(t=k * DT, dt=DT, sea=water, actions=act.step(cmd, DT)))
        vel = vel + (w.force / geo.mass + torch.tensor([0.0, 0.0, -G], **kw)) * DT
        wb, tb = world_to_body(quat, omega), world_to_body(quat, w.torque)
        wb = wb + (tb - torch.cross(wb, inertia * wb, dim=-1)) / inertia * DT
        omega = body_to_world(quat, wb)
        pos = pos + vel * DT
        quat = quat + 0.5 * quat_mul(torch.cat([omega, torch.zeros(n, 1, **kw)], -1), quat) * DT
        quat = quat / quat.norm(dim=-1, keepdim=True)
        tanker = tanker + t_vel * DT
        if k >= steps - last:
            d = (tanker + slot_off - pos[:, :2]).norm(dim=-1)
            e = torch.atan2(torch.sin(psi0 - yaw_of(quat)), torch.cos(psi0 - yaw_of(quat)))
            ok_time += ((d < 2.0) & (e.abs() < math.radians(10))).double()
            sq += d ** 2
            sqh += e ** 2
    frac = ok_time / last
    return ((frac >= 0.9).double().mean().item(), frac.mean().item(), (sq / last).sqrt().mean().item(),
            math.degrees((sqh / last).sqrt().mean().item()))


def test_holds_the_slot_in_calm_water():
    success, frac, rms, head = alongside(code=0, n=16)
    assert success == 1.0 and rms < 0.5 and head < 2.0, (success, frac, rms, head)


def test_holds_the_slot_in_sea_state_3():
    success, frac, rms, head = alongside(code=3, n=16)
    assert success >= 0.9 and rms < 1.0, (success, frac, rms, head)
