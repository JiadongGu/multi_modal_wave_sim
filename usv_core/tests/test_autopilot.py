"""Tanker autopilot: holds cruise speed and heading, turns onto a new heading without a big overshoot.

Sailed with a small rigid-body integrator on the CPU (all 6 degrees of freedom, semi-implicit Euler, gravity on)
and the same force model the env uses (buoyancy + damping + twin thrusters), in calm water.
"""

import math

import torch

from usv_core import (Autopilot, AutopilotCfg, BodyState, ColumnBuoyancy, Composite, DampingCfg, FlatWater, HullCfg,
                      HullGeometry, HydroDamping, ModelContext, ThrusterCfg, TwinThruster, WorldObjects, box,
                      cruise_command, footprint_outline, yaw_of)
from usv_core.conventions import body_to_world, world_to_body

TANKER = HullCfg(shape="wigley", length=60.0, beam=10.0, draft=4.0, freeboard=3.0, columns=(16, 4), com=(0.0, 0.0, -0.5))
THRUST = ThrusterCfg(max_thrust=25_000.0)
G = 9.81


def quat_mul(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def sail(heading0, target_heading, seconds, speed=3.0, dt=1 / 120, record_every=120):
    geo = HullGeometry(TANKER)
    model = Composite({"b": ColumnBuoyancy(geo), "d": HydroDamping(geo, DampingCfg()), "t": TwinThruster(geo, THRUST)})
    n = len(heading0)
    h0 = torch.tensor(heading0, dtype=torch.float64)
    quat = torch.stack([torch.zeros(n), torch.zeros(n), torch.sin(h0 / 2), torch.cos(h0 / 2)], -1).double()
    pos = torch.tensor([[0.0, 0.0, TANKER.com[2]]], dtype=torch.float64).repeat(n, 1)
    vel = body_to_world(quat, torch.tensor([[speed, 0.0, 0.0]], dtype=torch.float64).repeat(n, 1))
    omega = torch.zeros(n, 3, dtype=torch.float64)
    inertia = torch.tensor(geo.inertia(), dtype=torch.float64)
    ap = Autopilot(n, AutopilotCfg(), dtype=torch.float64)
    ap.set(slice(None), speed, torch.tensor(target_heading, dtype=torch.float64),
           cruise_command(geo, DampingCfg(), THRUST, speed))
    sea = FlatWater(n, dtype=torch.float64)
    log = []
    for k in range(int(seconds / dt)):
        state = BodyState(pos=pos, quat=quat, lin_vel=vel, ang_vel=omega)
        cmd = ap(state, dt)
        w = model(state, ModelContext(t=k * dt, dt=dt, sea=sea, actions=cmd))
        vel = vel + (w.force / geo.mass + torch.tensor([0.0, 0.0, -G], dtype=torch.float64)) * dt
        wb = world_to_body(quat, omega)
        tb = world_to_body(quat, w.torque)
        wb = wb + (tb - torch.cross(wb, inertia * wb, dim=-1)) / inertia * dt
        omega = body_to_world(quat, wb)
        pos = pos + vel * dt
        quat = quat + 0.5 * quat_mul(torch.cat([omega, torch.zeros(n, 1, dtype=torch.float64)], -1), quat) * dt
        quat = quat / quat.norm(dim=-1, keepdim=True)
        if k % record_every == 0:
            s = BodyState(pos=pos, quat=quat, lin_vel=vel, ang_vel=omega)
            log.append((k * dt, s.lin_vel_body[:, 0].clone(), yaw_of(quat).clone()))
    return log


def test_holds_cruise_speed_and_heading():
    log = sail([0.0, 1.0], [0.0, 1.0], seconds=60.0)
    _, u, yaw = log[-1]
    assert torch.allclose(u, torch.full_like(u, 3.0), atol=0.1)
    assert torch.rad2deg((yaw - torch.tensor([0.0, 1.0], dtype=torch.float64)).abs()).max() < 1.0


def test_turns_the_right_way_and_never_overshoots():
    # The derived yaw damping (bluff-body drag on rotation) makes a 60 m hull turn at only ~0.06 deg/s, far slower
    # than a real ship (0.2-0.5 deg/s; bug_log 2026-11-30). So: the right direction, steadily, no overshoot.
    target = math.radians(20.0)
    log = sail([0.0], [target], seconds=120.0)
    yaws = torch.stack([y for _, _, y in log])[:, 0]
    assert float(yaws[-1]) > math.radians(5.0)
    assert bool((yaws[1:] >= yaws[:-1] - 1e-6).all())                 # always towards the target
    assert float(yaws.max()) < target
    assert float(log[-1][1][0]) > 2.9                                 # still making way at cruise


def test_set_boxes_matches_set_and_moves_with_the_hull():
    a, b = WorldObjects(2, 1), WorldObjects(2, 1)
    a.set(0, [box(3.0, 25.0, 30.0, 5.0, yaw=0.2, top=3.0)])
    a.set(1, [box(-1.0, 4.0, 30.0, 5.0, yaw=-1.0, top=3.0)])
    b.set_boxes(0, torch.tensor([[3.0, 25.0], [-1.0, 4.0]]), torch.tensor([[30.0, 5.0]] * 2),
                torch.tensor([0.2, -1.0]), 3.0)
    pts = torch.tensor([[[0.0, 0.0], [10.0, 18.0]], [[0.0, 0.0], [5.0, -3.0]]])
    assert torch.allclose(a.signed_distance(pts)[0], b.signed_distance(pts)[0])
    outline = footprint_outline(6.1, 2.72)
    pos = torch.tensor([[3.0, 18.0, 0.0], [0.0, -20.0, 0.0]])
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2)
    assert torch.allclose(a.clearance(pos, quat, outline)[0], b.clearance(pos, quat, outline)[0])
    b.set_boxes(0, torch.tensor([[3.0, 40.0], [-1.0, 4.0]]), torch.tensor([[30.0, 5.0]] * 2),
                torch.tensor([0.2, -1.0]), 3.0)                       # world 0: same hull, 15 m further away
    gap_far = b.clearance(pos, quat, outline)[0]
    assert torch.allclose(gap_far[0] - a.clearance(pos, quat, outline)[0][0], torch.tensor(15.0 * math.cos(0.2)), atol=0.01)
    # (the long side faces the boat, turned 0.2 rad, so a 15 m move along y opens the gap by 15 cos 0.2)
