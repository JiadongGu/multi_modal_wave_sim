"""TransitPilot in the hardened corridor (usv_core.corridor: quay walls, clutter, fairway intrusions, fair traffic), in the
Mac 6-DOF simulator: obstacles by their exact shapes (exact_obstacles) against the circle approximation T2 uses.

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_transitpilot_corridor.py -q
"""

import math

import torch

from usv_core import (CorridorCfg, CorridorTrafficCfg, DampingCfg, Traffic, TransitPilot, TransitPilotCfg, WorldObjects,
                      build_corridor, corridor_ends, corridor_slots, footprint_outline, place_corridor_traffic)

from .sim6dof import DECIM, DT, EGO, KW, THRUST, Boats


def corridor_scene(n, seed, traffic=True):
    """The boat starts at the voyage origin heading psi0, 7.5 m inside the start end of a full-task channel."""
    g = torch.Generator().manual_seed(seed)
    cfg = CorridorCfg(intrusions=(2, 5))
    tcfg = CorridorTrafficCfg(count=(2, 6), length=12.0, beam=4.0, deck=1.5, p_ferry=0.2, p_jog=0.3)
    psi0 = (torch.rand(n, generator=g, **KW) * 2 - 1) * math.pi
    u = torch.stack([torch.cos(psi0), torch.sin(psi0)], -1)
    origin = -7.5 * u
    objs = WorldObjects(n, corridor_slots(cfg), **KW)
    build_corridor(cfg, objs, torch.arange(n), origin, psi0, g)
    start, goal = corridor_ends(cfg, origin, psi0, inset=7.5)
    tr = Traffic(n, max_vessels=6, max_waypoints=8, **KW)
    if traffic:
        place_corridor_traffic(cfg, tcfg, tr, torch.arange(n), origin, psi0, start, psi0,
                               footprint_outline(EGO.length, EGO.beam).double(), g, objects=objs)
    return psi0, goal, objs, tr


def run(exact, n=24, seed=0, seconds=100.0, traffic=True, code=0, controller=None):
    """(success, collision with an object, collision with traffic) fractions. controller "vo": SafeSpeedPilot."""
    psi0, goal, objs, tr = corridor_scene(n, seed, traffic)
    boats = Boats(n, psi0, torch.full((n,), 2.0, **KW), code, seed)
    if controller == "vo":
        from usv_core import SafeSpeedPilot
        pilot = SafeSpeedPilot(n, boats.geo, DampingCfg(), THRUST, **KW)
    else:
        pilot = TransitPilot(n, boats.geo, DampingCfg(), THRUST, TransitPilotCfg(exact_obstacles=exact), **KW)
    outline = footprint_outline(EGO.length, EGO.beam, n=12, style="ellipse").double()
    done = torch.zeros(n, dtype=torch.bool)
    hit_o = torch.zeros(n, dtype=torch.bool)
    hit_t = torch.zeros(n, dtype=torch.bool)
    for _ in range(int(seconds * 30)):
        boats.step(lambda s: pilot(s, goal, objs, tr, DT * DECIM))
        tr.step(DT * DECIM)
        s = boats.state
        live = ~done & ~hit_o & ~hit_t
        hit_o |= live & (objs.clearance(s.pos, s.quat, outline)[0] < 0)
        hit_t |= live & ~hit_o & (tr.objects().clearance(s.pos, s.quat, outline)[0] < 0)
        done |= live & ~hit_o & ~hit_t & ((goal - s.pos[:, :2]).norm(dim=-1) < 5.0)
    return done.double().mean().item(), hit_o.double().mean().item(), hit_t.double().mean().item()


def test_exact_shapes_get_through_the_hardened_corridor():
    exact = run(True)
    circles = run(False)
    print(f"\\nexact: success {exact[0]:.2f}, hit object {exact[1]:.2f}, hit traffic {exact[2]:.2f}; "
          f"circles: success {circles[0]:.2f}, hit object {circles[1]:.2f}, hit traffic {circles[2]:.2f}")
    assert exact[0] > circles[0] and exact[1] < circles[1]


def test_velocity_obstacle_controller_never_hits_an_object_and_mostly_arrives():
    """SafeSpeedPilot on the same 24 scenes (8 Dec: 83 % arrive, 0 % hit an object, 17 % hit by traffic, mostly
    ferries turning back, which a straight-line traffic prediction cannot foresee)."""
    ok, hit_o, hit_t = run(True, controller="vo")
    print(f"\nvo: success {ok:.2f}, hit object {hit_o:.2f}, hit traffic {hit_t:.2f}")
    assert ok >= 0.75 and hit_o == 0.0
