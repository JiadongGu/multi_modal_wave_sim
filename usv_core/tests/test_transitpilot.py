"""TransitPilot (the T2 baseline): reach a goal 60-100 m away past obstacles on the route and traffic on planned
encounters, laid out the way Usv-Transit-v0 lays them out, in the Mac 6-DOF simulator (sim6dof.py)."""

import math

import torch

from usv_core import Traffic, TransitPilot, TransitPilotCfg, WorldObjects, encounter, footprint_outline
from usv_core.world import BOX, CIRCLE

from .sim6dof import DECIM, DT, EGO, KW, THRUST, Boats

SLOTS = [("pillar", 1.5, None), ("pontoon", 0, (6.0, 1.5)), ("pillar", 1.0, None), ("pontoon", 0, (4.0, 1.0)),
         ("pillar", 2.0, None), ("pillar", 1.2, None)]
KINDS = ("head_on", "crossing_starboard", "crossing_port", "overtaking")


def scene(n, seed, obstacles=(2, 6), boats=(2, 4)):
    g = torch.Generator().manual_seed(seed)
    u = lambda lo, hi, size=(n,): lo + (hi - lo) * torch.rand(size, generator=g, **KW)
    psi0 = u(-math.pi, math.pi)
    gb = psi0 + u(-0.35, 0.35)
    r = u(60.0, 100.0)
    goal = torch.stack([r * torch.cos(gb), r * torch.sin(gb)], -1)
    obj = WorldObjects(n, len(SLOTS), **KW)
    line, length = goal, r
    along, side_dir = line / length[:, None], torch.stack([-goal[:, 1], goal[:, 0]], -1) / length[:, None]
    used = torch.randint(obstacles[0], obstacles[1] + 1, (n,), generator=g)
    for k, (kind, rad, half) in enumerate(SLOTS):
        lo = (15.0 / length).clamp(max=0.5)
        frac = lo + (1 - 2 * lo) * torch.rand(n, generator=g, **KW)
        obj.a[:, k] = frac[:, None] * line + u(-12.0, 12.0)[:, None] * side_dir
        obj.yaw[:, k] = u(-math.pi, math.pi)
        obj.active[:, k] = k < used
        obj.kind[:, k] = CIRCLE if kind == "pillar" else BOX
        obj.radius[:, k] = rad
        if half:
            obj.b[:, k] = torch.tensor(half, **KW)
    tr = Traffic(n, 4, **KW)
    nb = torch.randint(boats[0], boats[1] + 1, (n,), generator=g)
    for k in range(4):
        kind = torch.randint(len(KINDS), (n,), generator=g)
        t_meet, cpa, sp = u(10.0, 30.0), u(0.0, 12.0) * torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0), u(3.0, 5.0)
        pos, hd = torch.zeros(n, 2, **KW), torch.zeros(n, **KW)
        for i, name in enumerate(KINDS):
            m = kind == i
            if m.any():
                pos[m], hd[m] = encounter(name, torch.zeros(int(m.sum()), 2, **KW), psi0[m], torch.full((int(m.sum()),), 2.5, **KW),
                                          t_meet[m], cpa[m].double(), sp[m])
        tr.set_steady_rows(torch.arange(n), k, pos, hd, sp, length=12.0, beam=4.0, deck=1.5, active=k < nb)
    return psi0, goal, obj, tr


def transit(cfg=None, code=0, n=16, seed=0, seconds=60.0, **kw):
    """(success fraction, collision fraction, mean min gap [m], mean time to goal of the successful [s])."""
    psi0, goal, obj, tr = scene(n, seed, **kw)
    boats = Boats(n, psi0, torch.full((n,), 2.0, **KW), code, seed)
    pilot = TransitPilot(n, boats.geo, __import__("usv_core").DampingCfg(), THRUST, cfg, **KW)
    outline = footprint_outline(EGO.length, EGO.beam, n=12, style="ellipse").double()
    done = torch.zeros(n, dtype=torch.bool)
    hit = torch.zeros(n, dtype=torch.bool)
    t_goal = torch.full((n,), float("nan"), **KW)
    min_gap = torch.full((n,), float("inf"), **KW)
    for k in range(int(seconds * 30)):
        boats.step(lambda s: pilot(s, goal, obj, tr, DT * DECIM))
        tr.step(DT * DECIM)
        s = boats.state
        gap = torch.minimum(obj.clearance(s.pos, s.quat, outline)[0], tr.objects().clearance(s.pos, s.quat, outline)[0])
        live = ~done & ~hit
        min_gap = torch.where(live, torch.minimum(min_gap, gap), min_gap)
        hit |= live & (gap < 0)
        reached = live & ~hit & ((goal - s.pos[:, :2]).norm(dim=-1) < 5.0)
        t_goal = torch.where(reached, torch.full_like(t_goal, (k + 1) / 30), t_goal)
        done |= reached
    ok = done & ~hit
    return (ok.double().mean().item(), hit.double().mean().item(), min_gap[torch.isfinite(min_gap)].mean().item(),
            t_goal[ok].mean().item() if ok.any() else float("nan"))


def test_reaches_an_open_goal():
    success, hit, gap, t = transit(code=0, n=8, obstacles=(0, 0), boats=(0, 0))
    assert success == 1.0 and hit == 0.0 and t < 40.0, (success, hit, gap, t)


def test_passes_a_boat_crossing_from_starboard():
    """The first version (a fixed turn to starboard) turned into these boats: 38 % success."""
    global KINDS
    saved, KINDS = KINDS, ("crossing_starboard",)
    try:
        success, hit, gap, t = transit(code=0, n=16, obstacles=(0, 0), boats=(1, 1))
    finally:
        KINDS = saved
    assert success >= 0.9 and hit <= 0.1, (success, hit, gap, t)


def test_full_scene_in_sea_state_3():
    success, hit, gap, t = transit(code=3, n=16)
    assert success >= 0.7 and hit <= 0.3, (success, hit, gap, t)
