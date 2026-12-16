"""Are some T2 (Usv-Transit-v0) traffic encounters impossible to avoid, whatever the ego does?

What it measures (Mac CPU, plain torch, no Isaac):
  1. Scenes: the traffic placement of UsvManagerEnv.place_traffic (usv_lab/usv_lab/tasks/usv_manager_env.py),
     replicated with usv_core.encounter / course_conflicts and the config values read from the cfg sources with `ast`
     (TrafficCfg defaults, the TransitEnvCfg override, TRAFFIC_LEVELS, the TRAFFIC hull, episode length): per world
     `used` boats, each re-drawn up to `tries` times while its course crosses another boat (obstacles are not checked:
     avoid_obstacles = False in T2), else its slot is left empty. Ego at the origin, heading 0 (reset_boats: at rest,
     random yaw; everything here is rotation invariant, so the ego frame is used). Level 4 = the full task the
     evaluation scores (curriculum None -> TrafficCfg count (2, 4) / cpa (0, 12), the same as row 4).
  2. Per traffic boat: initial hull gap to the ego (ego 12-point ellipse outline vs the traffic hull box, the
     hit_traffic check: WorldObjects.clearance), time to first contact if the ego (a) stays put (kinematic),
     (b) holds course at the planned 2.5 m/s from t = 0 (kinematic), (c) starts from rest under the Autopilot to
     2.5 m/s on its start heading (6-DOF sim, the real start).
  3. Escapes in the Mac 6-DOF sim (usv_core/tests/sim6dof.py: the env force model, 120 Hz physics, 30 Hz control),
     ego from rest, calm water and sea state 3, traffic kinematic (straight, never gives way), contact = clearance < 0
     at any 30 Hz step within the 75 s episode. Core escapes:
        stay      no thrust (drifts)
        ahead     full ahead, helm amidships
        port90    full ahead, hard to port until the heading is 90 deg off, then hold it (P-D on heading)
        stbd90    the same to starboard
        astern    full astern
        pilot     usv_core.TransitPilot (as eval_task --policy autopilot) to a goal 60-100 m within +-20 deg,
                  stopping at the goal (5 m); obstacles left out (only the traffic question here)
     Extra escapes (sensitivity only): port45, stbd45, astern_port, astern_stbd (full astern, hard helm held).
     A boat is UNAVOIDABLE if every core escape touches it, NEAR-unavoidable if exactly one core escape does not.
     The open-loop escapes do not depend on the traffic, so they are simulated once per sea (calm: one run; SS3: a
     pool of sea realisations, scene i sails sea i % pool); TransitPilot runs closed-loop, only on scenes with a boat
     that at most one open-loop escape clears (the others cannot become unavoidable or near-unavoidable).
  4. Fix candidates (not applied to the repo; replicated here as one more re-draw test in the same tries loop, or a
     planning change): minimum start gap, minimum time to contact with a stationary ego, planning with the ego's real
     start (from rest), a minimum closing distance for overtaking (re-draw, or a longer t_meet). For each: unavoidable
     shares left and how the encounter mix changes (kinds, slots dropped, re-draws).

Run:   PYTHONPATH=usv_core python3 tools/analysis/encounter_fairness.py [--quick] [--seed 0]
       (full: ~4,000 level-4 scenes per fix + 1,000 per level 1-3; --quick: a few hundred, ~3 min)
Writes raw CSVs (per boat, per scene, breakdowns) to OUT and a summary CSV to tools/analysis/encounter_summary_<date>.csv
(--quick: the summary goes to OUT too).
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime
import math
import os
import time

import torch

from tests.sim6dof import DECIM, DT, EGO, KW, THRUST, Boats
from usv_core import (Autopilot, DampingCfg, SineWaveField, Traffic, TransitPilot, TransitPilotCfg, WorldObjects,
                      course_conflicts, cruise_command, encounter, footprint_outline, sea_state, yaw_of)
from usv_core.world import BOX

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = "/private/tmp/claude-501/-Users-jiadonggu-gz-ws/87b7044f-d310-4f5a-b94b-4636a25c6f78/scratchpad/encounters"
CTRL_DT = DT * DECIM


# ---------------------------------------------------------------- config, read from the cfg sources

def _cfg_values():
    """TrafficCfg defaults + the T2 override, TRAFFIC_LEVELS, the TRAFFIC hull, T2 episode length and goal ranges,
    read with ast so the numbers here follow the repo (usv_lab cannot be imported without Isaac)."""
    tasks = os.path.join(REPO, "usv_lab", "usv_lab", "tasks")
    tree = lambda f: ast.parse(open(os.path.join(tasks, f)).read())
    lit = lambda node: ast.literal_eval(node)
    base = {}
    for node in ast.walk(tree("usv_manager_env_cfg.py")):
        if isinstance(node, ast.ClassDef) and node.name == "TrafficCfg":
            for s in node.body:
                if isinstance(s, ast.AnnAssign) and s.value is not None:
                    try:
                        base[s.target.id] = lit(s.value)
                    except ValueError:
                        pass
    t2, levels, episode, transit = {}, None, None, {}
    for node in ast.walk(tree("transit_cfg.py")):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "TRAFFIC_LEVELS":
            levels = lit(node.value)
        if isinstance(node, ast.ClassDef) and node.name == "TransitEnvCfg":
            for s in node.body:
                tgt = getattr(s, "target", None) or (s.targets[0] if isinstance(s, ast.Assign) else None)
                name = getattr(tgt, "id", "")
                if name == "episode_length_s":
                    episode = lit(s.value)
                if name == "traffic" and isinstance(s.value, ast.Call):
                    for kw in s.value.keywords:
                        if kw.arg != "levels":
                            t2[kw.arg] = lit(kw.value)
        if isinstance(node, ast.ClassDef) and node.name == "TransitCfg":
            for s in node.body:
                if isinstance(s, ast.AnnAssign) and s.target.id in ("distance", "reach_radius"):
                    transit[s.target.id] = lit(s.value)
    hull = {}
    for node in ast.walk(tree("usv_env_cfg.py")):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "TRAFFIC":
            hull = {kw.arg: lit(kw.value) for kw in node.value.keywords if kw.arg in ("length", "beam", "freeboard")}
    cfg = {**base, **t2}
    need = ("slots", "count", "kinds", "t_meet", "cpa", "speed", "ego_speed", "tries", "avoid_obstacles")
    missing = [k for k in need if k not in cfg]
    if missing or levels is None or episode is None or not hull or "distance" not in transit:
        raise RuntimeError(f"could not read the cfg values: missing {missing}, levels {levels}, episode {episode}")
    if cfg["avoid_obstacles"]:
        raise RuntimeError("T2 now re-draws traffic off obstacles: this replication leaves obstacles out")
    cfg.update(levels=levels, episode=float(episode), hull=hull, goal_distance=transit["distance"],
               reach=transit["reach_radius"], bearing=math.radians(20.0))     # bearing: TransitCfg radians(20)
    return cfg


C = _cfg_values()
HALF = C["hull"]["length"] / 2
HALF_BEAM = C["hull"]["beam"] / 2
STEPS = int(round(C["episode"] / CTRL_DT))                         # 2250 control steps of 1/30 s
OUTLINE = footprint_outline(EGO.length, EGO.beam, n=12, style="ellipse").double()   # as UsvManagerEnv._ego_outline
KINDS = tuple(C["kinds"])
OV = KINDS.index("overtaking")
CORE_OPEN = ("stay", "ahead", "port90", "stbd90", "astern")
EXTRA = ("port45", "stbd45", "astern_port", "astern_stbd")
SIM = CORE_OPEN + EXTRA + ("planned",)                            # 6-DOF open-loop / own-course runs
KIN = ("stay_kin", "plan_kin")                                     # kinematic ego
TRAJ = SIM + KIN


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def ego_quat(yaw):
    z = torch.zeros_like(yaw)
    return torch.stack([z, z, torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)


def slot_clearance(ego_pos, ego_q, tpos, theading, active):
    """[n, S] clearance between each ego footprint (pos [n, 3], quat [n, 4]) and each traffic box of its row
    (tpos [n, S, 2], heading [n, S], active [n, S]): the hit_traffic check, one slot at a time."""
    n, S = tpos.shape[:2]
    o = WorldObjects(n * S, 1, **KW)
    o.kind[:] = BOX
    o.a = tpos.reshape(-1, 1, 2)
    o.b = torch.tensor([HALF, HALF_BEAM], **KW).expand(n * S, 1, 2).clone()
    o.yaw = theading.reshape(-1, 1)
    o.active = active.reshape(-1, 1)
    p = ego_pos[:, None].expand(n, S, ego_pos.shape[-1]).reshape(n * S, -1)
    q = ego_q[:, None].expand(n, S, 4).reshape(n * S, 4)
    return o.clearance(p, q, OUTLINE)[0].reshape(n, S)


# ---------------------------------------------------------------- ego trajectories (traffic-independent)

def simulate_open_loop(pool_sea, P):
    """6-DOF runs of every SIM manoeuvre for P seas (pool_sea None: calm, P = 1).
    Returns pos [M, P, T, 3], yaw-only-free quat [M, P, T, 4], flags dict."""
    M = len(SIM)
    n = M * P
    b = Boats(n, torch.zeros(n, **KW), torch.zeros(n, **KW), 0, 0)
    if pool_sea is not None:
        b.sea = pool_sea.select(torch.arange(P).repeat(M))
        b.pos[:, 2] += b.sea.height(torch.zeros(n, 1, 2, **KW), 0.0)[:, 0]      # on the wave surface, as reset_boats
    name = [SIM[i // P] for i in range(n)]
    base = {"stay": (0, 0), "ahead": (1, 0), "astern": (-1, 0), "astern_port": (-1, 1), "astern_stbd": (-1, -1),
            "port90": (1, 0), "stbd90": (1, 0), "port45": (1, 0), "stbd45": (1, 0), "planned": (0, 0)}
    target = {"port90": math.pi / 2, "stbd90": -math.pi / 2, "port45": math.pi / 4, "stbd45": -math.pi / 4}
    cmd0 = torch.tensor([base[x] for x in name], **KW)
    hold = torch.tensor([x in target for x in name])
    tgt = torch.tensor([target.get(x, 0.0) for x in name], **KW)
    planned = torch.tensor([x == "planned" for x in name])
    ap = Autopilot(n, TransitPilotCfg().pilot, **KW)
    ap.set(slice(None), C["ego_speed"], 0.0, cruise_command(b.geo, DampingCfg(), THRUST, C["ego_speed"]).to(KW["dtype"]))
    g = TransitPilotCfg().pilot

    def ctrl(s):
        cmd = cmd0.clone()
        err = wrap(tgt - yaw_of(s.quat))
        turn = (g.heading_gain * err - g.yaw_rate_gain * s.ang_vel_body[:, 2]).clamp(-1, 1)
        cmd[:, 1] = torch.where(hold, turn, cmd[:, 1])
        return torch.where(planned[:, None], ap(s, CTRL_DT), cmd)

    pos = torch.zeros(n, STEPS, 3, **KW)
    quat = torch.zeros(n, STEPS, 4, **KW)
    min_up = torch.ones(n, **KW)
    for k in range(STEPS):
        b.step(ctrl)
        pos[:, k], quat[:, k] = b.pos, b.quat
        x, y = b.quat[:, 0], b.quat[:, 1]
        min_up = torch.minimum(min_up, 1 - 2 * (x * x + y * y))
    flags = {"nan_rows": int((~torch.isfinite(pos).all(-1).all(-1)).sum()), "capsized_rows": int((min_up < 0.2).sum()),
             "max_tilt_deg": float(torch.rad2deg(torch.acos(min_up.clamp(-1, 1))).max())}
    return pos.reshape(M, P, STEPS, 3), quat.reshape(M, P, STEPS, 4), flags


def kinematic_trajs(P):
    t = torch.arange(1, STEPS + 1, **KW) * CTRL_DT
    stay = torch.zeros(P, STEPS, 3, **KW)
    plan = torch.zeros(P, STEPS, 3, **KW)
    plan[..., 0] = C["ego_speed"] * t
    q = ego_quat(torch.zeros(P, STEPS, **KW))
    return torch.stack([stay, plan]), torch.stack([q, q])


# ---------------------------------------------------------------- scene placement (place_traffic, replicated)

def stationary_ttc(p, h, sp, horizon):
    """Time [s] (30 Hz grid) to first contact with an ego that sits still at the origin, inf if none by horizon."""
    m = p.shape[0]
    v = sp[:, None] * torch.stack([torch.cos(h), torch.sin(h)], -1)
    ttc = torch.full((m,), math.inf, **KW)
    ep, eq = torch.zeros(m, 3, **KW), ego_quat(torch.zeros(m, **KW))
    for k in range(int(round(horizon / CTRL_DT)) + 1):
        t = k * CTRL_DT
        c = slot_clearance(ep, eq, (p + v * t)[:, None], h[:, None], torch.ones(m, 1, dtype=torch.bool))[:, 0]
        ttc = torch.where((c < 0) & torch.isinf(ttc), torch.full_like(ttc, t), ttc)
    return ttc


def place(n, level, gen, fix, lag):
    """Scenes of n worlds at a traffic level (4 = full task). fix: None or a FIXES key. lag(t_meet): metres the real
    (from rest) ego is behind 2.5 t at t_meet. Returns a dict of [n, S] tensors."""
    lo, hi, cpa_lo, cpa_hi = C["levels"][level]
    S, tries, ego_speed = C["slots"], C["tries"], C["ego_speed"]
    used = lo + (torch.rand(n, generator=gen, **KW) * (hi - lo + 1)).long().clamp_max(hi - lo)   # traffic_plan
    out = {k: torch.zeros(n, S, **KW) for k in ("x", "y", "heading", "speed", "t_meet", "cpa")}
    out["kind"] = torch.full((n, S), -1, dtype=torch.long)
    out["draws"] = torch.zeros(n, S, dtype=torch.long)
    out["fix_rejects"] = torch.zeros(n, S, dtype=torch.long)
    out["active"] = torch.zeros(n, S, dtype=torch.bool)
    out["dropped"] = torch.zeros(n, S, dtype=torch.bool)
    out["used"] = used
    placed = []
    zero2 = torch.zeros(n, 2, **KW)
    for k in range(S):
        pos, heading, speed = torch.zeros(n, 2, **KW), torch.zeros(n, **KW), torch.zeros(n, **KW)
        todo = k < used
        for _ in range(tries):
            rows = todo.nonzero(as_tuple=False).squeeze(-1)
            m = rows.numel()
            if m == 0:
                break
            kind = torch.randint(len(KINDS), (m,), generator=gen)
            u = lambda r: r[0] + (r[1] - r[0]) * torch.rand(m, generator=gen, **KW)
            t_meet, sp = u(C["t_meet"]), u(C["speed"])
            cpa = (cpa_lo + (cpa_hi - cpa_lo) * torch.rand(m, generator=gen, **KW)) * torch.where(
                torch.rand(m, generator=gen) < 0.5, -1.0, 1.0)
            if fix and fix.startswith("ov_clamp"):                           # planning change: longer t_meet
                need = float(fix[8:]) / (sp - ego_speed)
                t_meet = torch.where(kind == OV, torch.maximum(t_meet, need), t_meet)
            start = zero2[:m].clone()
            if fix == "real_start":                                          # planning change: ego from rest
                start[:, 0] = -lag(t_meet)
            p_m, h_m = torch.zeros(m, 2, **KW), torch.zeros(m, **KW)
            for i, name in enumerate(KINDS):
                sel = kind == i
                if bool(sel.any()):
                    s = int(sel.sum())
                    p_m[sel], h_m[sel] = encounter(name, start[sel], torch.zeros(s, **KW),
                                                   torch.full((s,), ego_speed, **KW), t_meet[sel], cpa[sel], sp[sel])
            v_m = sp[:, None] * torch.stack([torch.cos(h_m), torch.sin(h_m)], -1)
            others = None
            if placed:
                others = tuple(torch.stack([q[i] for q in placed], 1)[rows] for i in range(4))
            bad = course_conflicts(p_m, v_m, C["episode"], HALF, obstacles=None, others=others)
            fbad = fix_rejects(fix, p_m, h_m, sp, kind, t_meet)
            out["fix_rejects"][rows, k] += (fbad & ~bad).long()
            bad = bad | fbad
            out["draws"][rows, k] += 1
            good = rows[~bad]
            pos[good], heading[good], speed[good] = p_m[~bad], h_m[~bad], sp[~bad]
            out["kind"][good, k] = kind[~bad]
            out["t_meet"][good, k], out["cpa"][good, k] = t_meet[~bad], cpa[~bad]
            todo[good] = False
        active = (k < used) & ~todo
        out["active"][:, k], out["dropped"][:, k] = active, (k < used) & todo
        out["x"][:, k], out["y"][:, k], out["heading"][:, k], out["speed"][:, k] = pos[:, 0], pos[:, 1], heading, speed
        vel = speed[:, None] * torch.stack([torch.cos(heading), torch.sin(heading)], -1)
        placed.append((pos, vel, torch.full((n,), HALF, **KW), active))
    out["kind"][~out["active"]] = -1
    return out


FIXES = {
    "baseline": "place_traffic as is",
    "gap12": "re-draw if the start hull gap to the ego < 12 m (1 traffic length)",
    "gap24": "re-draw if the start hull gap < 24 m (2 traffic lengths)",
    "ttc10_still": "re-draw if a still ego is touched within 10 s",
    "real_start": "plan the meeting at where the from-rest ego (Autopilot to 2.5 m/s) really is at t_meet",
    "ov_redraw25": "re-draw overtaking boats whose closing distance (v - 2.5) t_meet < 25 m",
    "ov_redraw40": "the same with 40 m",
    "ov_clamp25": "overtaking: t_meet = max(t_meet, 25 m / (v - 2.5)) (no re-draw)",
    "ov_clamp40": "the same with 40 m",
}


def fix_rejects(fix, p, h, sp, kind, t_meet):
    m = p.shape[0]
    if fix in ("gap12", "gap24"):
        gap = slot_clearance(torch.zeros(m, 3, **KW), ego_quat(torch.zeros(m, **KW)), p[:, None], h[:, None],
                             torch.ones(m, 1, dtype=torch.bool))[:, 0]
        return gap < (12.0 if fix == "gap12" else 24.0)
    if fix == "ttc10_still":
        return stationary_ttc(p, h, sp, 10.0) <= 10.0
    if fix and fix.startswith("ov_redraw"):
        return (kind == OV) & ((sp - C["ego_speed"]) * t_meet < float(fix[9:]))
    return torch.zeros(m, dtype=torch.bool)


# ---------------------------------------------------------------- contacts

REACH = math.hypot(HALF, HALF_BEAM) + EGO.length / 2 + 0.05   # centres farther apart than this cannot touch


def contacts(sc, traj_pos, traj_quat, pidx):
    """First contact time [M, n, S] (inf: none in the episode) of each trajectory against each boat.
    traj [M, P, T, ...]; scene i uses pool row pidx[i]. Exact clearance only where the centres are within REACH."""
    M = traj_pos.shape[0]
    n, S = sc["x"].shape
    p0 = torch.stack([sc["x"], sc["y"]], -1)
    v = sc["speed"][..., None] * torch.stack([torch.cos(sc["heading"]), torch.sin(sc["heading"])], -1)
    first = torch.full((M, n, S), math.inf, **KW)
    act = sc["active"].expand(M, n, S)
    hd = sc["heading"].expand(M, n, S)
    for k in range(STEPS):
        t = (k + 1) * CTRL_DT
        ep = traj_pos[:, pidx, k]                                   # [M, n, 3]
        tp = p0 + v * t                                             # [n, S, 2]
        d = (tp[None] - ep[:, :, None, :2]).norm(dim=-1)            # [M, n, S]
        cand = (act & (d < REACH) & torch.isinf(first)).nonzero(as_tuple=True)
        if cand[0].numel() == 0:
            continue
        mi, ni, si = cand
        c = slot_clearance(ep[mi, ni], traj_quat[mi, pidx[ni], k], tp[ni, si][:, None], hd[mi, ni, si][:, None],
                           torch.ones(mi.numel(), 1, dtype=torch.bool))[:, 0]
        hit = c < 0
        first[mi[hit], ni[hit], si[hit]] = t
    return first


def run_pilot(sc, rows, pool_sea, pidx, gen):
    """TransitPilot closed-loop on scenes `rows`: first contact time per boat [r, S] before reaching the goal,
    goal time [r], flags."""
    r = rows.numel()
    S = sc["x"].shape[1]
    first = torch.full((r, S), math.inf, **KW)
    if r == 0:
        return first, torch.zeros(0, **KW), {"nan_rows": 0, "capsized_rows": 0}
    b = Boats(r, torch.zeros(r, **KW), torch.zeros(r, **KW), 0, 0)
    if pool_sea is not None:
        b.sea = pool_sea.select(pidx[rows])
        b.pos[:, 2] += b.sea.height(torch.zeros(r, 1, 2, **KW), 0.0)[:, 0]
    tr = Traffic(r, S, **KW)
    for k in range(S):
        tr.set_steady_rows(torch.arange(r), k, torch.stack([sc["x"][rows, k], sc["y"][rows, k]], -1),
                           sc["heading"][rows, k], sc["speed"][rows, k], length=2 * HALF, beam=2 * HALF_BEAM,
                           deck=C["hull"]["freeboard"], active=sc["active"][rows, k])
    gb = (torch.rand(r, generator=gen, **KW) * 2 - 1) * C["bearing"]
    dist = C["goal_distance"][0] + (C["goal_distance"][1] - C["goal_distance"][0]) * torch.rand(r, generator=gen, **KW)
    goal = torch.stack([dist * torch.cos(gb), dist * torch.sin(gb)], -1)
    pilot = TransitPilot(r, b.geo, DampingCfg(), THRUST, None, **KW)
    t_goal = torch.full((r,), math.inf, **KW)
    min_up = torch.ones(r, **KW)
    for k in range(STEPS):
        t = (k + 1) * CTRL_DT
        b.step(lambda s: pilot(s, goal, None, tr, CTRL_DT))
        tr.step(CTRL_DT)
        live = torch.isinf(t_goal)
        c = slot_clearance(b.pos, b.quat, tr.pos, tr.heading, tr.active)
        first = torch.where((c < 0) & torch.isinf(first) & live[:, None], torch.full_like(first, t), first)
        reached = live & ((goal - b.pos[:, :2]).norm(dim=-1) < C["reach"])
        t_goal = torch.where(reached, torch.full_like(t_goal, t), t_goal)
        x, y = b.quat[:, 0], b.quat[:, 1]
        min_up = torch.minimum(min_up, 1 - 2 * (x * x + y * y))
        if k % 30 == 29:          # stop early once every row is at its goal, or every boat is touched or gone by
            rel_p = tr.pos - b.pos[:, None, :2]
            rel_v = tr.velocity() - b.vel[:, None, :2]
            gone = ((rel_p * rel_v).sum(-1) > 0) & (rel_p.norm(dim=-1) > 40.0)
            settled = ~tr.active | ~torch.isinf(first) | gone
            if bool((~torch.isinf(t_goal) | settled.all(-1)).all()):
                break
    flags = {"nan_rows": int((~torch.isfinite(b.pos).all(-1)).sum()), "capsized_rows": int((min_up < 0.2).sum()),
             "steps": k + 1, "reached_goal": int((~torch.isinf(t_goal)).sum()), "rows": r}
    return first, t_goal, flags


# ---------------------------------------------------------------- one evaluation

def evaluate(sc, sea_name, traj, pidx, pool_sea, gen, log):
    """Per-boat results for scenes sc in one sea: dict of [n, S] tensors."""
    pos, quat = traj
    t0 = time.time()
    first = contacts(sc, pos, quat, pidx)
    res = {f"ttc_{name}": first[i] for i, name in enumerate(TRAJ)}
    open_ok = sum(torch.isinf(res[f"ttc_{x}"]).long() for x in CORE_OPEN)
    need = ((open_ok <= 1) & sc["active"]).any(-1)
    rows = need.nonzero(as_tuple=False).squeeze(-1)
    t1 = time.time()
    tp_first, t_goal, flags = run_pilot(sc, rows, pool_sea, pidx, gen)
    ttc_pilot = torch.full_like(first[0], math.nan)
    ttc_pilot[rows] = tp_first
    res["ttc_pilot"] = ttc_pilot
    pilot_ok = torch.where(torch.isnan(ttc_pilot), torch.ones_like(open_ok), torch.isinf(ttc_pilot).long())
    res["n_core_ok"] = open_ok + pilot_ok
    res["n_ext_ok"] = res["n_core_ok"] + sum(torch.isinf(res[f"ttc_{x}"]).long() for x in EXTRA)
    res["pilot_run"] = need[:, None].expand_as(open_ok)
    res["pilot_goal"] = torch.full((sc["x"].shape[0],), math.nan, **KW)
    res["pilot_goal"][rows] = t_goal
    log(f"    [{sea_name}] contacts {t1 - t0:.0f} s, TransitPilot on {rows.numel()} scenes {time.time() - t1:.0f} s, "
        f"pilot flags {flags}")
    res["_pilot_flags"] = flags
    return res


# ---------------------------------------------------------------- tables

def bins_of(x, edges):
    labels = [f"{edges[i]:g}-{edges[i + 1]:g}" for i in range(len(edges) - 1)]
    idx = torch.bucketize(x, torch.tensor(edges[1:-1], **KW), right=False)
    return [labels[i] for i in idx.tolist()]


def boat_rows(sc, res, level, sea, fix):
    act = sc["active"]
    w, s = act.nonzero(as_tuple=True)
    p0 = torch.stack([sc["x"], sc["y"]], -1)
    gap0 = slot_clearance(torch.zeros(w.numel(), 3, **KW), ego_quat(torch.zeros(w.numel(), **KW)),
                          p0[w, s][:, None], sc["heading"][w, s][:, None], torch.ones(w.numel(), 1, dtype=torch.bool))[:, 0]
    rows = []
    for j in range(w.numel()):
        i, k = int(w[j]), int(s[j])
        r = {"level": level, "sea": sea, "fix": fix, "scene": i, "slot": k, "kind": KINDS[int(sc["kind"][i, k])],
             "t_meet": round(float(sc["t_meet"][i, k]), 3), "speed": round(float(sc["speed"][i, k]), 3),
             "cpa": round(float(sc["cpa"][i, k]), 3), "x0": round(float(sc["x"][i, k]), 2),
             "y0": round(float(sc["y"][i, k]), 2), "gap0": round(float(gap0[j]), 3)}
        for name in TRAJ + ("pilot",):
            v = float(res[f"ttc_{name}"][i, k])
            r[f"ttc_{name}"] = "" if math.isnan(v) else ("inf" if math.isinf(v) else round(v, 3))
        r["n_core_ok"], r["n_ext_ok"] = int(res["n_core_ok"][i, k]), int(res["n_ext_ok"][i, k])
        r["unavoidable"] = int(r["n_core_ok"] == 0)
        r["near"] = int(r["n_core_ok"] == 1)
        r["unavoidable_ext"] = int(r["n_ext_ok"] == 0)
        rows.append(r)
    return rows


def scene_stats(sc, res):
    act = sc["active"]
    un = ((res["n_core_ok"] == 0) & act).any(-1)
    near = ((res["n_core_ok"] <= 1) & act).any(-1)
    un_ext = ((res["n_ext_ok"] == 0) & act).any(-1)
    return un, near, un_ext


def med(vals):
    v = sorted(float(x) for x in vals if x not in ("", "inf"))
    return round(v[len(v) // 2], 2) if v else "n/a"


def share(num, den):
    return round(num / den, 5) if den else math.nan


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scenes", type=int, default=None, help="level-4 scenes per fix (default 4000, quick 300)")
    ap.add_argument("--level_scenes", type=int, default=None, help="scenes per level 1-3 (default 1000, quick 150)")
    ap.add_argument("--pool", type=int, default=None, help="SS3 sea realisations (default 64, quick 8)")
    ap.add_argument("--fixes", default=",".join(FIXES))
    args = ap.parse_args()
    n4 = args.scenes or (300 if args.quick else 4000)
    n13 = args.level_scenes or (150 if args.quick else 1000)
    P = args.pool or (8 if args.quick else 64)
    fixes = [f for f in args.fixes.split(",") if f]
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    T0 = time.time()
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"cfg read from the repo: { {k: C[k] for k in ('count', 'kinds', 't_meet', 'cpa', 'speed', 'ego_speed', 'tries', 'slots', 'episode', 'hull')} }")
    log(f"levels: {C['levels']}; scenes: level 4 {n4} per fix, levels 1-3 {n13}; SS3 pool {P}; seed {args.seed}")

    # ego trajectories
    trajs, flags = {}, {}
    pool_sea = SineWaveField(sea_state(3), P, dtype=torch.float64, seed=args.seed + 1000)
    for sea, ps, pp in (("calm", None, 1), ("ss3", pool_sea, P)):
        t = time.time()
        pos, quat, fl = simulate_open_loop(ps, pp)
        kp, kq = kinematic_trajs(pp)
        trajs[sea] = (torch.cat([pos, kp]), torch.cat([quat, kq]))
        flags[sea] = fl
        log(f"open-loop 6-DOF runs [{sea}] ({len(SIM)} manoeuvres x {pp} seas): {time.time() - t:.0f} s, flags {fl}")

    # what the open-loop runs do (calm): speed and position at a few times
    pos_c = trajs["calm"][0]
    ref = []
    for i, name in enumerate(SIM):
        row = {"manoeuvre": name}
        for tt in (2, 4, 6, 10, 20, 30):
            k = int(round(tt / CTRL_DT)) - 1
            row[f"x@{tt}s"], row[f"y@{tt}s"] = round(float(pos_c[i, 0, k, 0]), 2), round(float(pos_c[i, 0, k, 1]), 2)
        v_end = (pos_c[i, 0, -1, :2] - pos_c[i, 0, -31, :2]).norm() / (30 * CTRL_DT)
        row["speed_end"] = round(float(v_end), 2)
        ref.append(row)
        log(f"  calm {name:12s} " + " ".join(f"({row[f'x@{tt}s']:6.1f},{row[f'y@{tt}s']:6.1f})@{tt}s" for tt in (2, 4, 6, 10, 20))
            + f"  end speed {row['speed_end']} m/s")
    write_csv(os.path.join(OUT, "manoeuvres_calm.csv"), ref)
    iplan = SIM.index("planned")
    xs = pos_c[iplan, 0, :, 0]
    tgrid = torch.arange(1, STEPS + 1, **KW) * CTRL_DT

    def lag(t_meet):
        k = (t_meet / CTRL_DT).round().long().clamp(1, STEPS) - 1
        return (C["ego_speed"] * t_meet - xs[k]).clamp_min(0.0)

    log("  real-start lag behind 2.5 t (calm, Autopilot from rest): "
        + ", ".join(f"{tt} s: {float(lag(torch.tensor([float(tt)], **KW))[0]):.2f} m" for tt in (5, 10, 20, 30)))

    all_boats, scene_rows, summary = [], [], []
    runs = [(lv, "baseline", n13) for lv in (1, 2, 3)] + [(4, f, n4) for f in fixes]
    sets = []
    for level, fix, n in runs:
        gen = torch.Generator().manual_seed(args.seed * 7919 + level)      # same seed per level: fixes comparable
        t = time.time()
        sets.append(place(n, level, gen, None if fix == "baseline" else fix, lag))
        log(f"level {level} fix {fix}: placed {n} scenes in {time.time() - t:.1f} s")
    # every scene set in one batch per sea (the per-step cost is mostly fixed overhead)
    keys = [k for k in sets[0] if k != "used"]
    big = {k: torch.cat([s[k] for s in sets]) for k in keys}
    N = big["x"].shape[0]
    offs = [0]
    for s in sets:
        offs.append(offs[-1] + s["x"].shape[0])
    results = {}
    for sea in ("calm", "ss3"):
        pidx = torch.arange(N) % P if sea == "ss3" else torch.zeros(N, dtype=torch.long)
        results[sea] = evaluate(big, sea, trajs[sea], pidx, pool_sea if sea == "ss3" else None,
                                torch.Generator().manual_seed(args.seed + 17), log)
    for j, (level, fix, n) in enumerate(runs):
        sc = sets[j]
        act = sc["active"]
        used_slots = (torch.arange(C["slots"])[None] < sc["used"][:, None])
        kinds = sc["kind"][act]
        mix = {f"share_{k}": share(int((kinds == i).sum()), int(act.sum())) for i, k in enumerate(KINDS)}
        for sea in ("calm", "ss3"):
            res = {k: (v[offs[j]:offs[j + 1]] if torch.is_tensor(v) else v) for k, v in results[sea].items()}
            boats = boat_rows(sc, res, level, sea, fix)
            all_boats += boats
            un, near, un_ext = scene_stats(sc, res)
            for i in range(n):
                scene_rows.append({"level": level, "sea": sea, "fix": fix, "scene": i, "boats": int(act[i].sum()),
                                   "dropped": int(sc["dropped"][i].sum()), "unavoidable": int(un[i]),
                                   "unavoidable_or_near": int(near[i]), "unavoidable_ext": int(un_ext[i]),
                                   "pilot_run": int(res["pilot_run"][i, 0]),
                                   "pilot_goal_s": "" if math.isnan(float(res["pilot_goal"][i])) else
                                   ("inf" if math.isinf(float(res["pilot_goal"][i])) else round(float(res["pilot_goal"][i]), 2))})
            nb = len(boats)
            for group in ("all",) + KINDS:
                g = boats if group == "all" else [b for b in boats if b["kind"] == group]
                row = {"level": level, "sea": sea, "fix": fix, "kind": group, "scenes": n, "boats": len(g),
                       "share_boats_unavoidable": share(sum(b["unavoidable"] for b in g), len(g)),
                       "share_boats_near": share(sum(b["near"] for b in g), len(g)),
                       "share_boats_unavoidable_ext": share(sum(b["unavoidable_ext"] for b in g), len(g)),
                       "share_boats_gap0_lt0": share(sum(b["gap0"] < 0 for b in g), len(g)),
                       "share_boats_hit_still_lt5s": share(sum(b["ttc_stay_kin"] != "inf" and float(b["ttc_stay_kin"]) < 5 for b in g), len(g))}
                if group == "all":
                    row.update({"share_scenes_unavoidable": share(int(un.sum()), n),
                                "share_scenes_unavoidable_or_near": share(int(near.sum()), n),
                                "share_scenes_unavoidable_ext": share(int(un_ext.sum()), n),
                                "boats_per_scene": round(nb / n, 3),
                                "share_slots_dropped": share(int(sc["dropped"].sum()), int(used_slots.sum())),
                                "draws_per_used_slot": round(float(sc["draws"][used_slots].double().mean()), 3),
                                "fix_rejects_per_used_slot": round(float(sc["fix_rejects"][used_slots].double().mean()), 3),
                                "share_tmeet_gt_episode": share(int((sc["t_meet"][act] > C["episode"]).sum()), int(act.sum())),
                                "mean_t_meet": round(float(sc["t_meet"][act].mean()), 2),
                                **mix})
                summary.append(row)
            s0 = summary[-len(KINDS) - 1]
            log(f"level {level} {fix:14s} {sea}: boats {nb}, unavoidable {s0['share_boats_unavoidable']:.4f} of boats "
                f"(near {s0['share_boats_near']:.4f}), scenes with >=1 unavoidable {s0['share_scenes_unavoidable']:.4f}, "
                f"unavoidable/near {s0['share_scenes_unavoidable_or_near']:.4f}, extended set {s0['share_scenes_unavoidable_ext']:.4f}; "
                f"dropped slots {s0['share_slots_dropped']}, mix {mix}")

    # breakdowns of the baseline full task
    bd = []
    for sea in ("calm", "ss3"):
        base = [b for b in all_boats if b["level"] == 4 and b["fix"] == "baseline" and b["sea"] == sea]
        if not base:
            continue
        cols = {"t_meet": [10, 15, 20, 25, 30], "speed": [3, 3.5, 4, 4.5, 5], "abs_cpa": [0, 2, 3.4, 4, 6, 9, 12]}
        for col, edges in cols.items():
            vals = torch.tensor([abs(b["cpa"]) if col == "abs_cpa" else b[col] for b in base], **KW)
            labels = bins_of(vals, edges)
            for kind in ("all",) + KINDS:
                for lab in dict.fromkeys(labels):
                    g = [b for b, l in zip(base, labels) if l == lab and (kind == "all" or b["kind"] == kind)]
                    if g:
                        bd.append({"sea": sea, "by": col, "bin": lab, "kind": kind, "boats": len(g),
                                   "share_unavoidable": share(sum(b["unavoidable"] for b in g), len(g)),
                                   "share_near": share(sum(b["near"] for b in g), len(g)),
                                   "median_gap0": round(float(torch.tensor([b["gap0"] for b in g]).median()), 2)})
        # overtaking by start distance behind
        ov = [b for b in base if b["kind"] == "overtaking"]
        dist = torch.tensor([(b["speed"] - C["ego_speed"]) * b["t_meet"] for b in ov], **KW)
        for lab, d in zip(bins_of(dist, [0, 10, 15, 20, 25, 30, 40, 80]), ov):
            d.setdefault("_db", lab)
        for lab in ("0-10", "10-15", "15-20", "20-25", "25-30", "30-40", "40-80"):
            g = [b for b in ov if b.get("_db") == lab]
            if g:
                bd.append({"sea": sea, "by": "ov_closing_distance_m", "bin": lab, "kind": "overtaking", "boats": len(g),
                           "share_unavoidable": share(sum(b["unavoidable"] for b in g), len(g)),
                           "share_near": share(sum(b["near"] for b in g), len(g)),
                           "median_gap0": round(float(torch.tensor([b["gap0"] for b in g]).median()), 2)})
        for b in ov:
            b.pop("_db", None)
        # who among the unavoidable: kinds, side, contact time with the real-start course
        un = [b for b in base if b["unavoidable"]]
        log(f"[{sea}] baseline level 4: {len(un)} unavoidable boats; kinds "
            f"{ {k: sum(b['kind'] == k for b in un) for k in KINDS} }; starboard side (cpa<0) {sum(b['cpa'] < 0 for b in un)}; "
            f"median contact on the planned course from rest {med([b['ttc_planned'] for b in un])} s, "
            f"if still {med([b['ttc_stay_kin'] for b in un])} s, median start gap {med([b['gap0'] for b in un])} m")
    write_csv(os.path.join(OUT, "boats.csv"), all_boats)
    write_csv(os.path.join(OUT, "scenes.csv"), scene_rows)
    write_csv(os.path.join(OUT, "breakdown_level4_baseline.csv"), bd)
    write_csv(os.path.join(OUT, "summary_full.csv"), summary)
    for r in bd:
        if r["kind"] in ("all", "overtaking", "head_on"):
            log(f"  {r['sea']:4s} {r['by']:22s} {r['bin']:8s} {r['kind']:18s} n={r['boats']:5d} "
                f"unavoidable {r['share_unavoidable']:.4f} near {r['share_near']:.4f} median gap0 {r['median_gap0']}")
    date = datetime.date.today().isoformat()
    small = [r for r in summary if r["kind"] in ("all", "overtaking")]
    path = (os.path.join(OUT, f"encounter_summary_{date}_quick.csv") if args.quick     # quick runs stay in OUT
            else os.path.join(REPO, "tools", "analysis", f"encounter_summary_{date}.csv"))
    write_csv(path, small)
    log(f"flags (open-loop sims): {flags}")
    log(f"wrote {OUT}/boats.csv, scenes.csv, breakdown_level4_baseline.csv, summary_full.csv, manoeuvres_calm.csv; {path}")
    log(f"total {time.time() - T0:.0f} s")
    with open(os.path.join(OUT, f"log{'_quick' if args.quick else ''}.txt"), "w") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
