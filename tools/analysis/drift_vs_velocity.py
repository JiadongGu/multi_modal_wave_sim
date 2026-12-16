"""How much does wave-induced drift of the ego USV depend on the velocity it is trying to hold?

Question: can "safe-velocity" labels for a velocity-obstacle reward account for waves with ONE forward rollout per
boat (drift roughly the same for every candidate command), or do they need one per heading, or many?

Setup (Mac CPU, pure torch, the 6-DOF test simulator usv_core/tests/sim6dof.py: column buoyancy + damping + twin
thrusters + actuator lag, 120 Hz physics, 30 Hz control):
  - Sea states 3, 4, 5 (usv_core.seastate.sea_state), mean wave direction pinned to 0 rad (waves travel toward +x),
    N_SEEDS sea realisations each (each row draws its own Hs, Tp, component directions and phases). Every command
    in a seed sails the SAME sea.
  - 48 commands, held by usv_core's Autopilot (TransitPilotCfg().pilot gains, cruise feed-forward):
    heading relative to the wave direction 0..330 deg every 30 deg (0 = following sea, 180 = head sea),
    speed 0.5, 1.5, 2.5 m/s. Speed 0 = zero commands (no thrust, pure drift) at the same 12 headings.
  - Three designs:
      held       every command held from t = 0, all boats start at the origin at the commanded speed and heading;
                 by t0 they are up to 2.5 * t0 m apart, so they meet different local wave phases.
      colocated  as held, but each boat starts at -u t0 along its heading so all pass the origin at about t0
                 (one fleet copy per t0): same place and time, steady state on each command.
      branch     a base boat per (seed, base heading in BASE_HEADINGS_DEG) sails BASE_SPEED until t0, then is
                 copied into all 48 commands, which switch on at t0: identical state, the candidate-velocity case.
  - At t0 in T0S the wave boat's full state (pose, velocities, actuator lag state, autopilot integral) is copied to
    a calm-water twin that keeps the same command. Drift(T) = wave position - twin position at t0 + T.
  - Per (design, sea state, seed, [base,] t0, T): the drift vectors of all commands. spread = RMS distance of the drift vectors
    from their mean vector (the error of using one drift for every command); mean |drift|; their ratio.
    Moving commands only (3 speeds x 12 headings) are split into heading, speed and interaction parts (two-way
    ANOVA on the 2-D vectors), and the residual spread is given for "drift depends on heading only" (12 rollouts
    per boat) and "on speed only" (3 rollouts).
  - Timing of one forward rollout (wave sea, autopilot, float64) at several batch sizes.

Run:  PYTHONPATH=usv_core python3 tools/analysis/drift_vs_velocity.py [--seeds 6] [--quick]
Writes CSVs to OUT (raw per-boat rows, per-group stats, summary, timing) and prints the summary.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time

import torch

from tests.sim6dof import DECIM, DT, KW, THRUST, Boats
from usv_core import (Autopilot, DampingCfg, SineWaveField, TransitPilotCfg, cruise_command, sea_state, yaw_of)

OUT = "/private/tmp/claude-501/-Users-jiadonggu-gz-ws/87b7044f-d310-4f5a-b94b-4636a25c6f78/scratchpad/drift"
CODES = (3, 4, 5)
HEADINGS_DEG = tuple(range(0, 360, 30))
SPEEDS = (0.0, 0.5, 1.5, 2.5)
T0S = (20.0, 30.0, 40.0)
BASE_HEADINGS_DEG = (0, 90, 180)          # branch design: base course relative to the waves
BASE_SPEED = 1.5
TS = (2.0, 5.0, 10.0)
CTRL_HZ = round(1 / (DT * DECIM))          # 30
DESIGNS = ("held", "colocated", "branch")


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def tilt_deg(quat):
    x, y = quat[:, 0], quat[:, 1]
    return torch.rad2deg(torch.acos((1 - 2 * (x * x + y * y)).clamp(-1, 1)))


class Commanded:
    """Autopilot for the moving rows, zero commands for the speed-0 rows."""

    def __init__(self, n, speed, heading, geo, dtype=torch.float64):
        self.ap = Autopilot(n, TransitPilotCfg().pilot, dtype=dtype)
        self.ap.set(slice(None), speed, heading, cruise_command(geo, DampingCfg(), THRUST, speed).to(dtype))
        self.moving = speed > 0

    def __call__(self, state):
        cmd = self.ap(state, DT * DECIM)
        return torch.where(self.moving[:, None], cmd, torch.zeros_like(cmd))


def command_grid():
    """The 48 commands: relative heading [rad] and speed [m/s], heading outermost."""
    h = torch.tensor([math.radians(d) for d in HEADINGS_DEG], **KW)
    s = torch.tensor(SPEEDS, **KW)
    hh, ss = torch.meshgrid(h, s, indexing="ij")
    return hh.reshape(-1), ss.reshape(-1)


def make_boats(head, speed, sea=None, snap=None, t=0.0, xy0=None):
    """Boats on commands (head, speed); start from `snap` (a state dict) if given, else at xy0 (default origin)."""
    n = head.numel()
    b = Boats(n, head, speed, code=0)
    if sea is not None:
        b.sea = sea
    b.t = t
    if snap is not None:
        b.pos, b.quat, b.vel, b.omega = snap["pos"], snap["quat"], snap["vel"], snap["omega"]
        b.act.state = snap["act"]
    elif xy0 is not None:
        b.pos[:, :2] = xy0
    return b, Commanded(n, speed, head, b.geo)


def sail(b, pilot, head, steps, snap_at=()):
    """Step `steps` control steps; per-step xy, heading error, surge, tilt, and state snapshots after snap_at steps."""
    n = head.numel()
    rec = dict(xy=torch.zeros(steps + 1, n, 2, **KW), yaw_err=torch.zeros(steps + 1, n, **KW),
               surge=torch.zeros(steps + 1, n, **KW), tilt=torch.zeros(steps + 1, n, **KW))
    rec["xy"][0], rec["tilt"][0] = b.pos[:, :2], tilt_deg(b.quat)
    rec["yaw_err"][0] = wrap(yaw_of(b.quat) - head)
    snaps = {}
    for k in range(1, steps + 1):
        b.step(pilot)
        rec["xy"][k] = b.pos[:, :2]
        rec["yaw_err"][k] = wrap(yaw_of(b.quat) - head)
        rec["surge"][k] = b.state.lin_vel_body[:, 0]
        rec["tilt"][k] = tilt_deg(b.quat)
        if k in snap_at:
            snaps[k] = dict(pos=b.pos.clone(), quat=b.quat.clone(), vel=b.vel.clone(), omega=b.omega.clone(),
                            act=b.act.state.clone(), integ=pilot.ap._integral.clone())
    return rec, snaps


def cat_snaps(snaps, idx=None):
    """Concatenate snapshot dicts (optionally gathering rows idx from each)."""
    return {k: torch.cat([s[k] if idx is None else s[k][idx] for s in snaps]) for k in snaps[0]}


def emit(rows, meta, wave, calm, k0, head, speed, seeds, hs, tp, cols, base=None, design=""):
    """Rows for boats `cols` of a wave record starting at step k0 and their calm records (same order, from step 0)."""
    kTs = [round(T * CTRL_HZ) for T in TS]
    win = slice(k0, k0 + max(kTs) + 1)
    ye = wave["yaw_err"][win][:, cols]
    he_rms, he_max = torch.rad2deg(ye.pow(2).mean(0).sqrt()), torch.rad2deg(ye.abs().amax(0))
    calm_rms = torch.rad2deg(calm["yaw_err"].pow(2).mean(0).sqrt())
    u_mean = wave["surge"][win][:, cols].mean(0)
    tilt_win = wave["tilt"][win][:, cols].amax(0)
    tilt_all = wave["tilt"][: k0 + max(kTs) + 1][:, cols].amax(0)
    for kT, T in zip(kTs, TS):
        w = wave["xy"][k0 + kT, cols] - wave["xy"][k0, cols]
        c = calm["xy"][kT] - calm["xy"][0]
        d = w - c
        for j in range(len(cols)):
            sd = int(seeds[j])
            rows.append(dict(design=design, **meta, seed=sd, hs=float(hs[sd]), tp=float(tp[sd]),
                             base_heading_deg=base[j] if base is not None else "", T=T,
                             heading_rel_deg=round(math.degrees(float(head[j]))), speed=float(speed[j]),
                             drift_x=float(d[j, 0]), drift_y=float(d[j, 1]), drift_mag=float(d[j].norm()),
                             wave_dx=float(w[j, 0]), wave_dy=float(w[j, 1]), calm_dx=float(c[j, 0]), calm_dy=float(c[j, 1]),
                             head_err_rms_deg=float(he_rms[j]), head_err_max_deg=float(he_max[j]),
                             calm_head_err_rms_deg=float(calm_rms[j]), surge_mean=float(u_mean[j]),
                             tilt_max_window_deg=float(tilt_win[j]), tilt_max_from_start_deg=float(tilt_all[j]),
                             finite=bool(torch.isfinite(d[j]).all())))


def run_held(code, n_seeds, sea_seed, colocated):
    """Commands held from t = 0. colocated: each t0 gets its own copy of the fleet, started at -u t0 along its
    heading so every boat passes the origin near t0 (same wave phase); else all start at the origin."""
    h1, s1 = command_grid()
    c = h1.numel()
    world = SineWaveField(sea_state(code, heading=(0.0, 0.0)), n_seeds, dtype=torch.float64, seed=sea_seed)
    hs, tp = world.waves.hs, world.waves.tp
    blocks = list(T0S) if colocated else [None]
    B = len(blocks)
    seed = torch.arange(n_seeds).repeat_interleave(c).repeat(B)
    head, speed = h1.repeat(n_seeds * B), s1.repeat(n_seeds * B)
    lead = torch.tensor([0.0 if t is None else t for t in blocks], **KW).repeat_interleave(n_seeds * c)
    xy0 = -(speed * lead)[:, None] * torch.stack([torch.cos(head), torch.sin(head)], -1)
    k0s = [round(t0 * CTRL_HZ) for t0 in T0S]
    steps = max(k0s) + round(max(TS) * CTRL_HZ)
    b, pilot = make_boats(head, speed, sea=world.select(seed), xy0=xy0)
    t = time.perf_counter()
    wave, snaps = sail(b, pilot, head, steps, snap_at=set(k0s))
    wall = time.perf_counter() - t
    rows, nb = [], n_seeds * c
    for i, k0 in enumerate(k0s):
        cols = torch.arange(nb) + (i * nb if colocated else 0)
        tw, tp_ = make_boats(head[cols], speed[cols], snap={k: v[cols] for k, v in snaps[k0].items()})
        tp_.ap._integral = snaps[k0]["integ"][cols]
        calm, _ = sail(tw, tp_, head[cols], round(max(TS) * CTRL_HZ))
        emit(rows, dict(code=code, t0=T0S[i]), wave, calm, k0, head[cols], speed[cols], seed[cols], hs, tp, cols,
             design="colocated" if colocated else "held")
    return rows, dict(design="colocated" if colocated else "held", code=code, boats=head.numel(),
                      sim_s=steps / CTRL_HZ, wave_wall_s=round(wall, 1))


def run_branch(code, n_seeds, sea_seed):
    """A base boat per (seed, base heading) sails BASE_SPEED until t0; there it is copied into all 48 commands
    (same position, wave phase and motion state) and each copy switches to its command, with a calm twin."""
    world = SineWaveField(sea_state(code, heading=(0.0, 0.0)), n_seeds, dtype=torch.float64, seed=sea_seed)
    hs, tp = world.waves.hs, world.waves.tp
    nbase = len(BASE_HEADINGS_DEG)
    bseed = torch.arange(n_seeds).repeat_interleave(nbase)
    bhead = torch.tensor([math.radians(d) for d in BASE_HEADINGS_DEG], **KW).repeat(n_seeds)
    bspeed = torch.full_like(bhead, BASE_SPEED)
    k0s = [round(t0 * CTRL_HZ) for t0 in T0S]
    b, pilot = make_boats(bhead, bspeed, sea=world.select(bseed))
    t = time.perf_counter()
    _, snaps = sail(b, pilot, bhead, max(k0s), snap_at=set(k0s))
    h1, s1 = command_grid()
    c = h1.numel()
    parent = torch.arange(n_seeds * nbase).repeat_interleave(c)               # base row of each branch
    head, speed = h1.repeat(n_seeds * nbase), s1.repeat(n_seeds * nbase)
    seed = bseed[parent]
    base = [BASE_HEADINGS_DEG[int(p) % nbase] for p in parent]
    rows, steps = [], round(max(TS) * CTRL_HZ)
    for i, k0 in enumerate(k0s):
        snap = {k: v[parent] for k, v in snaps[k0].items()}
        wb, wp = make_boats(head, speed, sea=world.select(seed), snap=snap, t=k0 / CTRL_HZ)
        wave, _ = sail(wb, wp, head, steps)
        cb, cp = make_boats(head, speed, snap=snap)
        calm, _ = sail(cb, cp, head, steps)
        emit(rows, dict(code=code, t0=T0S[i]), wave, calm, 0, head, speed, seed, hs, tp, torch.arange(head.numel()),
             base=base, design="branch")
    wall = time.perf_counter() - t
    return rows, dict(design="branch", code=code, boats=head.numel() * len(k0s), base_boats=bhead.numel(),
                      sim_s=steps / CTRL_HZ, wave_wall_s=round(wall, 1))


def group_stats(rows):
    """Per (design, code, seed, base, t0, T): spread across commands and its heading / speed decomposition."""
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        groups[(r["design"], r["code"], r["seed"], str(r["base_heading_deg"]), r["t0"], r["T"])].append(r)
    out = []
    for (design, code, seed, base, t0, T), g in sorted(groups.items()):
        rec = dict(design=design, code=code, seed=seed, base_heading_deg=base, t0=t0, T=T, hs=g[0]["hs"], tp=g[0]["tp"])
        for tag, sel in (("all", g), ("moving", [r for r in g if r["speed"] > 0]), ("still", [r for r in g if r["speed"] == 0])):
            d = torch.tensor([[r["drift_x"], r["drift_y"]] for r in sel], **KW)
            mean_vec = d.mean(0)
            rec[f"{tag}_mean_mag"] = float(d.norm(dim=-1).mean())
            rec[f"{tag}_mean_vec_mag"] = float(mean_vec.norm())
            dev = (d - mean_vec).norm(dim=-1)
            rec[f"{tag}_spread"] = float(dev.pow(2).mean().sqrt())
            rec[f"{tag}_dev_max"] = float(dev.max())
            rec[f"{tag}_ratio"] = rec[f"{tag}_spread"] / max(rec[f"{tag}_mean_mag"], 1e-12)
        # ANOVA on moving commands: 12 headings x 3 speeds, one replicate
        mv = [r for r in g if r["speed"] > 0]
        hs_ = sorted({r["heading_rel_deg"] for r in mv})
        sp_ = sorted({r["speed"] for r in mv})
        D = torch.zeros(len(hs_), len(sp_), 2, **KW)
        for r in mv:
            D[hs_.index(r["heading_rel_deg"]), sp_.index(r["speed"])] = torch.tensor([r["drift_x"], r["drift_y"]], **KW)
        grand = D.mean((0, 1))
        h_mean, s_mean = D.mean(1), D.mean(0)
        ss_tot = (D - grand).pow(2).sum()
        ss_h = len(sp_) * (h_mean - grand).pow(2).sum()
        ss_s = len(hs_) * (s_mean - grand).pow(2).sum()
        cells = D.shape[0] * D.shape[1]
        rec["frac_heading"] = float(ss_h / ss_tot)
        rec["frac_speed"] = float(ss_s / ss_tot)
        rec["frac_interaction"] = float(1 - (ss_h + ss_s) / ss_tot)
        rec["resid_heading_only"] = float(((D - h_mean[:, None]).pow(2).sum() / cells).sqrt())   # 12 rollouts
        rec["resid_speed_only"] = float(((D - s_mean[None]).pow(2).sum() / cells).sqrt())       # 3 rollouts
        rec["resid_additive"] = float(((D - h_mean[:, None] - s_mean[None] + grand).pow(2).sum() / cells).sqrt())
        out.append(rec)
    return out


def summarise(stats, rows):
    from collections import defaultdict
    by = defaultdict(list)
    for s in stats:
        by[(s["design"], s["code"], s["T"])].append(s)
    he = defaultdict(list)
    for r in rows:
        if r["design"] == "held" and r["speed"] > 0 and r["T"] == TS[0]:
            he[(r["code"], r["speed"])].append(r)
    keys = ["all_mean_mag", "all_spread", "moving_mean_mag", "moving_spread", "moving_dev_max", "still_mean_mag",
            "still_spread", "frac_heading", "frac_speed", "frac_interaction", "resid_heading_only",
            "resid_speed_only", "resid_additive"]
    out = []
    for (design, code, T), g in sorted(by.items(), key=lambda kv: (DESIGNS.index(kv[0][0]), kv[0][1:])):
        rec = dict(design=design, code=code, T=T, groups=len(g))
        for k in keys:
            rec[k] = sum(s[k] for s in g) / len(g)
        rec["all_ratio_of_means"] = rec["all_spread"] / rec["all_mean_mag"]
        rec["moving_ratio_of_means"] = rec["moving_spread"] / rec["moving_mean_mag"]
        rec["moving_ratio_median"] = float(torch.tensor([s["moving_ratio"] for s in g]).median())
        rec["heading_only_ratio"] = rec["resid_heading_only"] / rec["moving_mean_mag"]
        out.append(rec)
    hrec = []
    for (code, sp), g in sorted(he.items()):
        hrec.append(dict(code=code, speed=sp, head_err_rms_deg=sum(r["head_err_rms_deg"] for r in g) / len(g),
                         head_err_max_deg=max(r["head_err_max_deg"] for r in g),
                         calm_head_err_rms_deg=sum(r["calm_head_err_rms_deg"] for r in g) / len(g),
                         surge_mean=sum(r["surge_mean"] for r in g) / len(g),
                         tilt_max_window_deg=max(r["tilt_max_window_deg"] for r in g),
                         tilt_max_from_start_deg=max(r["tilt_max_from_start_deg"] for r in g)))
    return out, hrec


def time_rollout(code=4, sizes=(1, 16, 64, 256, 1024), seconds=5.0):
    """Wall time of a float64 wave rollout with the autopilot (sim6dof.Boats is float64-only), per boat per sim s."""
    out = []
    for n in sizes:
        head = torch.linspace(0, 2 * math.pi, n + 1, **KW)[:n]
        speed = torch.full((n,), 1.5, **KW)
        boats = Boats(n, head, speed, code=0)
        boats.sea = SineWaveField(sea_state(code, heading=(0.0, 0.0)), n, dtype=torch.float64, seed=1)
        pilot = Commanded(n, speed, head, boats.geo)
        boats.step(pilot)                                                 # warm-up
        steps = round(seconds * CTRL_HZ)
        t = time.perf_counter()
        for _ in range(steps):
            boats.step(pilot)
        wall = time.perf_counter() - t
        out.append(dict(n=n, sim_seconds=seconds, wall_s=round(wall, 3), ms_per_sim_s=round(1e3 * wall / seconds, 2),
                        ms_per_boat_per_sim_s=round(1e3 * wall / seconds / n, 4),
                        threads=torch.get_num_threads(), finite=bool(torch.isfinite(boats.pos).all())))
    return out


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--quick", action="store_true", help="2 seeds, sea state 3 only, no timing sweep")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    codes, n_seeds = ((3,), 2) if args.quick else (CODES, args.seeds)

    t_all = time.perf_counter()
    rows, runlog = [], []
    for code in codes:
        for design in DESIGNS:
            if design == "branch":
                r, log = run_branch(code, n_seeds, sea_seed=100 + code)
            else:
                r, log = run_held(code, n_seeds, sea_seed=100 + code, colocated=design == "colocated")
            rows += r
            runlog.append(log)
            print(log, flush=True)
    stats = group_stats(rows)
    summary, heading = summarise(stats, rows)
    write_csv(os.path.join(args.out, "raw.csv"), rows)
    write_csv(os.path.join(args.out, "groups.csv"), stats)
    write_csv(os.path.join(args.out, "summary.csv"), summary)
    write_csv(os.path.join(args.out, "heading_hold.csv"), heading)
    write_csv(os.path.join(args.out, "runlog.csv"), runlog)

    print("\nmeans over seeds x t0 (x base for branch); metres. mov = 36 moving commands, all = + 12 at speed 0")
    print(f"{'design':>9} {'SS':>2} {'T':>3} | {'|d|all':>6} {'sprd':>5} {'ratio':>5} | {'|d|mov':>6} {'sprd':>5} "
          f"{'ratio':>5} {'med':>5} {'maxdev':>6} | {'%head':>5} {'%spd':>5} {'%int':>5} | {'res|h':>5} {'r|h/d':>5} "
          f"{'res|s':>5} | {'|d|u0':>5}")
    for s in summary:
        print(f"{s['design']:>9} {s['code']:>2} {s['T']:>3.0f} | {s['all_mean_mag']:6.3f} {s['all_spread']:5.3f} "
              f"{s['all_ratio_of_means']:5.2f} | {s['moving_mean_mag']:6.3f} {s['moving_spread']:5.3f} "
              f"{s['moving_ratio_of_means']:5.2f} {s['moving_ratio_median']:5.2f} {s['moving_dev_max']:6.3f} | "
              f"{100 * s['frac_heading']:5.1f} {100 * s['frac_speed']:5.1f} {100 * s['frac_interaction']:5.1f} | "
              f"{s['resid_heading_only']:5.3f} {s['heading_only_ratio']:5.2f} {s['resid_speed_only']:5.3f} | "
              f"{s['still_mean_mag']:5.3f}")
    print("\nheading hold, held design (window t0..t0+10 s, moving commands)")
    for h in heading:
        print(f"SS{h['code']} u={h['speed']}: heading err rms {h['head_err_rms_deg']:.2f} deg (calm twin "
              f"{h['calm_head_err_rms_deg']:.2f}), max {h['head_err_max_deg']:.1f} deg, mean surge "
              f"{h['surge_mean']:.2f} m/s, max tilt {h['tilt_max_window_deg']:.1f} deg in window, "
              f"{h['tilt_max_from_start_deg']:.1f} from t=0")
    print(f"finite: {all(r['finite'] for r in rows)}; study wall time {time.perf_counter() - t_all:.0f} s")

    if not args.quick:
        timing = time_rollout()
        write_csv(os.path.join(args.out, "timing.csv"), timing)
        print("\ntiming (SS4, autopilot, 1.5 m/s, float64, CPU)")
        for t in timing:
            print(t)
    print(f"\nCSVs in {args.out}")


if __name__ == "__main__":
    main()
