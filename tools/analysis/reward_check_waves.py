"""Reward check for the wave corridor tasks (Mac, before GPU training): does the corridor's reward still rank
drive > dawdle > crash and wait (no traffic) > crash when the boat is pushed around by wind-sea chop?

Mac 6-DOF simulator (usv_core/tests/sim6dof.py) in the hardened corridor (test_transitpilot_corridor.corridor_scene),
sea state `--sea` as a wind sea. Behaviours: drive (TransitPilot, exact shapes, 3 m/s), dawdle (the same at 1.2 m/s),
wait (zero commands: it drifts; also alone, no traffic), crash (autopilot straight down the axis at 3 m/s, ignoring everything). Reward per
second as the corridor's terms (corridor_cfg.CorridorRewardsCfg, x dt): progress 0.33 per metre closer, time -0.2 / s,
near miss -0.5 per metre inside 3 m per s, +10 on arrival, -100 on a collision; smoothness left out (small).

    PYTHONPATH=usv_core:. python3 tools/analysis/reward_check_waves.py [--sea 4] [--n 24]
"""

import argparse
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "usv_core"))
from tests.sim6dof import DECIM, DT, EGO, KW, THRUST, Boats  # noqa: E402
from tests.test_transitpilot_corridor import corridor_scene  # noqa: E402
from usv_core import (Autopilot, AutopilotCfg, DampingCfg, SineWaveField, TransitPilot, TransitPilotCfg,  # noqa: E402
                      cruise_command, footprint_outline, sea_state)
from usv_core.autopilot import yaw_of  # noqa: E402


def episode(behaviour, sea, n, seed, seconds=100.0, vop_weight=0.0, wave_k=0.0):
    psi0, goal, objs, tr = corridor_scene(n, seed, traffic=behaviour != "wait_alone")
    boats = Boats(n, psi0, torch.full((n,), 2.0, **KW), 0, seed)
    if sea > 0:
        boats.sea = SineWaveField(sea_state(sea, period="wind"), n, dtype=torch.float64, seed=seed)
    if behaviour in ("drive", "dawdle"):
        speed = 3.0 if behaviour == "drive" else 1.2
        pilot = TransitPilot(n, boats.geo, DampingCfg(), THRUST,
                             TransitPilotCfg(exact_obstacles=True, speed=speed, slow_speed=min(1.2, speed)), **KW)
        ctrl = lambda s: pilot(s, goal, objs, tr, DT * DECIM)
    elif behaviour == "drive_vo":                              # follows the safe-speed map (SafeSpeedPilot)
        from usv_core import SafeSpeedPilot
        vpilot = SafeSpeedPilot(n, boats.geo, DampingCfg(), THRUST, **KW)
        ctrl = lambda s: vpilot(s, goal, objs, tr, DT * DECIM)
    elif behaviour == "crash":
        ap = Autopilot(n, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), **KW)
        ap.speed, ap.heading = torch.full((n,), 3.0, **KW), psi0.clone()
        ap.feedforward = cruise_command(boats.geo, DampingCfg(), THRUST, ap.speed).to(ap.speed)
        ctrl = lambda s: ap(s, DT * DECIM)
    else:
        ctrl = lambda s: torch.zeros(n, 2, **KW)
    outline = footprint_outline(EGO.length, EGO.beam, n=12, style="ellipse").double()
    total = torch.zeros(n, **KW)
    live = torch.ones(n, dtype=torch.bool)
    outcome = torch.zeros(n, dtype=torch.long)                        # 0 time-out, 1 arrived, 2 collided
    dist = (goal - boats.state.pos[:, :2]).norm(dim=-1)
    dt = DT * DECIM
    if vop_weight:                                             # Study C: the safe-speed map penalty (mdp/vop.py settings)
        import math as _m
        from usv_core import SafeSpeedCfg, safe_speeds
        from usv_core.safe_speed import vo_penalty
        labcfg = SafeSpeedCfg(directions=72, speeds=13, v_max=3.6, horizon=15.0, margin=1.0, accel=0.4, frame="body",
                              ego_radius=0.5 * _m.hypot(6.10, 2.72))
        hs = boats.sea.sea_state()["hs"] if sea > 0 else torch.zeros(n, **KW)
        wave_m = wave_k * hs.sqrt() if wave_k > 0 else None
        ss = None
    for _ in range(int(seconds * 30)):
        boats.step(ctrl)
        tr.step(dt)
        s = boats.state
        d = (goal - s.pos[:, :2]).norm(dim=-1)
        gap = torch.minimum(objs.clearance(s.pos, s.quat, outline)[0], tr.objects().clearance(s.pos, s.quat, outline)[0])
        r = 10.0 * dt * (dist - d) - 0.2 * dt - 0.5 * (3.0 - gap).clamp(0.0, 3.0) * dt      # reward manager: x dt
        hit, arrived = gap < 0, d < 5.0
        r = r + torch.where(arrived, 10.0, 0.0) - torch.where(hit, 100.0, 0.0)
        if vop_weight:
            if ss is None or _ % 15 == 0:
                q = s.quat
                yaw = torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
                ss = safe_speeds(labcfg, s.pos[:, :2], s.lin_vel[:, :2], yaw, objects=objs, traffic=tr, margin=wave_m)
            r = r + vop_weight * vo_penalty(ss, s.lin_vel[:, :2]) * dt
        total += torch.where(live, r, torch.zeros_like(r))
        outcome = torch.where(live & hit, 2, torch.where(live & arrived & ~hit, 1, outcome))
        live &= ~(hit | arrived)
        dist = d
        if not bool(live.any()):
            break
    return total, outcome


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sea", type=int, default=4)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vop", type=float, default=0.0, help="weight of the safe-speed map penalty (Study C: 1.0)")
    ap.add_argument("--wave_k", type=float, default=0.0, help="wave-aware map margin k sqrt(Hs)")
    a = ap.parse_args()
    res = {}
    for b in (("drive", "drive_vo", "dawdle", "wait", "wait_alone", "crash") if a.vop else
              ("drive", "dawdle", "wait", "wait_alone", "crash")):
        tot, out = episode(b, a.sea, a.n, a.seed, vop_weight=a.vop, wave_k=a.wave_k)
        res[b] = tot.mean().item()
        print(f"sea {a.sea} wind vop {a.vop} k {a.wave_k}  {b:10s} reward {tot.mean():8.1f}  (min {tot.min():7.1f})  arrived "
              f"{(out == 1).double().mean() * 100:5.1f} %  collided {(out == 2).double().mean() * 100:5.1f} %", flush=True)
    # What must hold: crashing never beats a sensible choice (drive, dawdle, or waiting where nothing runs into you).
    # Waiting among traffic in waves gets hit (-100) most of the time, so it may score below a crash; not an incentive.
    order = res["drive"] > res["dawdle"] > res["crash"] and res["wait_alone"] > res["crash"] and res["drive"] > res["wait"]
    print(f"ORDER drive > dawdle > crash, wait (no traffic) > crash, drive > wait: {'OK' if order else 'BROKEN'} {res}")
    sys.exit(0 if order else 1)


if __name__ == "__main__":
    main()
