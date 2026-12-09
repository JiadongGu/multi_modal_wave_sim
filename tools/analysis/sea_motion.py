"""How much each sea moves the corridor's boat: roll, pitch, heave and heading wander at sea states 2-5, for the
open-ocean table's periods (mostly swell) and for wind seas (sea_state(..., period="wind"), ECKV-consistent chop).

Mac 6-DOF simulator (usv_core/tests/sim6dof.py: the env's force model at 120 Hz). Each boat holds 3 m/s on a
heading with the autopilot (as TransitPilot / SafeSpeedPilot would) for 60 s; statistics over the last 45 s.
Headings spread over 360 deg relative to the waves.

    PYTHONPATH=usv_core:. python3 tools/analysis/sea_motion.py [--boats 48] [--out tools/analysis/sea_motion]
Writes <out>.csv and <out>.png.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "usv_core"))
from tests.sim6dof import DECIM, DT, KW, THRUST, Boats  # noqa: E402
from usv_core import Autopilot, AutopilotCfg, DampingCfg, SineWaveField, cruise_command, sea_state  # noqa: E402
from usv_core.autopilot import yaw_of  # noqa: E402


def roll_pitch(quat):
    x, y, z, w = quat.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    return roll, pitch


def run(code, period, n, seconds=60.0, settle=15.0, seed=0):
    psi0 = torch.linspace(-math.pi, math.pi, n + 1, **KW)[:-1]
    boats = Boats(n, psi0, torch.full((n,), 3.0, **KW), code=0, seed=seed)
    if code > 0:
        boats.sea = SineWaveField(sea_state(code, period=period), n, dtype=torch.float64, seed=seed)
    pilot = Autopilot(n, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), **KW)
    pilot.speed, pilot.heading = torch.full((n,), 3.0, **KW), psi0.clone()
    pilot.feedforward = cruise_command(boats.geo, DampingCfg(), THRUST, pilot.speed).to(pilot.speed)
    rolls, pitches, heaves, yaw_err, speeds = [], [], [], [], []
    for k in range(int(seconds * 30)):
        boats.step(lambda s: pilot(s, DT * DECIM))
        if k * DT * DECIM < settle:
            continue
        s = boats.state
        r, p = roll_pitch(s.quat)
        rolls.append(r), pitches.append(p), heaves.append(s.pos[:, 2])
        yaw_err.append(torch.remainder(yaw_of(s.quat) - psi0 + math.pi, 2 * math.pi) - math.pi)
        speeds.append(s.lin_vel[:, :2].norm(dim=-1))
    R, P, H, Y, V = (torch.stack(v) for v in (rolls, pitches, heaves, yaw_err, speeds))
    deg = math.degrees
    hs = boats.sea.sea_state()["hs"].mean().item() if code > 0 else 0.0
    tp = boats.sea.sea_state()["tp"].mean().item() if code > 0 else 0.0
    return {"sea_state": code, "period": period, "hs_mean_m": round(hs, 2), "tp_mean_s": round(tp, 1),
            "roll_rms_deg": round(deg(R.pow(2).mean().sqrt().item()), 2), "roll_max_deg": round(deg(R.abs().max().item()), 1),
            "pitch_rms_deg": round(deg(P.pow(2).mean().sqrt().item()), 2), "pitch_max_deg": round(deg(P.abs().max().item()), 1),
            "heave_std_m": round(H.std(0).mean().item(), 3), "heading_err_rms_deg": round(deg(Y.pow(2).mean().sqrt().item()), 2),
            "speed_mean_ms": round(V.mean().item(), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boats", type=int, default=48)
    ap.add_argument("--out", default="tools/analysis/sea_motion")
    a = ap.parse_args()
    rows = [run(0, "range", a.boats)]
    for code in (2, 3, 4, 5):
        for period in ("range", "wind"):
            rows.append(run(code, period, a.boats))
            print(rows[-1], flush=True)
    out = Path(a.out)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, key, label in zip(axes, ("roll_rms_deg", "pitch_rms_deg", "heave_std_m", "heading_err_rms_deg"),
                              ("roll RMS [deg]", "pitch RMS [deg]", "heave std [m]", "heading error RMS [deg]")):
        for period, colour, name in (("range", "#3b6ea8", "open-ocean table (swell)"), ("wind", "#c8553d", "wind sea (chop)")):
            pts = [(r["sea_state"], r[key]) for r in rows if r["period"] == period and r["sea_state"] > 0]
            ax.plot(*zip(*pts), "o-", color=colour, label=name)
        ax.set_xlabel("sea state"), ax.set_title(label), ax.set_xticks([2, 3, 4, 5]), ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Corridor boat (6.1 m Wigley) holding 3 m/s: how much each sea moves it")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=130)


if __name__ == "__main__":
    main()
