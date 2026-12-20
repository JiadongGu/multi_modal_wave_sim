"""How many corridor lidar beams the water costs, with every water hit returned ("solid") and with returns by angle and foam.

Boats hold 3 m/s through the corridor's obstacles in wind seas (as lidar_misses.py, same seeds); one scan a second from
5 s on. Foam cover per sea from water_look.py (Monahan); "x" rows change one uncertain number. Shares of ALL beams:
  met        water stopped the beam before anything else: it cannot see an obstacle behind (the same in every row)
  0 m        of those, the lidar itself was under water (reads 0 m in both modes)
  reported   the scan reports water at some range (0 m included): clutter for a policy. "solid" reports all of "met".

    PYTHONPATH=usv_core python3 tools/analysis/lidar_water.py [--boats 48] [--seeds 2]
"""

import argparse
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "usv_core"), str(Path(__file__).resolve().parent)]
from lidar_misses import DECIM, DT, KW, THRUST, Boats, corridor_scene, lidar_cfg  # noqa: E402
from usv_core import Autopilot, AutopilotCfg, DampingCfg, SeaLidar, SineWaveField, cruise_command, lidar, sea_state  # noqa: E402
from usv_core.lidar import WATER  # noqa: E402

_spec = importlib.util.spec_from_file_location("water_look", ROOT / "usv_lab/usv_lab/tasks/water_look.py")
look = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(look)                                   # by path: the tasks package itself imports Isaac Lab

# row: (strongest wind used for the foam cover [m/s], foam reflectance, ref_range [m]). The cover fit's data stop near 17 m/s.
ROWS = {"no foam": (0.0, 0.14, 90.0), "foam": (99.0, 0.14, 90.0), "foam x: wind <= 17": (17.0, 0.14, 90.0),
        "foam x: dark 0.07": (99.0, 0.07, 90.0), "foam x: bright 0.36": (99.0, 0.36, 90.0),
        "foam x: 45 m lidar": (99.0, 0.14, 45.0)}


def run(code, n, heights, seed, seconds=30):
    """{(height, row): [met, 0 m, reported]} beam counts, the beams per height, and the mean foam cover."""
    psi0, _, objs, _ = corridor_scene(n, seed, traffic=False)
    boats = Boats(n, psi0, torch.full((n,), 3.0, **KW), 0, seed)
    boats.sea = SineWaveField(sea_state(code, period="wind"), n, dtype=torch.float64, seed=seed)
    waves = boats.sea.waves
    wind = look.wind_speed(waves.hs, waves.tp)
    cover = lambda cap: look.whitecap_cover(wind.clamp(max=cap)).clamp(max=1.0)
    ap = Autopilot(n, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), **KW)
    ap.speed, ap.heading = torch.full((n,), 3.0, **KW), psi0.clone()
    ap.feedforward = cruise_command(boats.geo, DampingCfg(), THRUST, ap.speed).to(ap.speed)
    g = torch.Generator().manual_seed(seed)
    count, beams = {(h, r): torch.zeros(3) for h in heights for r in ("solid", *ROWS)}, 0
    for k in range(seconds * 30):
        boats.step(lambda s: ap(s, DT * DECIM))
        if k % 30 or k < 150:
            continue
        for h in heights:
            cfg = lidar_cfg(h)
            solid = SeaLidar(cfg, **KW).scan(boats.state, boats.sea, boats.t, objects=objs)
            met = solid.source == WATER
            tally = lambda s: torch.tensor([met.sum(), (met & (solid.ranges == 0)).sum(), (s == WATER).sum()])
            count[h, "solid"] += tally(solid.source)
            for row, (cap, reflectance, ref_range) in ROWS.items():
                lidar.FOAM_REFLECTANCE = reflectance
                out = SeaLidar(replace(cfg, water="angle", ref_range=ref_range), **KW).scan(
                    boats.state, boats.sea, boats.t, objects=objs, generator=g, foam=cover(cap))
                assert torch.equal(torch.isfinite(out.water), met)
                count[h, row] += tally(out.source)
        beams += met.numel()
    return count, beams, float(cover(99.0).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--boats", type=int, default=48)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--heights", type=float, nargs="+", default=[0.6, 1.4], help="lidar height above the water [m]")
    p.add_argument("--seas", type=int, nargs="+", default=[2, 3, 4, 5])
    a = p.parse_args()
    for code in a.seas:
        res = [run(code, a.boats, a.heights, seed) for seed in range(a.seeds)]
        beams = res[0][1]
        print(f"SS{code} wind, mean foam cover {100 * sum(r[2] for r in res) / len(res):.2f} %, {beams * a.seeds} beams per height")
        for key in res[0][0]:
            share = torch.stack([100 * r[0][key] / beams for r in res])            # [seeds, 3]
            m, spread = share.mean(0), share.amax(0) - share.amin(0)
            print(f"  {key[0]:.1f} m {key[1]:20s} met {m[0]:5.1f} %  0 m {m[1]:5.1f} %  reported {m[2]:5.1f} %  "
                  f"(seeds differ by {spread[0]:.1f} / {spread[1]:.1f} / {spread[2]:.1f})", flush=True)


if __name__ == "__main__":
    main()
