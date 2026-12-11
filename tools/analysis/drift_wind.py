"""How far wind-sea chop pushes the corridor boat off where it would be in calm water: the margin for wave-aware
safe-speed maps (Study C).

Mac 6-DOF simulator (usv_core/tests/sim6dof.py). Boats hold 3 m/s with the autopilot at 12 headings relative to the
mean wave direction, in sea states 2-5 (sea_state(code, period="wind")), several sea realisations. At t0 = 10 s each
boat is copied into calm water (same state, same autopilot state, same command); drift(T) = |wave boat - calm twin|
after T = 5, 10, 15 s. Prints mean, 90th percentile and the fit margin = k sqrt(Hs) (per-world Hs).

    PYTHONPATH=usv_core:. python3 tools/analysis/drift_wind.py [--seeds 6]
"""

import argparse
import copy
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "usv_core"))
from tests.sim6dof import DECIM, DT, KW, THRUST, Boats  # noqa: E402
from usv_core import Autopilot, AutopilotCfg, DampingCfg, FlatWater, SineWaveField, cruise_command, sea_state  # noqa: E402

HEADINGS = 12


def run(code: int, seeds: int, t0: float = 10.0, horizons=(5.0, 10.0, 15.0)):
    n = seeds * HEADINGS
    rel = (torch.arange(HEADINGS, dtype=torch.float64) * 2 * math.pi / HEADINGS).repeat(seeds)
    boats = Boats(n, rel.clone(), torch.full((n,), 3.0, **KW), 0, 0)
    cfg = sea_state(code, period="wind", heading=(0.0, 0.0))
    sea = SineWaveField(cfg, seeds, dtype=torch.float64, seed=7)
    big = SineWaveField(cfg, n, dtype=torch.float64, seed=7)                    # one sea per seed, shared by its 12 boats
    for name in big.waves.__dataclass_fields__:
        setattr(big.waves, name, getattr(sea.waves, name).repeat_interleave(HEADINGS, 0))
    boats.sea = big
    hs = sea.sea_state()["hs"].repeat_interleave(HEADINGS)
    ap = Autopilot(n, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), **KW)
    ap.speed, ap.heading = torch.full((n,), 3.0, **KW), rel.clone()
    ap.feedforward = cruise_command(boats.geo, DampingCfg(), THRUST, ap.speed).to(ap.speed)
    steps = lambda sec: int(round(sec * 30))
    for _ in range(steps(t0)):
        boats.step(lambda s: ap(s, DT * DECIM))
    twin, ap2 = copy.deepcopy(boats), copy.deepcopy(ap)
    twin.sea = FlatWater(n, **KW)
    out, done = {}, 0.0
    for T in horizons:
        for _ in range(steps(T - done)):
            boats.step(lambda s: ap(s, DT * DECIM))
            twin.step(lambda s: ap2(s, DT * DECIM))
        done = T
        out[T] = (boats.pos[:, :2] - twin.pos[:, :2]).norm(dim=-1)
    return hs, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=6)
    a = p.parse_args()
    fits = {}
    for code in (2, 3, 4, 5):
        hs, out = run(code, a.seeds)
        line = []
        for T, d in out.items():
            k = (d / hs.sqrt()).quantile(0.9).item()
            fits.setdefault(T, []).append(k)
            line.append(f"T={T:4.0f} s: mean {d.mean():5.2f} m, p90 {d.quantile(0.9):5.2f} m, p90 / sqrt(Hs) {k:4.2f}")
        print(f"sea {code} wind (Hs {hs.mean():.2f} m): " + " | ".join(line), flush=True)
    for T, ks in fits.items():
        print(f"margin fit at T={T:.0f} s: p90 drift ~ {max(ks):.2f} x sqrt(Hs) (largest over sea states 2-5)")


if __name__ == "__main__":
    main()
