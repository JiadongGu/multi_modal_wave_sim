"""How often the corridor's 2D lidar misses an obstacle that is really there, by obstacle kind and sea state.

Mac 6-DOF simulator: boats hold 3 m/s along the corridor (autopilot) in sea states 0 and 2-5 (wind seas) for 30 s;
every second each boat takes one corridor scan (usv_lab corridor LidarCfg: 1 row, 40 beams, 60 m, level, mount
1.5 m above the CoM; no noise). For every beam, the "true" range is where the beam would meet an obstacle if heights
did not matter (2D). A beam whose true range is within 60 m:
  seen          the lidar returned an object within 0.5 m of the true range
  over the top  the lidar returned nothing or something further: the beam passed above the obstacle
  wave-blocked  the lidar returned water before the obstacle
Reported per obstacle kind (wall, moored boat / jetty, pile, buoy) by the kind that is truly nearest on the beam.

    PYTHONPATH=usv_core:. python3 tools/analysis/lidar_misses.py [--boats 48]
"""

import argparse
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "usv_core"))
from tests.sim6dof import DECIM, DT, KW, THRUST, Boats  # noqa: E402
from tests.test_transitpilot_corridor import corridor_scene  # noqa: E402
from usv_core import (Autopilot, AutopilotCfg, DampingCfg, LidarCfg, SeaLidar, SineWaveField, WorldObjects,  # noqa: E402
                      cruise_command, sea_state)
from usv_core.lidar import OBJECT, WATER  # noqa: E402

DECK_Z = (0.6 + 0.4) / 2                                     # usv_env_cfg: deck above the CoM
COM_BELOW_WATER = 0.1                                       # usv_env_cfg HULL.com z = (freeboard - draft) / 2


def lidar_cfg(height_above_water: float) -> LidarCfg:
    return LidarCfg(channels=1, vertical_fov=(0.0, 0.0), horizontal_res=9.0, max_range=60.0,
                    mount=(0.0, 0.0, height_above_water + COM_BELOW_WATER), level=True)


CFG = lidar_cfg(1.4)                                         # the corridor's until 10 Dec (deck + 1 m)


def kind_of(objs, top):
    """Name each slot by its top height (corridor.py: wall 2.0, moored / jetty 1.5, pile 3.0, buoy 1.0)."""
    return torch.where(top >= 2.9, 2, torch.where(top >= 1.9, 0, torch.where(top >= 1.4, 1, 3)))   # 0 wall 1 moored 2 pile 3 buoy


def run(code, n, seconds=30.0, seed=0, cfg=None):
    cfg = cfg or CFG
    psi0, goal, objs, tr = corridor_scene(n, seed, traffic=False)
    boats = Boats(n, psi0, torch.full((n,), 3.0, **KW), 0, seed)
    if code > 0:
        boats.sea = SineWaveField(sea_state(code, period="wind"), n, dtype=torch.float64, seed=seed)
    ap = Autopilot(n, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), **KW)
    ap.speed, ap.heading = torch.full((n,), 3.0, **KW), psi0.clone()
    ap.feedforward = cruise_command(boats.geo, DampingCfg(), THRUST, ap.speed).to(ap.speed)
    lid = SeaLidar(cfg, dtype=torch.float64)
    flat = WorldObjects(n, objs.active.shape[1], dtype=torch.float64)          # the same shapes, infinitely tall
    for name in ("kind", "a", "b", "radius", "yaw", "active"):
        setattr(flat, name, getattr(objs, name).clone())
    flat.top = torch.full_like(objs.top, 1e6)
    kinds = kind_of(objs, objs.top)
    counts = torch.zeros(4, 3)                                                 # kind x (seen, over, wave)
    for k in range(int(seconds * 30)):
        boats.step(lambda s: ap(s, DT * DECIM))
        if k % 30:
            continue
        t = boats.t
        s = boats.state
        real = lid.scan(s, boats.sea, t, objects=objs)
        truth = lid.scan(s, boats.sea if code == 0 else _calm(n), t, objects=flat)
        r_real, r_true = real.ranges.reshape(n, -1), truth.ranges.reshape(n, -1)
        src = real.source.reshape(n, -1)
        has = torch.isfinite(r_true) & (r_true < cfg.max_range)
        # which object is truly nearest on each beam: the slot whose own 2D range equals r_true
        slot = _nearest_slot(lid, s, flat, n)
        kd = torch.gather(kinds, 1, slot.clamp(min=0))
        seen = has & (src == OBJECT) & ((r_real - r_true).abs() < 0.5)
        wave = has & ~seen & (src == WATER) & (r_real < r_true)
        over = has & ~seen & ~wave
        for j in range(4):
            m = kd == j
            counts[j] += torch.tensor([float((seen & m).sum()), float((over & m).sum()), float((wave & m).sum())])
    return counts


def _calm(n):
    from usv_core import FlatWater
    return FlatWater(n, dtype=torch.float64)


def _nearest_slot(lid, state, flat, n):
    """[N, rays] index of the slot each beam meets first (2D), -1 for none."""
    S = flat.active.shape[1]
    best, idx = None, None
    for k in range(S):
        one = WorldObjects(n, S, dtype=torch.float64)
        for name in ("kind", "a", "b", "radius", "yaw", "top"):
            setattr(one, name, getattr(flat, name).clone())
        one.active = torch.zeros_like(flat.active)
        one.active[:, k] = flat.active[:, k]
        from usv_core import FlatWater
        r = lid.scan(state, FlatWater(n, dtype=torch.float64), 0.0, objects=one).ranges.reshape(n, -1)
        if best is None:
            best, idx = r, torch.full_like(r, k, dtype=torch.long)
        else:
            better = r < best
            best, idx = torch.where(better, r, best), torch.where(better, torch.full_like(idx, k), idx)
    return torch.where(torch.isfinite(best) & (best < lid.cfg.max_range), idx, torch.full_like(idx, -1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boats", type=int, default=48)
    ap.add_argument("--heights", type=float, nargs="+", default=[1.4], help="lidar height above the water [m]")
    ap.add_argument("--seas", type=int, nargs="+", default=[0, 2, 3, 4, 5])
    a = ap.parse_args()
    names = ["wall (2.0 m)", "moored/jetty (1.5 m)", "pile (3.0 m)", "buoy (1.0 m)"]
    for h, code in [(h, c) for h in a.heights for c in a.seas]:
        c = run(code, a.boats, cfg=lidar_cfg(h))
        line = []
        for j, nm in enumerate(names):
            tot = c[j].sum().clamp_min(1)
            line.append(f"{nm}: seen {100 * c[j, 0] / tot:5.1f} % / over {100 * c[j, 1] / tot:5.1f} % / wave {100 * c[j, 2] / tot:5.1f} % (n={int(tot)})")
        print(f"lidar {h} m, sea {code}{' wind' if code else ''}:\n  " + "\n  ".join(line), flush=True)


if __name__ == "__main__":
    main()
