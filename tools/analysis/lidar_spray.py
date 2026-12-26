"""What bow spray does to a level lidar: our boat at 3 m/s into the waves, seas 2-5, lidar 0.6 and 1.4 m up, posts 20 m away.

    PYTHONPATH=usv_core python3 tools/analysis/lidar_spray.py [--seas 2,3,4,5] [--heights 0.6,1.4] [--seeds 7,8,9] [--boats 32]
        [--seconds 60] [--speed 3] [--hz 10] [--lidar "ref_range=60"] [--spray "mist=(0.001,0.001)"] [--motion] [--course 45]

--motion: the boat's motion of order 004 (AddedMassCfg: water's inertia, wave making, slam force). --course: waves that many deg off
the left bow (0: dead ahead).

Rerun it when the boat's motion or the spray changes: slams are its input. Results from before 26 Dec 2026 were taken while spray could fly through
the hull. The boat is the small simulator of usv_core/tests/sim6dof.py with the
raised bow. The cloud steps with the lidar (--hz), in the wind that raised the sea. Per sea and height, averaged over time and over
the scans within 1 s after a slam:
  false     share of the beams that return spray
  blocked   share of the beams in which spray takes so much light that a dark (10 %) target 20 m away is lost
  ahead     both again for the beams within 45 deg of ahead
  missed    posts 1 m in radius stand 20 m away, ahead and 45, 90 and 135 deg to either side; one beam meets each. Of the scans in which the
            lidar without spray sees a post, the share in which it does not with spray; in brackets the part in which it reports
            spray in its place
+- is the standard error over boats (one boat = one world = one sample).
"""

import argparse
import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "usv_core"), str(ROOT / "usv_core" / "tests")]
from sim6dof import EGO, KW, THRUST, Boats  # noqa: E402

from usv_core import (AddedMassCfg, Autopilot, AutopilotCfg, DampingCfg, HullGeometry, LidarCfg, SeaLidar, SineWaveField, WorldObjects,  # noqa: E402
                      circle, cruise_command, sea_state)
from usv_core.interference import SprayCfg, SprayCloud  # noqa: E402
from usv_core.lidar import OBJECT, SPRAY  # noqa: E402

spec = importlib.util.spec_from_file_location("water_look", ROOT / "usv_lab" / "usv_lab" / "tasks" / "water_look.py")
water_look = importlib.util.module_from_spec(spec)
spec.loader.exec_module(water_look)

HULL = replace(EGO, bow_freeboard=0.97)
POST, AWAY = 1.0, 20.0                                   # [m] their radius, and the distance to their near side
BEARINGS = (0, 5, 10, 15, 25, 30, 35)                    # beams of 9 deg: ahead, 45-135 deg to port, 135-45 to starboard
SKIP = 10                                                # [s] left out at the start


def sail(sea_code, seed, a):
    """One sea and seed: [height][measure][boat] sums over all scans and over the scans within 1 s of a slam."""
    n = a.boats
    sea = SineWaveField(sea_state(sea_code, period="wind"), n, dtype=torch.float64, seed=seed)
    psi = sea.waves.heading.to(torch.float64) + math.pi - math.radians(a.course)
    boat = Boats(n, psi, torch.full((n,), a.speed, **KW), hull=HULL, added_mass=AddedMassCfg() if a.motion else None)
    boat.sea = sea
    pilot = Autopilot(n, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), dtype=torch.float64)
    pilot.speed[:], pilot.heading[:] = a.speed, psi
    pilot.feedforward[:] = cruise_command(HullGeometry(HULL), DampingCfg(), THRUST, a.speed)
    cloud = SprayCloud(HULL, n, eval(f"SprayCfg({a.spray})"), dtype=torch.float64, seed=seed)
    cfg = LidarCfg(channels=1, vertical_fov=(0.0, 0.0), horizontal_res=9.0, max_range=60.0, level=True, water="angle")
    cfg = replace(cfg, **eval(f"dict({a.lidar})"))
    lidars = [SeaLidar(replace(cfg, mount=(0.0, 0.0, h - HULL.com[2])), **KW) for h in a.heights]
    gens = [torch.Generator().manual_seed(seed) for _ in lidars]
    foam = water_look.foam_cover(sea.waves.hs, sea.waves.tp)
    speed = 0.8 * water_look.wind_speed(sea.waves.hs, sea.waves.tp).clamp(max=water_look.WHITECAP_MAX_WIND)
    way = sea.waves.heading.to(torch.float64)
    wind = speed[:, None] * torch.stack([torch.cos(way), torch.sin(way)], -1)
    ahead = torch.cos(torch.atan2(lidars[0].directions[:, 1], lidars[0].directions[:, 0])) > math.cos(math.radians(45.5))
    every, since = round(30 / a.hz), torch.full((n,), 1e9, **KW)
    out = torch.zeros(len(lidars), 2, 5 + 3 * len(BEARINGS), n, **KW)
    post = WorldObjects(n, len(BEARINGS), **KW)
    side = torch.tensor(BEARINGS, **KW) * math.radians(9.0)
    for i in range((SKIP + a.seconds) * 30):
        boat.step(lambda s: pilot(s, 1 / 30))
        if (i + 1) % every:
            continue
        cloud.step(boat.state, sea, boat.t, every / 30, wind)
        since = torch.where(cloud.slam, 0.0, since + every / 30)
        if i < SKIP * 30:
            continue
        q = boat.quat
        yaw = torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
        way = yaw[:, None] + side
        there = (boat.pos[:, None, :2] + (AWAY + POST) * torch.stack([torch.cos(way), torch.sin(way)], -1)).tolist()
        for w in range(n):
            post.set(w, [circle(*xy, POST, top=4.0) for xy in there[w]])
        for k, lid in enumerate(lidars):
            s = lid.scan(boat.state, sea, boat.t, objects=post, foam=foam, spray=cloud, generator=gens[k])
            needed = (AWAY / lid.cfg.ref_range) ** 2
            lost = (1 - 0.9 ** (needed ** 5 * (s.light ** -5 - 1))).nan_to_num(1.0)
            false = (s.source == SPRAY).double()
            before, after = s.clear_source[:, BEARINGS] == OBJECT, s.source[:, BEARINGS]
            posts = torch.stack([before, before & (after != OBJECT), before & (after == SPRAY)]).double()         # [3, N, bearings]
            row = torch.cat([torch.stack([torch.ones(n, **KW), false.mean(1), lost.mean(1), false[:, ahead].mean(1), lost[:, ahead].mean(1)]),
                             posts.permute(2, 0, 1).reshape(-1, n)])
            out[k, 0] += row
            out[k, 1] += row * (since <= 1.0)
    return out, cloud.slams.double() / (SKIP + a.seconds) * 60


def main():
    p = argparse.ArgumentParser()
    numbers = lambda kind: lambda v: [kind(x) for x in v.split(",")]
    p.add_argument("--seas", type=numbers(int), default=[2, 3, 4, 5])
    p.add_argument("--heights", type=numbers(float), default=[0.6, 1.4])
    p.add_argument("--seeds", type=numbers(int), default=[7, 8, 9])
    p.add_argument("--boats", type=int, default=32)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--speed", type=float, default=3.0)
    p.add_argument("--hz", type=int, default=10)
    p.add_argument("--lidar", default="")
    p.add_argument("--spray", default="")
    p.add_argument("--motion", action="store_true")
    p.add_argument("--course", type=float, default=0.0)
    a = p.parse_args()
    pm = lambda v: f"{100 * v.nanmean():5.1f} +- {100 * v[~v.isnan()].std() / max(int((~v.isnan()).sum()), 1) ** 0.5:3.1f}"
    print(f"waves {a.course:g} deg off the left bow, {'motion of order 004' if a.motion else 'boat without order 004'}")
    for code in a.seas:
        runs = [sail(code, seed, a) for seed in a.seeds]
        total, slams = torch.cat([r[0] for r in runs], -1), torch.cat([r[1] for r in runs])
        for k, h in enumerate(a.heights):
            for w, when in enumerate(("all the time", "1 s after a slam")):
                t = total[k, w]
                share = t[1:5] / t[0]
                print(f"SS{code} {h:.1f} m {when:16s} ({100 * t[0].sum() / total[k, 0, 0].sum():3.0f} % of scans, {slams.mean():.1f} slams a minute): "
                      f"false {pm(share[0])}, blocked {pm(share[1])} | ahead: false {pm(share[2])}, blocked {pm(share[3])} %")
                for b, beam in enumerate(BEARINGS):
                    there, missed, instead = t[5 + 3 * b:8 + 3 * b]
                    print(f"      post at {(9 * beam + 180) % 360 - 180:4d} deg: missed {pm(missed / there)} ({100 * instead.sum() / there.sum().clamp_min(1):.1f}) % "
                          f"of {int(there.sum())} scans", flush=True)


if __name__ == "__main__":
    main()
