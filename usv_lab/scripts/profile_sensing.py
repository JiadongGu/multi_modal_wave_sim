"""Time the full lidar (usv_core.SeaLidar) and the safe-speed labels on the GPU, part by part. Plain PyTorch, no Isaac.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/profile_sensing.py [--boats 2048] [--repeat 5] [--seas 0 3 5]

Lidar, per configuration (default 16 x 180 rays; 3 rows x 40; 1 row x 40) and sea state:
  sea      the wave search alone (SS0 = flat water)
  +obj     plus 6 obstacles (4 pillars, 2 pontoons)
  +ves     plus 4 other hulls
and the share of rays that search the wave band at all (rays aimed above it skip the search).
Safe-speed labels for grids 72 x 16, 180 x 24, 360 x 32 (6 obstacles, 4 traffic boats), instant and with an
acceleration limit; peak GPU memory. Prints PROFILE lines (median of --repeat runs after 2 warm-ups).
"""

import argparse
import math
import statistics
import time

import torch

from usv_core import (BodyState, FlatWater, LidarCfg, SafeSpeedCfg, SeaLidar, SineWaveField, Traffic, VesselBoxes,
                      WorldObjects, box, circle, safe_speeds, sea_state)

p = argparse.ArgumentParser()
p.add_argument("--boats", type=int, default=2048)
p.add_argument("--repeat", type=int, default=5)
p.add_argument("--seas", type=int, nargs="+", default=[0, 3, 5])
p.add_argument("--wind", action="store_true", help="also each sea state as a wind sea (sea_state(code, period='wind'))")
p.add_argument("--skip_labels", action="store_true")
args = p.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n = args.boats
gen = torch.Generator(device="cpu").manual_seed(7)
rnd = lambda lo, hi, *s: (lo + (hi - lo) * torch.rand(*s, generator=gen)).to(dev)
print(f"PROFILE device {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}), boats {n}", flush=True)


def timed(fn):
    for _ in range(2):
        fn()
    out = []
    for _ in range(args.repeat):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        out.append((time.perf_counter() - t) * 1000.0)
    return statistics.median(out)


# the scene: every boat at the plot centre, 6 obstacles and 4 other hulls around it
objects = WorldObjects(n, 6, device=dev)
shapes = []
for w in range(n):
    xy = (torch.rand(6, 2, generator=gen) - 0.5) * 80
    objects.set(w, [circle(float(xy[i, 0]), float(xy[i, 1]), 1.5, top=4.0) for i in range(4)]
                + [box(float(xy[4, 0]), float(xy[4, 1]), 6.0, 1.5, top=0.6), box(float(xy[5, 0]), float(xy[5, 1]), 4.0, 1.0, top=0.6)])
traffic = Traffic(n, max_vessels=4, device=dev)
tpos = rnd(-60, 60, n, 4, 2)
for k in range(4):
    traffic.set_steady_rows(torch.arange(n, device=dev), k, tpos[:, k], rnd(-3.1, 3.1, n), rnd(3, 5, n), length=20.0, beam=5.0)
roll, pitch = rnd(-0.17, 0.17, n), rnd(-0.1, 0.1, n)                    # up to ~10 / 6 deg
cr, sr, cp, sp = torch.cos(roll / 2), torch.sin(roll / 2), torch.cos(pitch / 2), torch.sin(pitch / 2)
quat = torch.stack([sr * cp, cr * sp, -sr * sp, cr * cp], -1)           # (x, y, z, w), roll then pitch
state = BodyState(pos=torch.zeros(n, 3, device=dev), quat=quat, lin_vel=torch.zeros(n, 3, device=dev),
                  ang_vel=torch.zeros(n, 3, device=dev))
vq = torch.zeros(n * 4, 4, device=dev)
vq[:, 3] = 1.0
vpos = torch.cat([tpos.reshape(-1, 2), torch.zeros(n * 4, 1, device=dev)], -1)
vessels, _ = VesselBoxes.build(n, torch.arange(n, device=dev).repeat_interleave(4), vpos, vq, 10.0, 2.5, 2.0)

configs = {"16x180": LidarCfg(mount=(0.0, 0.0, 2.36)),
           "3x40": LidarCfg(channels=3, vertical_fov=(-4.0, 4.0), horizontal_res=9.0, mount=(0.0, 0.0, 2.36)),
           "1x40": LidarCfg(channels=1, vertical_fov=(0.0, 0.0), horizontal_res=9.0, mount=(0.0, 0.0, 2.36)),
           "corridor": LidarCfg(channels=1, vertical_fov=(0.0, 0.0), horizontal_res=9.0, max_range=60.0,
                                mount=(0.0, 0.0, 1.5), level=True)}
cases = [(c, "range") for c in args.seas] + ([(c, "wind") for c in args.seas if c > 0] if args.wind else [])
cols = torch.rand(n, 32, 2, device=dev) * 6.0                       # the hull's 8 x 4 column points, per boat
for code, period in cases:
    sea = FlatWater(n, device=dev) if code == 0 else SineWaveField(sea_state(code, period=period), num_envs=n,
                                                                   device=dev, seed=3)
    code = f"{code}{'w' if period == 'wind' else ''}"
    t_h = timed(lambda: sea.height(cols, 10.0)) if hasattr(sea, "waves") else 0.0
    print(f"PROFILE physics SS{code} wave heights at 32 hull columns x {n} boats {t_h:7.2f} ms "
          f"({getattr(getattr(sea, 'waves', None), 'omega', torch.zeros(1, 0)).shape[-1]} waves)", flush=True)
    bound = float(sea.height_bound().max()) if hasattr(sea, "height_bound") else 0.0
    for name, cfg in configs.items():
        lid = SeaLidar(cfg, device=dev)
        t_sea = timed(lambda: lid.scan(state, sea, 10.0))
        t_obj = timed(lambda: lid.scan(state, sea, 10.0, objects=objects))
        t_all = timed(lambda: lid.scan(state, sea, 10.0, objects=objects, vessels=vessels))
        # share of rays whose path crosses the wave band (the others skip the search), as SeaLidar decides it
        d = lid.directions
        oz = cfg.mount[2]
        dz = d[:, 2]
        b = bound + 0.01
        level = dz.abs() < 1e-6
        safe = torch.where(level, torch.full_like(dz, 1e-6), dz)
        top, bot = (b - oz) / safe, (-b - oz) / safe
        start, end = torch.minimum(top, bot).clamp_min(0.0), torch.maximum(top, bot).clamp_max(cfg.max_range)
        searching = torch.where(level, torch.full_like(dz, float(abs(oz) <= b)), (end > start).float())
        print(f"PROFILE lidar {name:6s} SS{code} rays {lid.num_rays:5d}  sea {t_sea:7.1f} ms  +obj {t_obj - t_sea:6.1f} ms  "
              f"+ves {t_all - t_obj:6.1f} ms  total {t_all:7.1f} ms  ({t_all / n * 1000:.1f} us/boat)  "
              f"searching {float(searching.mean()) * 100:.0f} % of rays (wave bound {bound:.2f} m)", flush=True)

if args.skip_labels:
    raise SystemExit(0)
pos, vel = torch.zeros(n, 2, device=dev), torch.zeros(n, 2, device=dev)
vel[:, 0] = 2.0
heading = torch.zeros(n, device=dev)
for D, K in ((72, 16), (180, 24), (360, 32)):
    for label, extra in (("instant", {}), ("accel", {"accel": 0.44})):
        cfg = SafeSpeedCfg(directions=D, speeds=K, **extra)
        try:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t = timed(lambda: safe_speeds(cfg, pos, vel, heading, objects=objects, traffic=traffic))
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")
            print(f"PROFILE labels {D}x{K} {label:7s} {t:8.1f} ms  ({t / n * 1000:.1f} us/boat)  peak {mem:.2f} GB", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"PROFILE labels {D}x{K} {label:7s} out of GPU memory at {n} boats", flush=True)
            torch.cuda.empty_cache()
print("PROFILE done", flush=True)
