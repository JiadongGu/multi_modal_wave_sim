"""Check the lidar's Warp wave search against the torch reference, ray by ray, and time both. Plain PyTorch + Warp.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/check_lidar_warp.py [--boats 2048] [--seas 3 5]

Cases per sea state: the world sea at a shared time; the world sea with a per-boat time; a SeaView (vessels reading
their world's sea through rows). Pass: the two agree on hit / no hit for all but <= 0.01 % of rays (grazing rays
can flip in float32), and hit ranges agree within 1 cm for >= 99.99 % of rays. Prints CHECK lines; exit 1 on fail.
"""

import argparse
import statistics
import sys
import time

import torch

from usv_core import BodyState, FlatWater, LidarCfg, SeaLidar, SineWaveField, sea_state
from usv_core.waves import SeaView

p = argparse.ArgumentParser()
p.add_argument("--boats", type=int, default=2048)
p.add_argument("--seas", type=int, nargs="+", default=[0, 3, 5])
p.add_argument("--level", action="store_true", help="horizon-level rays (LidarCfg.level)")
args = p.parse_args()
dev = torch.device("cuda")
n = args.boats
g = torch.Generator(device="cpu").manual_seed(11)
rnd = lambda lo, hi, *s: (lo + (hi - lo) * torch.rand(*s, generator=g)).to(dev)
roll, pitch = rnd(-0.17, 0.17, n), rnd(-0.1, 0.1, n)
cr, sr, cp, sp = torch.cos(roll / 2), torch.sin(roll / 2), torch.cos(pitch / 2), torch.sin(pitch / 2)
state = BodyState(pos=torch.cat([rnd(-50, 50, n, 2), rnd(-0.5, 0.5, n, 1)], -1),
                  quat=torch.stack([sr * cp, cr * sp, -sr * sp, cr * cp], -1),
                  lin_vel=torch.zeros(n, 3, device=dev), ang_vel=torch.zeros(n, 3, device=dev))
p_level = "--level" in sys.argv
ref = SeaLidar(LidarCfg(mount=(0.0, 0.0, 2.36), backend="torch", level=p_level), device=dev)
fast = SeaLidar(LidarCfg(mount=(0.0, 0.0, 2.36), backend="warp", level=p_level), device=dev)


def timed(fn, repeat=5):
    for _ in range(2):
        fn()
    out = []
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1000)
    return statistics.median(out)


ok = True
for code in args.seas:
    world = FlatWater(n, device=dev) if code == 0 else SineWaveField(sea_state(code), num_envs=n, device=dev, seed=5)
    view = SeaView(world, torch.randperm(n, generator=torch.Generator().manual_seed(1)).to(dev))
    cases = {"shared t": (world, 12.5), "per-boat t": (world, rnd(0, 60, n)), "SeaView": (view, rnd(0, 60, n))}
    for name, (sea, t) in cases.items():
        a = ref.scan(state, sea, t).ranges
        b = fast.scan(state, sea, t).ranges
        fa, fb = torch.isfinite(a), torch.isfinite(b)
        flip = float((fa != fb).float().mean())
        both = fa & fb
        diff = (a - b).abs()[both]
        close = float((diff <= 0.01).float().mean()) if diff.numel() else 1.0
        worst = float(diff.max()) if diff.numel() else 0.0
        t_ref, t_fast = timed(lambda: ref.scan(state, sea, t)), timed(lambda: fast.scan(state, sea, t))
        passed = flip <= 1e-4 and close >= 0.9999
        ok &= passed
        print(f"CHECK {'level ' if p_level else ''}SS{code} {name:10s} hit/miss differ {flip * 100:.4f} %  within 1 cm {close * 100:.3f} %  "
              f"worst {worst * 100:.2f} cm  hits {float(fa.float().mean()) * 100:.0f} %  torch {t_ref:7.1f} ms  "
              f"warp {t_fast:6.1f} ms  ({t_ref / max(t_fast, 1e-6):.0f}x)  {'PASS' if passed else 'FAIL'}", flush=True)
print(f"CHECK {'PASS' if ok else 'FAIL'}", flush=True)
sys.exit(0 if ok else 1)
