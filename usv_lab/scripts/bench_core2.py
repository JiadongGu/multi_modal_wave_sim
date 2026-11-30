"""Sections G1, G3, G4, H6 of docs/ISAAC_TEST_PLAN.md: lidar with objects/vessels and traffic, on the GPU (no Isaac).

    python3 usv_lab/scripts/bench_core2.py --out ~/bench/core2
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time

import torch

from usv_core import (BodyState, FlatWater, LidarCfg, SeaCfg, SeaLidar, SineWaveField, Traffic, VesselBoxes,
                      WorldObjects, box, circle)

LIDAR = LidarCfg(mount=(0.0, 0.0, 1.5))                 # env default: 16 channels x 180 = 2,880 rays
EGO_HALF, TANKER_HALF = (3.05, 1.36), (30.0, 5.0)
EGO_DECK, TANKER_DECK = 0.4, 3.0


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn, reps=10, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return sorted(ts)[len(ts) // 2]


def moved(obj, dev):
    """Move every tensor attribute of a usv_core container (filled on the CPU with a Python loop) to `dev`."""
    for k, v in vars(obj).items():
        if isinstance(v, torch.Tensor):
            setattr(obj, k, v.to(dev))
    return obj


def egos(W, seed=0, dev="cpu"):
    g = torch.Generator().manual_seed(seed)
    yaw = torch.rand(W, generator=g) * 2 * math.pi
    q = torch.stack([torch.zeros(W), torch.zeros(W), torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)
    pos = torch.randn(W, 3, generator=g) * torch.tensor([5.0, 5.0, 0.0])
    return BodyState(pos=pos.to(dev), quat=q.to(dev), lin_vel=torch.zeros(W, 3, device=dev),
                     ang_vel=torch.zeros(W, 3, device=dev))


def objects(W, n, dev, seed=3):
    o = WorldObjects(W, max(n, 1))
    g = torch.Generator().manual_seed(seed)
    for w in range(W):
        xy = (torch.rand(n, 2, generator=g) * 120 - 60).tolist()
        o.set(w, [circle(x, y, 1.5, top=4.0) if i % 2 else box(x, y, 4.0, 2.0, yaw=0.3 * i, top=1.0)
                  for i, (x, y) in enumerate(xy)])
    return moved(o, dev)


def ego_and_tanker(W, ego: BodyState, dev):
    """Per world: the ego (slot from build) and a tanker 25 m to the ego's port, parallel."""
    yaw = 2 * torch.atan2(ego.quat[:, 2], ego.quat[:, 3])
    port = torch.stack([-torch.sin(yaw), torch.cos(yaw), torch.zeros_like(yaw)], -1)
    pos = torch.cat([ego.pos, ego.pos + 25.0 * port])
    quat = torch.cat([ego.quat, ego.quat])
    world = torch.cat([torch.arange(W, device=dev)] * 2)
    hl = torch.tensor([EGO_HALF[0]] * W + [TANKER_HALF[0]] * W, device=dev)
    hb = torch.tensor([EGO_HALF[1]] * W + [TANKER_HALF[1]] * W, device=dev)
    deck = torch.tensor([EGO_DECK] * W + [TANKER_DECK] * W, device=dev)
    boxes, slot = VesselBoxes.build(W, world, pos, quat, hl, hb, deck)
    return boxes, slot[:W]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="~/bench/core2")
    p.add_argument("--device", default="cuda")
    p.add_argument("--g1_worlds", type=int, default=256)
    p.add_argument("--worlds", default="1024,4096")
    args = p.parse_args()
    out, dev = os.path.expanduser(args.out), args.device
    os.makedirs(out, exist_ok=True)
    rows = []

    def rec(check, W, what, value, ok=""):
        rows.append({"check": check, "worlds": W, "what": what, "value": value, "pass": ok})
        print(f"CORE2 {check} W={W:5d} {what:44s} {value}  {ok}", flush=True)

    # G1: same scans on the GPU as on the CPU (waves + 16 objects + ego/tanker boxes)
    W = args.g1_worlds
    sea_cpu = SineWaveField(SeaCfg(hs=(1.0, 2.5), tp=(5.0, 9.0)), W, seed=1)
    sea_dev = SineWaveField.from_components(type(sea_cpu.waves)(**{k: v.to(dev) for k, v in vars(sea_cpu.waves).items()}))
    scans = {}
    for d, sea in (("cpu", sea_cpu), (dev, sea_dev)):
        e = egos(W, dev=d)
        boxes, slot = ego_and_tanker(W, e, d)
        scans[d] = SeaLidar(LIDAR, device=d).scan(e, sea, 3.0, objects=objects(W, 16, d), vessels=boxes,
                                                  rows=torch.arange(W, device=d), self_slot=slot).ranges
    a, b = scans[dev].cpu(), scans["cpu"]
    fin = torch.isfinite(b)
    err = (a[fin] - b[fin]).abs()
    worst = err.max().item() if fin.any() else 0.0
    rel_ok = bool((err <= 1e-3 + 1e-4 * b[fin].abs()).all())   # plan: allclose rtol 1e-4 (3 mm at 30 m)
    mism = int((torch.isinf(a) != torch.isinf(b)).sum())
    rec("G1", W, "gpu vs cpu ranges: worst diff m / miss-match rays",
        f"{worst:.5f} / {mism} of {b.numel()}",
        "PASS" if rel_ok and mism <= 1e-4 * b.numel() else "FAIL")

    # G4: own hull never seen, the tanker is (flat water so every return is easy to attribute)
    W = 64
    e = egos(W, seed=5, dev=dev)
    boxes, slot = ego_and_tanker(W, e, dev)
    lid = SeaLidar(LidarCfg(channels=16, vertical_fov=(-45.0, 15.0), mount=(0.0, 0.0, 1.5)), device=dev)
    rows_ = torch.arange(W, device=dev)
    yaw = 2 * torch.atan2(e.quat[:, 2], e.quat[:, 3])

    def body_xy(hits):                                          # hits [W, R, 3] -> ego-frame x, y
        d = hits[..., :2] - e.pos[:, None, :2]
        c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        return c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]

    def on_own_hull(scan):
        x, y = body_xy(scan.hits)
        return int(((x.abs() <= EGO_HALF[0] + 1e-3) & (y.abs() <= EGO_HALF[1] + 1e-3) & (scan.hits[..., 2] > 0.01)).sum())

    with_self = lid.scan(e, FlatWater(W, device=dev), 0.0, vessels=boxes, rows=rows_)
    without = lid.scan(e, FlatWater(W, device=dev), 0.0, vessels=boxes, rows=rows_, self_slot=slot)
    _, y = body_xy(without.hits)
    tanker_hits = torch.isfinite(without.ranges) & (y > 20.0 - 0.01) & (without.hits[..., 2] > 0.01)
    nearest = without.ranges[tanker_hits].min().item() if tanker_hits.any() else float("inf")
    ok = on_own_hull(without) == 0 and on_own_hull(with_self) > 0 and tanker_hits.any(-1).all() and abs(nearest - 20.0) < 0.5
    rec("G4", W, "own-hull hits with/without self_slot; tanker",
        f"{on_own_hull(without)} vs {on_own_hull(with_self)}; tanker seen in {int(tanker_hits.any(-1).sum())}/{W} "
        f"worlds, nearest {nearest:.2f} m", "PASS" if ok else "FAIL")

    for W in [int(x) for x in args.worlds.split(",")]:
        # G3: lidar cost with 0 / 4 / 16 objects + 1 other vessel, waves
        sea = SineWaveField(SeaCfg(hs=(1.0, 2.5), tp=(5.0, 9.0)), W, seed=2, device=dev)
        e = egos(W, dev=dev)
        lid = SeaLidar(LIDAR, device=dev)
        base = timed(lambda: lid.scan(e, sea, 3.0))
        torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
        rec("G3", W, "lidar ms: sea only", f"{base:.1f}")
        boxes, slot = ego_and_tanker(W, e, dev)
        rws = torch.arange(W, device=dev)
        for n in (0, 4, 16):
            obj = objects(W, n, dev) if n else None
            ms = timed(lambda: lid.scan(e, sea, 3.0, objects=obj, vessels=boxes, rows=rws, self_slot=slot))
            peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else float("nan")
            rec("G3", W, f"lidar ms: {n:2d} objects + 1 vessel", f"{ms:.1f} ({(ms / base - 1) * 100:+.0f} %, peak {peak:.2f} GB)")

        # H6: traffic step + wave riding pose + CPA, 2 and 8 vessels per world
        for M in (2, 8):
            tr = Traffic(W, M, max_waypoints=4)
            g = torch.Generator().manual_seed(M)
            for w in range(W):
                for m in range(M):
                    x, y = (torch.rand(2, generator=g) * 200 - 100).tolist()
                    if m % 2:
                        tr.set_waypoints(w, m, [(x, y), (x + 50, y), (x + 50, y + 50)], speed=4.0, loop=True, ride=True)
                    else:
                        tr.set_steady(w, m, x, y, heading=float(m), speed=5.0, ride=True)
            moved(tr, dev)
            ego_xy, ego_v = torch.zeros(W, 2, device=dev), torch.ones(W, 2, device=dev)

            def tick():
                tr.step(1 / 30)
                tr.pose(sea, 3.0)
                tr.cpa(ego_xy, ego_v)

            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            ms = timed(tick, reps=20)
            peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else float("nan")
            pos, _ = tr.pose(sea, 3.0)
            rec("H6", W, f"traffic {M} per world: step+ride+cpa ms", f"{ms:.2f} (peak {peak:.2f} GB, finite "
                f"{bool(torch.isfinite(pos).all())})", "PASS" if torch.isfinite(pos).all() else "FAIL")

    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"CORE2 DONE -> {out}/results.csv", flush=True)


if __name__ == "__main__":
    main()
