"""GPU cost of spray on the lidar: 2,048 boats in the corridor (obstacles and six other hulls each), SS4, every boat slamming all the time.

    PYTHONPATH=usv_core python3 tools/perception/bench_lidar_spray.py [boats 2048] [lumps] [ragged 1]     # with lumps: the wedge source, as in older results

1 x 40 is the corridor's level ring, 16 x 180 a 3D lidar. Median of 80 (40) scans on the same scene, with and without the cloud.
"""

import math
import os
import sys
import time

import torch

from usv_core import (BodyState, CorridorCfg, HullCfg, LidarCfg, SeaLidar, SineWaveField, VesselBoxes, WorldObjects, build_corridor,
                      corridor_slots, quat_from_euler, sea_state)
from usv_core.interference import SprayCfg, SprayCloud
from usv_core.lidar import SPRAY

(n, lumps, ragged), dev = (float(a) for a in (sys.argv[1:] + ["2048", SprayCfg.lumps, SprayCfg.ragged][len(sys.argv) - 1:])), "cuda"
n = int(n)
g = torch.Generator(dev).manual_seed(3)
cfg = CorridorCfg(intrusions=(2, 5))
psi = (torch.rand(n, generator=g, device=dev) * 2 - 1) * math.pi
fwd, zero = torch.stack([psi.cos(), psi.sin()], -1), torch.zeros(n, device=dev)
objects = WorldObjects(n, corridor_slots(cfg), device=dev)
build_corridor(cfg, objects, torch.arange(n, device=dev), -60 * fwd, psi, g)
quat, still = quat_from_euler(zero + 0.05, zero + 0.05, psi), torch.zeros(n, 3, device=dev)
places = [still] + [torch.cat([fwd * (12 + 14 * k) * (1 if k % 2 else -1) + torch.stack([-fwd[:, 1], fwd[:, 0]], -1) * 6, zero[:, None]], -1)
                    for k in range(6)]
boxes, slot = VesselBoxes.build(n, torch.arange(n, device=dev).repeat(7), torch.cat(places), quat.repeat(7, 1), 6.0, 2.0, 1.0)
sea = SineWaveField(sea_state(4, period="wind"), n, device=dev, seed=3)
cloud, phase, step = SprayCloud(HullCfg(com=(0.0, 0.0, -0.1), bow_freeboard=0.97), n, SprayCfg(source="wedge", puffs=96, foam=0.0, lumps=int(lumps), ragged=ragged) if len(sys.argv) > 2 else SprayCfg(), device=dev), torch.rand(n, device=dev) * 2 * math.pi, []
for i in range(100):                                     # 10 s at 10 Hz, 1.2 m up and down every 3 s
    t, pos, vel = i * 0.1, still.clone(), still.clone()
    pos[:, 2], vel[:, 2] = 0.5 + 1.2 * torch.sin(2 * t + phase), 2.4 * torch.cos(2 * t + phase)
    torch.cuda.synchronize()
    start = time.perf_counter()
    cloud.step(BodyState(pos, quat, vel, still), sea, t, 0.1, (-8.0, 0.0))
    torch.cuda.synchronize()
    step.append(1e3 * (time.perf_counter() - start))
state = BodyState(still, quat, still, still)
print(f"{n} boats, load {os.getloadavg()[0]:.0f}, {(cloud.mass > 0).float().sum(1).mean():.0f} of {cloud.cfg.puffs} puffs in use, {lumps:.0f} lumps each, ragged {ragged:g}; "
      f"one cloud step {sorted(step)[50]:.1f} ms")
for name, kw, runs in (("1 x 40", dict(channels=1, vertical_fov=(0.0, 0.0), horizontal_res=9.0, max_range=60.0, mount=(0.0, 0.0, 0.7), level=True), 80),
                       ("16 x 180", dict(mount=(0.0, 0.0, 1.5)), 40)):
    lidar = SeaLidar(LidarCfg(water="angle", **kw), device=dev)
    for scene, things in (("corridor", dict(objects=objects, vessels=boxes, self_slot=slot[:n])), ("water only", {})):
        took = {}
        for spray in (None, cloud) * 2:
            times = []
            for i in range(runs + 5):
                torch.cuda.synchronize()
                start = time.perf_counter()
                scan = lidar.scan(state, sea, 10.0, foam=0.05, spray=spray, generator=g, **things)
                torch.cuda.synchronize()
                times.append(1e3 * (time.perf_counter() - start))
            took[spray is not None] = min(took.get(spray is not None, math.inf), sorted(times[5:])[runs // 2])
        print(f"{name:9s} {scene:10s} without {took[False]:6.2f} ms, with spray {took[True]:6.2f} ms: +{took[True] - took[False]:.2f} ms a scan; "
              f"{100 * (scan.source == SPRAY).float().mean():.1f} % of beams return spray")
print(f"peak memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
