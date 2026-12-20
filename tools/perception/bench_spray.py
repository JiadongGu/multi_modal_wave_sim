"""GPU cost of the spray cloud per step: boats heaving hard enough to slam all the time, in a 48-wave wind sea.

    PYTHONPATH=usv_core python3 tools/perception/bench_spray.py [boats 2048] [device cuda]
"""

import math
import sys
import time

import torch

from usv_core import BodyState, HullCfg, SineWaveField, sea_state
from usv_core.interference import SprayCloud

n, device = int((sys.argv[1:] + ["2048"])[0]), (sys.argv[2:] + ["cuda"])[0]
hull = HullCfg(com=(0.0, 0.0, -0.1), bow_freeboard=0.97)
sea = SineWaveField(sea_state(4, period="wind"), n, device=device, seed=1)
cloud = SprayCloud(hull, n, device=device)
quat = torch.zeros(n, 4, device=device)
quat[:, 3] = 1
phase = torch.rand(n, device=device) * 2 * math.pi
zero, wind, dt, times, aloft = torch.zeros(n, 3, device=device), torch.tensor([-8.0, 0.0], device=device), 1 / 30, [], []
for i in range(600):
    t = i * dt
    pos, vel = torch.zeros(n, 3, device=device), torch.zeros(n, 3, device=device)
    pos[:, 0], pos[:, 2] = 3 * t, 0.5 + 1.2 * torch.sin(2 * t + phase)
    vel[:, 0], vel[:, 2] = 3, 2.4 * torch.cos(2 * t + phase)
    state = BodyState(pos, quat, vel, zero)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    cloud.step(state, sea, t, dt, wind)
    if device == "cuda":
        torch.cuda.synchronize()
    if i >= 100:
        times.append(1e3 * (time.perf_counter() - start))
        aloft.append((cloud.mass > 0).float().sum(1).mean().item())
times = torch.tensor(times)
print(f"{n} boats on {device}: median {times.median():.2f} ms, 95th percentile {times.quantile(0.95):.2f} ms a step; "
      f"{sum(aloft) / len(aloft):.0f} of {cloud.cfg.puffs} puffs in use, {cloud.slams.float().mean() / (i * dt) * 60:.0f} slams a minute")
if device == "cuda":
    print(f"peak memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
