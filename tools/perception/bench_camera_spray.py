"""GPU cost of spray in the camera's picture: 2,048 boats at 128 x 96 and one boat at 720 x 420 (the boat camera of usv_env_cfg.py).

    PYTHONPATH=usv_core python3 tools/perception/bench_camera_spray.py [boats 2048] [lumps] [ragged 1]

The boats bob 1.2 m every 3 s and slam each time, far more often than at sea, so a second line keeps the spray and the wet lenses of one boat in
ten only. Mean and slowest of 60 pictures over 6 s. The pictures are random: what is in them does not matter for the time.
"""

import math
import os
import sys
import time

import torch

from usv_core import BodyState, HullCfg, SineWaveField, body_to_world, quat_from_euler, sea_state
from usv_core.interference import SprayCfg, SprayCloud
from usv_core.interference_camera import LensWater, through_spray

dev, hull = "cuda", HullCfg(com=(0.0, 0.0, -0.1), bow_freeboard=0.97)
many, lumps, ragged = (float(a) for a in (sys.argv[1:] + ["2048", SprayCfg.lumps, SprayCfg.ragged][len(sys.argv) - 1:]))
many = int(many)


def run(n, width, height, focal, share, drops=0):
    """share: of the boats whose spray is kept. drops: put on every lens before each picture, so that all are wet."""
    K = torch.tensor([[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]])
    g = torch.Generator(dev).manual_seed(3)
    sea = SineWaveField(sea_state(4, period="wind"), n, device=dev, seed=3)
    cloud, glass = SprayCloud(hull, n, SprayCfg(lumps=int(lumps), ragged=ragged), device=dev), LensWater(n, K, (width, height), device=dev)
    phase, still = torch.rand(n, generator=g, device=dev) * 2 * math.pi, torch.zeros(n, 3, device=dev)
    psi, down = sea.waves.heading.float() + math.pi, torch.full((n,), math.radians(10), device=dev)
    boat, camera = quat_from_euler(still[:, 0], still[:, 0], psi), quat_from_euler(still[:, 0], down, psi)
    mount = torch.tensor([1.0, 0.0, 1.5], device=dev).expand(n, 3)
    rgb = torch.randint(0, 255, (n, height, width, 3), dtype=torch.uint8, device=dev)
    far = torch.full((n, height, width), 30.0, device=dev)
    far[:, :height // 3] = math.inf
    off = torch.rand(n, generator=g, device=dev) >= share
    took = {"spray": [], "spray and lens": [], "lens step": []}

    def clock(name, f):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = f()
        torch.cuda.synchronize()
        took[name].append(1e3 * (time.perf_counter() - start))
        return out

    torch.cuda.reset_peak_memory_stats()
    seen, wet = [], []
    for i in range(240):                                                        # 8 s at 30 a second
        t, pos, vel = i / 30, still.clone(), still.clone()
        pos[:, 2], vel[:, 2] = 0.5 + 1.2 * torch.sin(2 * t + phase), 2.4 * torch.cos(2 * t + phase)
        vel[:, 0], vel[:, 1] = 3 * psi.cos(), 3 * psi.sin()
        pos[:, :2] = vel[:, :2] * t
        cloud.step(BodyState(pos, boat, vel, still), sea, t, 1 / 30, -10 * torch.stack([psi.cos(), psi.sin()], -1))
        if share < 1:
            cloud.reset(off.nonzero()[:, 0])
        at = pos + body_to_world(boat, mount)
        clock("lens step", lambda: glass.step(cloud, at, camera, vel, 1 / 30))
        if i >= 60 and i % 3 == 0:
            if drops:
                glass.volume[:, :drops] = glass.bulk * (0.3e-3 + 1.7e-3 * torch.rand(n, drops, generator=g, device=dev)) ** 3
                glass.place[:, :drops] = (torch.rand(n, drops, 2, generator=g, device=dev) - 0.5) * 0.015
            view = clock("spray", lambda: through_spray(rgb, far, at, camera, K, cloud, vel))
            seen.append(float((view.lost.amax((1, 2)) > 0).float().mean()))
            wet.append(float(glass.wet().float().mean()))
            clock("spray and lens", lambda: through_spray(rgb, far, at, camera, K, cloud, vel, glass=glass))
    mean = lambda v: sum(v) / len(v)
    print(f"{n} boats at {width} x {height}, {2 * math.degrees(math.atan(width / 2 / focal)):.0f} deg wide, on average {mean(seen) * 100:.0f} % of them with spray in view and {mean(wet) * 100:.0f} % with a wet lens: "
          + ", ".join(f"{k} {mean(v[5:]):.1f} ms (at most {max(v[5:]):.1f})" for k, v in took.items())
          + f"; peak memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MB", flush=True)


print(f"load {os.getloadavg()[0]:.0f}, {lumps:.0f} lumps, ragged {ragged:g}")
run(1, 720, 420, 360.0, 1.0)
run(1, 720, 420, 360.0, 1.0, drops=10)
for share in (1.0, 0.1):
    run(many, 128, 96, 128 * 24 / 20.955, share)                                # as the boat's camera is: 47 deg wide
run(many, 128, 96, 64.0, 1.0)                                                   # 90 deg sees more of the spray beside the bow
run(many, 128, 96, 64.0, 1.0, drops=10)
