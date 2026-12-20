"""One bow slam in five frames, from the side and from ahead, to compare with footage of real spray.

    PYTHONPATH=usv_core python3 tools/perception/spray_strip.py strip.png [sea state 4] [speed 3] [wanted closing speed 2.5] [head wind 8]

Boats sail into a wind sea; of the slams with no other within 2 s, the one closest to the wanted closing speed is drawn, with
every setting at the middle of its range. Each puff is a
disc as dark as the share of light it takes (1 - exp(-depth)): what is hard to see here is also hard to notice for a lidar or a
camera. Grey line: water on the centreline.
"""

import math
import sys
from dataclasses import replace

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                          # noqa: E402
from matplotlib.collections import EllipseCollection                                     # noqa: E402

sys.path.insert(0, "usv_core")
from tests.sim6dof import EGO, KW, THRUST, Boats                                         # noqa: E402
from usv_core import Autopilot, AutopilotCfg, DampingCfg, HullGeometry, SineWaveField, cruise_command, sea_state  # noqa: E402
from usv_core.conventions import world_to_body                                           # noqa: E402
from usv_core.interference import SprayCloud                                             # noqa: E402

args = sys.argv[1:] + ["strip.png", "4", "3", "2.5", "8"][len(sys.argv) - 1:]
out, code, speed, wanted, wind = args[0], int(args[1]), *(float(v) for v in args[2:])
FRAMES, N, HULL = (0.1, 0.3, 0.6, 1.0, 2.0), 24, replace(EGO, bow_freeboard=0.97)

sea = SineWaveField(sea_state(code, period="wind"), N, dtype=torch.float64, seed=3)
psi = sea.waves.heading.to(torch.float64) + math.pi
boats = Boats(N, psi, torch.full((N,), speed, **KW), hull=HULL)
boats.sea = sea
pilot = Autopilot(N, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), dtype=torch.float64)
pilot.speed[:], pilot.heading[:] = speed, psi
pilot.feedforward[:] = cruise_command(HullGeometry(HULL), DampingCfg(), THRUST, speed)
cloud, air = SprayCloud(HULL, N, seed=5), -wind * torch.stack([torch.cos(psi), torch.sin(psi)], -1)

for name, v in cloud.draw.items():                                                       # every setting at the middle of its range
    lo, hi = getattr(cloud.cfg, name)
    v[:] = math.sqrt(lo * hi) if name in ("water", "drop", "mist", "mist_drop") else (lo + hi) / 2
log, hits = [], []
for i in range(30 * 30):
    boats.step(lambda s: pilot(s, 1 / 30))
    cloud.step(boats.state, sea, boats.t, 1 / 30, air)
    log.append((boats.t, boats.pos.clone(), boats.quat.clone(), cloud.pos.double(), cloud.radius, 1 - torch.exp(-cloud.depth()), cloud.mass))
    hits.append(cloud.closing)
hits = torch.stack(hits)                                                                 # [step, boat]: closing speed, 0 without a slam
alone = [(abs(hits[i, n].item() - wanted), i, n) for i, n in hits.nonzero().tolist()
         if 150 < i < len(hits) - 70 and (hits[i - 70:i + 70, n] > 0).sum() == 1]         # no other slam within 2 s
best = min(alone)
_, i0, n = best
L, B = HULL.length, HULL.beam
x = torch.linspace(-L / 2, L / 2, 41, **KW)
deck = HULL.freeboard + HULL.bow_rise(x)
fig, axes = plt.subplots(2, len(FRAMES), figsize=(4.2 * len(FRAMES), 4.2), sharey=True, layout="constrained")
c, s = math.cos(psi[n]), math.sin(psi[n])
for col, wait in enumerate(FRAMES):
    t, pos, quat, p, r, dark, mass = (v[n] if torch.is_tensor(v) else v for v in log[i0 + round(wait * 30)])
    on, rel = mass > 0, p - torch.tensor([*pos[:2].tolist(), 0.0], **KW)
    along, across = rel[:, 0] * c + rel[:, 1] * s, rel[:, 1] * c - rel[:, 0] * s
    up = world_to_body(quat[None], torch.tensor([[0.0, 0.0, 1.0]], **KW))[0]              # height per metre along each body axis
    for ax, h, lim in ((axes[0, col], along, (-14, 5)), (axes[1, col], across, (-9, 9))):
        w = torch.linspace(*lim, 200, **KW)
        line = torch.stack([w * c, w * s] if ax is axes[0, col] else [2.4 * c - w * s, 2.4 * s + w * c], -1) + pos[:2]
        ax.plot(w, sea.height(line.expand(N, -1, -1), t)[n], color="0.6", lw=1)
        rgba = torch.zeros(int(on.sum()), 4)
        rgba[:, :3], rgba[:, 3] = torch.tensor([0.1, 0.25, 0.45]), dark[on].float()
        ax.add_collection(EllipseCollection(*(k * r[on].numpy() for k in (2, 2, 0)), units="xy", offsets=torch.stack([h, rel[:, 2]], -1)[on],
                                            transOffset=ax.transData, facecolors=rgba.numpy()))
        if ax is axes[0, col]:
            xs, zs = torch.cat([x, x.flip(0)]), torch.cat([deck, torch.full_like(x, -HULL.draft)])
            hull = xs, pos[2] + xs * up[0] + (zs - HULL.com[2]) * up[2]
        else:
            ys, zs = torch.tensor([-B / 2, B / 2, B / 2, 0, -B / 2], **KW), torch.tensor([0.4, 0.4, 0, -0.6, 0], **KW)
            hull = ys, pos[2] + ys * up[1] + (zs - HULL.com[2]) * up[2]
        ax.fill(*hull, color="#c8702a", zorder=0 if ax is axes[0, col] else 3, alpha=0.9)
        ax.set(xlim=lim, ylim=(-2.2, 4.2), aspect="equal")
    axes[0, col].set_title(f"{wait:.1f} s after the slam, {mass.sum():.2g} kg aloft")
axes[0, 0].set_ylabel("from the side [m]")
axes[1, 0].set_ylabel("from ahead [m]")
fig.suptitle(f"Sea state {code}, {speed:g} m/s into the waves, {wind:g} m/s head wind; closing speed {wanted:g} +- {best[0]:.2f} m/s; "
             + ", ".join(f"{k} {v[n]:.3g}" for k, v in cloud.draw.items()), fontsize=9)
fig.savefig(out, dpi=80)
