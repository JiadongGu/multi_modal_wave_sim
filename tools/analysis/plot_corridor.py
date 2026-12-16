"""Draw example corridor layouts from the real builder (usv_core.corridor), at a curriculum level or the full task.

    PYTHONPATH=usv_core python3 tools/analysis/plot_corridor.py [--seeds 7 21] [--level 4] [--out out/corridor/x.png]

Shows the quay walls, clutter, fairway intrusions, the fairway and end zones, traffic hulls with their speeds and the
next 30 s of their paths (lanes, ferries, overtakers swinging out), our boat and the goal ring.
Level rows as usv_lab/usv_lab/tasks/corridor_cfg.py CORRIDOR_LEVELS (copied here: that file needs Isaac Lab).
"""

import argparse
import math

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrow, Polygon, Rectangle  # noqa: E402

from usv_core import (CorridorCfg, CorridorTrafficCfg, Traffic, WorldObjects, build_corridor, corridor_ends,  # noqa: E402
                      corridor_slots, footprint_outline, place_corridor_traffic)
from usv_core.world import BOX, CAPSULE  # noqa: E402

LEVELS = ((0, 2, 0, 0, 0, 0, 0.0, 0.0), (2, 6, 0, 1, 0, 1, 0.0, 0.0), (4, 8, 1, 3, 1, 2, 0.1, 0.1),
          (4, 10, 2, 5, 2, 4, 0.2, 0.2), (4, 10, 2, 6, 2, 5, 0.2, 0.3))
DT = torch.float64

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, nargs="+", default=[7, 21])
p.add_argument("--level", type=int, default=4)
p.add_argument("--out", default="out/corridor/corridor_example_hard.png")
args = p.parse_args()
lv = LEVELS[args.level]
cfg = CorridorCfg(clutter=(lv[0], max(lv[1], 1)), intrusions=(lv[4], max(lv[5], 1)))
tcfg = CorridorTrafficCfg(count=(lv[2], max(lv[3], 1)), length=12.0, beam=4.0, deck=1.5, p_ferry=lv[6], p_jog=lv[7])

fig, axes = plt.subplots(len(args.seeds), 1, figsize=(15, 5.25 * len(args.seeds)), squeeze=False)
for ax, seed in zip(axes[:, 0], args.seeds):
    g = torch.Generator().manual_seed(seed)
    objs = WorldObjects(1, corridor_slots(cfg), dtype=DT)
    origin, heading = torch.zeros(1, 2, dtype=DT), torch.zeros(1, dtype=DT)
    pick = lambda lo, hi: torch.randint(lo, hi + 1, (1,), generator=g)
    build_corridor(cfg, objs, torch.tensor([0]), origin, heading, g, count=pick(lv[0], lv[1]), intrusions=pick(lv[4], lv[5]))
    start, goal = corridor_ends(cfg, origin, heading)
    outline = footprint_outline(6.10, 2.72).to(DT)
    tr = Traffic(1, max_vessels=6, max_waypoints=8, dtype=DT)
    place_corridor_traffic(cfg, tcfg, tr, torch.tensor([0]), origin, heading, start, heading, outline, g,
                           count=pick(lv[2], lv[3]), objects=objs)
    ax.add_patch(Rectangle((-45, -40), 290, 80, color="#dbeaf5", zorder=0))
    ax.add_patch(Rectangle((0, -cfg.fairway / 2), cfg.length, cfg.fairway, color="#c6e2c3", alpha=0.6, zorder=1))
    for x0 in (0, cfg.length - cfg.end_clear):
        ax.add_patch(Rectangle((x0, -cfg.width / 2), cfg.end_clear, cfg.width, fill=False, hatch="//", ec="#9db", lw=0, zorder=1))
    for t in (-cfg.lane_offset, cfg.lane_offset):
        ax.plot([-tcfg.turn_out, cfg.length + tcfg.turn_out], [t, t], ls=":", color="#7a9", lw=1, zorder=2)
    first_intr = 2 + cfg.clutter[1]
    for k in range(objs.max_shapes):
        if not bool(objs.active[0, k]):
            continue
        kind, a, b, r, top = int(objs.kind[0, k]), objs.a[0, k].tolist(), objs.b[0, k].tolist(), float(objs.radius[0, k]), float(objs.top[0, k])
        edge = "#1b5e20" if k >= first_intr else None
        if kind == CAPSULE:
            ax.add_patch(Rectangle((a[0], a[1] - r), b[0] - a[0], 2 * r, color="#555", zorder=3))
        elif kind == BOX:
            ax.add_patch(Rectangle((a[0] - b[0], a[1] - b[1]), 2 * b[0], 2 * b[1], fc="#a0703c", ec=edge, lw=2 if edge else 0, zorder=3))
        else:
            ax.add_patch(Circle(a, max(r, 0.8), fc="#d33" if top < 2 else "#333", ec=edge, lw=2 if edge else 0, zorder=3))
    sim = Traffic(1, max_vessels=6, max_waypoints=8, dtype=DT)
    for name in ("pos", "heading", "speed", "turn_rate", "mode", "waypoints", "n_waypoints", "next_wp", "loop",
                 "arrive_radius", "half_length", "half_beam", "deck", "active"):
        setattr(sim, name, getattr(tr, name).clone())
    trail = []
    for _ in range(300):
        trail.append(sim.pos[0].clone())
        sim.step(0.1)
    trail = torch.stack(trail)
    for k in range(6):
        if not bool(tr.active[0, k]):
            continue
        x, y, h = float(tr.pos[0, k, 0]), float(tr.pos[0, k, 1]), float(tr.heading[0, k])
        L, B = float(tr.half_length[0, k]), float(tr.half_beam[0, k])
        c, s = math.cos(h), math.sin(h)
        corners = [(x + sx * L * c - sy * B * s, y + sx * L * s + sy * B * c) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        ax.add_patch(Polygon(corners, color="white", ec="k", lw=1, zorder=5))
        ax.plot(trail[:, k, 0], trail[:, k, 1], color="#666", lw=1.2, ls="--", zorder=4)
        ax.add_patch(FancyArrow(x, y, 6 * c, 6 * s, width=0.6, head_width=2.2, color="k", zorder=6))
        kind = "overtaker" if int(tr.n_waypoints[0, k]) == 8 else ("ferry" if abs(abs(y) - cfg.lane_offset) > 1e-6 else "lane")
        ax.text(x, y + 3.5, f"{kind} {float(tr.speed[0, k]):.1f} m/s", fontsize=7, ha="center", zorder=7)
    ex, ey = float(start[0, 0]), float(start[0, 1])
    ax.add_patch(Polygon(outline.numpy() + [ex, ey], color="#f39c12", ec="k", zorder=6))
    ax.add_patch(Circle((float(goal[0, 0]), float(goal[0, 1])), 5.0, fill=False, ec="#f39c12", lw=2, ls="--", zorder=6))
    ax.text(ex, ey - 5, "start", ha="center", fontsize=8)
    ax.text(float(goal[0, 0]), -8, "goal (5 m)", ha="center", fontsize=8)
    n_c = int(objs.active[0, 2:first_intr].sum())
    n_i = int(objs.active[0, first_intr:].sum())
    ax.set_title(f"Corridor, level {args.level} (seed {seed}): {n_c} clutter, {n_i} fairway intrusions (green outline), "
                 f"{int(tr.active[0].sum())} boats; dashed: next 30 s of traffic", fontsize=10)
    ax.set_xlim(-45, 245); ax.set_ylim(-40, 40); ax.set_aspect("equal")
    ax.set_xlabel("along the channel s [m]"); ax.set_ylabel("across t [m]")
handles = [Rectangle((0, 0), 1, 1, color="#555"), Rectangle((0, 0), 1, 1, color="#a0703c"), Circle((0, 0), 1, color="#333"),
           Circle((0, 0), 1, color="#d33"), Circle((0, 0), 1, fc="w", ec="#1b5e20", lw=2), Rectangle((0, 0), 1, 1, color="#c6e2c3"),
           Polygon([[0, 0]], color="white", ec="k"), Polygon([[0, 0]], color="#f39c12", ec="k")]
fig.legend(handles, ["quay wall", "moored boat / jetty", "pile", "buoy", "in the fairway", "fairway (24 m)",
                     "traffic (12 x 4 m)", "our boat (6.1 m Wigley)"], loc="lower center", ncol=8, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(args.out, dpi=130)
print(args.out)
