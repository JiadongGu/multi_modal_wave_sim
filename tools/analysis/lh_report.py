"""Lidar height study (11-12 Dec; tools/runs/lidar_study.py): heatmaps from ~/eval/lh on the lab.

    ~/.venvs/wandb/bin/python tools/analysis/lh_report.py [--no_wandb]
Writes out/sweeps/lh/: results.csv, heat_height.png (lidar height x tested sea, fixed-SS3 training, each seed and
the mean), heat_trained.png (trained sea x tested sea at the picked height), tables.md; W&B run lidar-height-study.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tools" / "runs"))
import lidar_study as ls  # noqa: E402
from wandb_sync import LAB, api_key  # noqa: E402

CONDS = [("sea0", "flat"), ("sea2w", "SS2"), ("sea3w", "SS3"), ("sea4w", "SS4"), ("sea5w", "SS5")]
TRAINED = [("calm", "trained calm"), ("ss3", "trained fixed SS3"), ("ss4", "trained fixed SS4"),
           ("waves", "trained on wave curriculum (SS2 -> 5)")]
KEYS = ["success_pct", "collision_pct", "timeout_pct", "collision_obstacle_pct", "collision_traffic_pct",
        "time_to_goal_s", "lidar_water_pct", "success_ci95"]


def pull(local: Path) -> tuple[dict, float | None]:
    local.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "-e", "ssh -o ConnectTimeout=10", f"{LAB}:eval/lh/", f"{local}/raw/"], check=False)
    subprocess.run(["rsync", "-a", "-e", "ssh -o ConnectTimeout=10", f"{LAB}:runs/lidar_study_pick.json", f"{local}/"],
                   check=False)
    pick = local / "lidar_study_pick.json"
    return ls.results(str(local / "raw")), (json.loads(pick.read_text())["height"] if pick.exists() else None)


def heat(ax, rows, cols, grid, title):
    import numpy as np
    im = ax.imshow(grid, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            ax.text(j, i, "–" if np.isnan(v) else f"{v:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if np.isnan(v) or v < 55 else "black")
    ax.set_xticks(range(len(cols)), cols), ax.set_yticks(range(len(rows)), rows), ax.set_title(title, fontsize=10)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--height", type=float, default=None, help="override the picked height")
    a = ap.parse_args()
    local = REPO / "out" / "sweeps" / "lh"
    res, picked = pull(local)
    h_pick = a.height if a.height is not None else picked
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    S = lambda sea, h, s, c: res.get((sea, h, s, c), {}).get("success_pct")
    with open(local / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trained", "lidar_m", "seed", "test", *KEYS])
        for (sea, h, s, c), r in sorted(res.items()):
            w.writerow([sea, h, s, c, *[r.get(k) for k in KEYS]])
    md = []
    # 1. lidar height x tested sea (fixed-SS3 training): mean of seeds, then each seed
    rows, grid = [], []
    for h in ls.HEIGHTS:
        per = [[S("ss3", h, s, c) for c, _ in CONDS] for s in ls.SEEDS1]
        if not any(v is not None for p in per for v in p):
            continue
        full = all(v is not None for p in per for v in p)
        mean = [np.mean([p[j] for p in per]) if all(p[j] is not None for p in per) else np.nan for j in range(len(CONDS))]
        rows.append(f"{h} m, mean of seeds" + ("" if full else " (incomplete)"))
        grid.append(mean)
        for s, p in zip(ls.SEEDS1, per):
            rows.append(f"{h} m, seed {s}")
            grid.append([np.nan if v is None else v for v in p])
    if rows:
        fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(rows) + 1.6))
        im = heat(ax, rows, [n for _, n in CONDS], np.array(grid, float),
                  "Lidar height: reached the goal (%), trained at fixed SS3, 57,600 steps, 512 test boats")
        fig.colorbar(im, ax=ax), fig.tight_layout(), fig.savefig(local / "heat_height.png", dpi=150), plt.close(fig)
        md += ["| Lidar height | " + " | ".join(n for _, n in CONDS) + " | mean |", "|---|" + "---|" * (len(CONDS) + 1)]
        md += [f"| {r} | " + " | ".join("–" if np.isnan(v) else f"{v:.0f}" for v in g)
               + f" | {'–' if np.isnan(g).any() else f'{np.mean(g):.1f}'} |" for r, g in zip(rows, grid)]
    # 2. trained sea x tested sea at the picked height (seed 1; SS3 also shows seed 2 below it)
    if h_pick is not None:
        rows, grid = [], []
        for sea, name in TRAINED:
            for s in (1, 2):                                    # every seed that has results (second seeds: 16 Dec)
                vals = [S(sea, h_pick, s, c) for c, _ in CONDS]
                if any(v is not None for v in vals):
                    rows.append(f"{name}, seed {s}")
                    grid.append([np.nan if v is None else v for v in vals])
        if rows:
            fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(rows) + 1.6))
            im = heat(ax, rows, [n for _, n in CONDS], np.array(grid, float),
                      f"Trained in x tested in: reached the goal (%), lidar {h_pick} m, 57,600 steps, 512 test boats")
            fig.colorbar(im, ax=ax), fig.tight_layout(), fig.savefig(local / "heat_trained.png", dpi=150), plt.close(fig)
            md += ["", f"| Trained (lidar {h_pick} m) | " + " | ".join(n for _, n in CONDS) + " |",
                   "|---|" + "---|" * len(CONDS)]
            md += [f"| {r} | " + " | ".join("–" if np.isnan(v) else f"{v:.0f}" for v in g) + " |" for r, g in zip(rows, grid)]
    (local / "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if not a.no_wandb:
        api_key()
        import wandb
        run = wandb.init(entity="astra-rl", project="usv-benchmark", id="lidar-height-study",
                         name="Lidar height study (11-12 Dec)", job_type="analysis", resume="allow", reinit=True)
        run.log({**{f"lh/{p.stem}": wandb.Image(str(p)) for p in local.glob("*.png")},
                 "lh/table": wandb.Table(columns=["trained", "lidar_m", "seed", "test", *KEYS], data=[
                     [sea, h, s, c, *[str(r.get(k)) if isinstance(r.get(k), list) else r.get(k) for k in KEYS]]
                     for (sea, h, s, c), r in sorted(res.items())])})
        run.finish()


if __name__ == "__main__":
    main()
