"""Sea-state transfer report (study A): policies trained in different seas, each tested at every sea state.

Pulls ~/eval/seaxfer result JSONs (eval_task.py --tag <regime>-s<seed>_<condition>, conditions sea0 / sea2w..sea5w)
from the lab, averages seeds, and draws: a heatmap of success (trained in x tested in), collisions, and failure
curves; with SafeSpeedPilot from ~/eval/sweep2 as the reference row and the estimates made before the runs
(9 Dec) for comparison. Logs to W&B.

    ~/.venvs/wandb/bin/python tools/analysis/seaxfer_report.py [--watch 900] [--no_wandb]
Writes out/sweeps/seaxfer/{results.csv, heatmap.png, curves.png}.
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from wandb_sync import LAB, api_key  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
REGIMES = [("calm", "trained calm (SS2 swell)"), ("ss3", "trained fixed SS3 chop"), ("ss4", "trained fixed SS4 chop"),
           ("waves", "trained curriculum SS2->5 chop")]
CONDS = [("sea0", "flat"), ("sea2w", "SS2"), ("sea3w", "SS3"), ("sea4w", "SS4"), ("sea5w", "SS5")]
GUESS = {"calm": (65, 45, 22, 10, 6), "ss3": (60, 55, 47, 27, 15), "ss4": (52, 50, 45, 37, 22),
         "waves": (60, 55, 50, 37, 25)}                           # mid-points of the 9 Dec estimates
KEYS = ["success_pct", "collision_pct", "timeout_pct", "time_to_goal_s", "mean_speed_ms", "min_clearance_m",
        "collision_traffic_pct", "collision_obstacle_pct", "roll_rms_deg", "pitch_rms_deg", "thrust_effort_mean",
        "thrust_jerk_mean", "lidar_water_pct", "success_ci95"]


def pull(name: str, local: Path) -> list[dict]:
    local.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "-e", "ssh -o ConnectTimeout=10", f"{LAB}:eval/{name}/", f"{local}/raw/"], check=False)
    rows = []
    for f in sorted((local / "raw").glob("result_*.json")):
        r = json.loads(f.read_text())
        tag = r.get("tag", "")
        if "_" not in tag:
            continue
        who, cond = tag.rsplit("_", 1)
        regime, _, seed = who.partition("-s")
        rows.append({"regime": regime, "seed": seed or "-", "condition": cond, **{k: r.get(k) for k in KEYS}})
    return rows


def mean_over_seeds(rows, regime, cond, key):
    v = [r[key] for r in rows if r["regime"] == regime and r["condition"] == cond and r[key] is not None]
    return sum(v) / len(v) if v else None


def draw(rows, ref, local: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    names = [n for _, n in REGIMES] + ["SafeSpeedPilot (sees everything)"]
    grid = np.full((len(names), len(CONDS)), np.nan)
    coll = np.full_like(grid, np.nan)
    for i, (reg, _) in enumerate(REGIMES):
        for j, (c, _) in enumerate(CONDS):
            m = mean_over_seeds(rows, reg, c, "success_pct")
            grid[i, j] = np.nan if m is None else m
            m = mean_over_seeds(rows, reg, c, "collision_pct")
            coll[i, j] = np.nan if m is None else m
    for j, (c, _) in enumerate(CONDS):
        r = ref.get(c)
        if r:
            grid[-1, j], coll[-1, j] = r["success_pct"], r["collision_pct"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    im = ax.imshow(grid, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            reg = REGIMES[i][0] if i < len(REGIMES) else None
            g = f"\n(guess {GUESS[reg][j]})" if reg in GUESS else ""
            txt = "–" if np.isnan(grid[i, j]) else f"{grid[i, j]:.0f}%"
            ax.text(j, i, txt + g, ha="center", va="center", fontsize=8,
                    color="white" if np.isnan(grid[i, j]) or grid[i, j] < 55 else "black")
    ax.set_xticks(range(len(CONDS)), [n for _, n in CONDS]), ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("tested in (flat, then wind chop)"), ax.set_title("Reached the goal: trained in x tested in (mean of seeds)")
    fig.colorbar(im, ax=ax, label="%")
    fig.tight_layout()
    fig.savefig(local / "heatmap.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colours = ["#888888", "#e09f3e", "#c8553d", "#3b6ea8", "#5b8e7d"]
    for i, name in enumerate(names):
        axes[0].plot(range(len(CONDS)), grid[i], "o-", color=colours[i], label=name)
        axes[1].plot(range(len(CONDS)), coll[i], "o-", color=colours[i])
    for ax, t in zip(axes, ("reached the goal [%]", "collided [%]")):
        ax.set_xticks(range(len(CONDS)), [n for _, n in CONDS]), ax.set_ylabel(t), ax.set_ylim(-3, 103), ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Sea-state transfer: one line per training sea")
    fig.tight_layout()
    fig.savefig(local / "curves.png", dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--watch", type=float, default=0.0)
    p.add_argument("--expect", type=int, default=30)
    p.add_argument("--no_wandb", action="store_true")
    a = p.parse_args()
    local = REPO / "out" / "sweeps" / "seaxfer"
    seen = -1
    while True:
        rows = pull("seaxfer", local)
        sweep = pull("sweep2", REPO / "out" / "sweeps" / "sweep2")
        ref = {r["condition"]: r for r in sweep if r["regime"] == "safespeed" and r["seed"] == "-"} if sweep else {}
        if rows and len(rows) != seen:
            with open(local / "results.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["regime", "seed", "condition", *KEYS])
                w.writeheader(), w.writerows(rows)
            draw(rows, ref, local)
            print(f"seaxfer_report: {len(rows)} results", flush=True)
            if not a.no_wandb:
                api_key()
                import wandb
                run = wandb.init(entity="astra-rl", project="usv-benchmark", id="seaxfer-corridor",
                                 name="sea-state transfer (study A)", job_type="sweep", resume="allow", reinit=True)
                run.log({"seaxfer/heatmap": wandb.Image(str(local / "heatmap.png")),
                         "seaxfer/curves": wandb.Image(str(local / "curves.png")),
                         "seaxfer/results": wandb.Table(columns=["regime", "seed", "condition", *KEYS],
                                                        data=[[r["regime"], r["seed"], r["condition"],
                                                               *[str(r[k]) if isinstance(r[k], list) else r[k] for k in KEYS]]
                                                              for r in rows])})
                run.finish()
            seen = len(rows)
        if not a.watch or len(rows) >= a.expect:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
