"""Controller sweep report: pull the result JSONs of a sweep (eval_task.py --tag <controller>_<condition> --out
~/eval/<sweep>) from the lab, draw one failure curve per factor (sea state, channel width, traffic), write a CSV,
and log both to W&B (one run per sweep, re-logged as results arrive).

    ~/.venvs/wandb/bin/python tools/analysis/sweep_report.py --sweep sweep1 [--watch 600] [--no_wandb]
Writes out/sweeps/<sweep>/{results.csv, failure_curves.png}.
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
NAMES = {"ppo_s1": "PPO seed 1 (lidar only)", "ppo_s2": "PPO seed 2 (lidar only)", "safespeed": "SafeSpeedPilot",
         "transitpilot": "TransitPilot", "zero": "do nothing"}
COLOURS = {"ppo_s1": "#c8553d", "ppo_s2": "#e09f3e", "safespeed": "#3b6ea8", "transitpilot": "#5b8e7d", "zero": "#888888"}
FACTORS = [("sea", "sea state (0 flat; 2-5 wind chop)", lambda t: int(t[3:].rstrip("w"))),
           ("width", "channel width [m]", lambda t: int(t[5:])),
           ("traffic", "traffic boats asked for", lambda t: int(t[7:]))]
KEYS = ["success_pct", "collision_pct", "timeout_pct", "time_to_goal_s", "mean_speed_ms", "min_clearance_m",
        "min_traffic_gap_m", "path_efficiency", "traffic_placed_mean"]


def pull(sweep: str, local: Path) -> list[dict]:
    local.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "-e", "ssh -o ConnectTimeout=10", f"{LAB}:eval/{sweep}/", f"{local}/raw/"], check=False)
    rows = []
    for f in sorted((local / "raw").glob("result_*.json")):
        r = json.loads(f.read_text())
        tag = r.get("tag") or f.stem.split("_", 2)[-1]
        ctrl, cond = tag.rsplit("_", 1)
        rows.append({"controller": ctrl, "condition": cond, **{k: r.get(k) for k in KEYS}})
    return rows


def write(rows: list[dict], local: Path) -> Path:
    with open(local / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["controller", "condition", *KEYS])
        w.writeheader(), w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharey="row")
    for col, (prefix, label, value) in enumerate(FACTORS):
        for ctrl in NAMES:
            pts = sorted((value(r["condition"]), r) for r in rows
                         if r["controller"] == ctrl and r["condition"].startswith(prefix))
            if not pts:
                continue
            x = [p[0] for p in pts]
            axes[0, col].plot(x, [p[1]["success_pct"] for p in pts], "o-", color=COLOURS[ctrl], label=NAMES[ctrl])
            axes[1, col].plot(x, [p[1]["collision_pct"] for p in pts], "o-", color=COLOURS[ctrl])
            if prefix != "traffic":
                continue
            for xi, p in pts:                                           # boats actually placed
                axes[0, col].annotate(f"{p['traffic_placed_mean']:.1f}", (xi, p["success_pct"]), fontsize=7,
                                      textcoords="offset points", xytext=(4, 4), color=COLOURS[ctrl])
        axes[1, col].set_xlabel(label)
        if prefix == "width":
            axes[0, col].invert_xaxis(), axes[1, col].invert_xaxis()
    axes[0, 0].set_ylabel("reached the goal [%]"), axes[1, 0].set_ylabel("collided [%]")
    for ax in axes.flat:
        ax.grid(alpha=0.3), ax.set_ylim(-3, 103)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Corridor controller sweep: one factor at a time from the full task (128 boats per point, fixed seed)")
    fig.tight_layout()
    png = local / "failure_curves.png"
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png


def log_wandb(sweep: str, rows: list[dict], png: Path, entity: str, project: str) -> None:
    api_key()
    import wandb
    run = wandb.init(entity=entity, project=project, id=f"{sweep}-corridor", name=f"{sweep} corridor controller sweep",
                     job_type="sweep", resume="allow", reinit=True)
    table = wandb.Table(columns=["controller", "condition", *KEYS],
                        data=[[r["controller"], r["condition"], *[r[k] for k in KEYS]] for r in rows])
    run.log({"sweep/results": table, "sweep/failure_curves": wandb.Image(str(png)), "sweep/points": len(rows)})
    run.finish()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", default="sweep1")
    p.add_argument("--watch", type=float, default=0.0, help="re-pull every this many seconds until --expect points")
    p.add_argument("--expect", type=int, default=48)
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--entity", default="astra-rl")
    p.add_argument("--project", default="usv-benchmark")
    a = p.parse_args()
    local = REPO / "out" / "sweeps" / a.sweep
    seen = -1
    while True:
        rows = pull(a.sweep, local)
        if rows and len(rows) != seen:
            png = write(rows, local)
            print(f"sweep_report: {len(rows)} points -> {png}", flush=True)
            if not a.no_wandb:
                log_wandb(a.sweep, rows, png, a.entity, a.project)
            seen = len(rows)
        if not a.watch or len(rows) >= a.expect:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
