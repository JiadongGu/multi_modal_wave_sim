"""Two headline numbers per policy / controller, from the sea-transfer (seaxfer) and controller-sweep (sweep2) results:

- Breaking point: along each factor (sea state; channel width; traffic boats), the condition where success falls
  below 50 %, by linear interpolation between tested points (">5" when it never falls that low; "<flat" when it
  starts below).
- Safe-and-fast score (success weighted by speed, like SPL in robot navigation): each run that reaches the goal
  counts min(1, t_ref / its time to goal), failures 0; t_ref = 45 s (185 m at ~4.1 m/s, the fastest average on flat
  water). Exact from per-boat times where the result has them (eval_task.py from 10 Dec); otherwise approximated
  from the mean time to goal (success x min(1, t_ref / mean time)), which reads a little high.

    ~/.venvs/wandb/bin/python tools/analysis/headline_metrics.py [--no_wandb]
Writes out/sweeps/headline/{headline.csv, headline.png, headline.md}; reads out/sweeps/{seaxfer,sweep2}/raw.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
T_REF = 45.0
SEA = [("sea0", 0), ("sea2w", 2), ("sea3w", 3), ("sea4w", 4), ("sea5w", 5)]
WIDTH = [("width60", 60), ("width48", 48), ("width40", 40), ("width30", 30)]
TRAFFIC = [("traffic2", 2), ("traffic4", 4), ("traffic6", 6)]
NAMES = {"calm": "PPO trained calm", "ss3": "PPO trained SS3 chop", "ss4": "PPO trained SS4 chop",
         "waves": "PPO trained curriculum SS2->5", "ppo_s1": "PPO calm, seed 1", "ppo_s2": "PPO calm, seed 2",
         "safespeed": "SafeSpeedPilot (sees everything)", "transitpilot": "TransitPilot (sees everything)"}


def load(folder: Path):
    """{(who, condition): [result dicts]}; who = regime (seaxfer, seeds pooled) or controller (sweep2)."""
    out = {}
    for f in sorted((folder / "raw").glob("result_*.json")):
        r = json.loads(f.read_text())
        tag = r.get("tag", "")
        if "_" not in tag:
            continue
        who, cond = tag.rsplit("_", 1)
        who = who.split("-s")[0] if "-s" in who and folder.name == "seaxfer" else who
        out.setdefault((who, cond), []).append(r)
    return out


def swt(r) -> float:
    if r.get("speed_weighted_success_pct") is not None:
        return r["speed_weighted_success_pct"]
    t = r.get("time_to_goal_s")
    if t is None or t != t:                                    # nan: nobody arrived
        return 0.0
    return r["success_pct"] * min(1.0, T_REF / t)


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def breaking_point(points, descending=False):
    """points [(x, success %)] in the order the factor gets harder; the x where success crosses 50 % (interpolated)."""
    pts = [(x, s) for x, s in points if s is not None]
    if not pts:
        return None
    if pts[0][1] < 50:
        return f">{pts[0][0]}" if descending else f"<{pts[0][0]}"
    for (x0, s0), (x1, s1) in zip(pts, pts[1:]):
        if s0 >= 50 > s1:
            return round(x0 + (s0 - 50) / (s0 - s1) * (x1 - x0), 1)
    return f">{pts[-1][0]}" if not descending else f"<{pts[-1][0]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_wandb", action="store_true")
    a = ap.parse_args()
    data = {}
    for name in ("seaxfer", "sweep2"):
        data.update({(f"{name}:{k[0]}", k[1]): v for k, v in load(REPO / "out" / "sweeps" / name).items()})
    whos = sorted({k[0] for k in data})
    rows = []
    for who in whos:
        g = lambda cond, key: mean([r[key] if key != "swt" else swt(r) for r in data.get((who, cond), [])])
        row = {"who": who, "name": NAMES.get(who.split(":")[1], who)}
        row["break_sea"] = breaking_point([(x, g(c, "success_pct")) for c, x in SEA])
        row["break_width_m"] = breaking_point([(x, g(c, "success_pct")) for c, x in WIDTH], descending=True)
        row["break_traffic"] = breaking_point([(x, g(c, "success_pct")) for c, x in TRAFFIC])
        for c, _ in SEA:
            row[f"swt_{c}"] = g(c, "swt")
            row[f"ok_{c}"] = g(c, "success_pct")
        rows.append(row)
    out = REPO / "out" / "sweeps" / "headline"
    out.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys()) if rows else []
    with open(out / "headline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(), w.writerows(rows)
    fmt = lambda v: "–" if v is None else (f"{v:.0f}" if isinstance(v, float) else str(v))
    md = ["| Policy / controller | Breaks at sea state | Breaks at width [m] | Breaks at traffic | Safe-and-fast: flat | SS2 | SS3 | SS4 | SS5 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        bp = lambda v: "–" if v is None else str(v)
        md.append(f"| {r['name']} | {bp(r['break_sea'])} | {bp(r['break_width_m'])} | {bp(r['break_traffic'])} | "
                  + " | ".join(fmt(r[f"swt_{c}"]) for c, _ in SEA) + " |")
    (out / "headline.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 4))
    colours = ["#888888", "#e09f3e", "#c8553d", "#3b6ea8", "#5b8e7d", "#7a5195", "#bc5090", "#ef5675"]
    for i, r in enumerate(rows):
        ys = [r[f"swt_{c}"] for c, _ in SEA]
        if all(y is None for y in ys):
            continue
        ax.plot([x for _, x in SEA], [float("nan") if y is None else y for y in ys], "o-", color=colours[i % len(colours)],
                label=r["name"])
    ax.axhline(50, color="#999999", lw=0.8, ls="--")
    ax.set_xticks([x for _, x in SEA], ["flat", "SS2", "SS3", "SS4", "SS5"])
    ax.set_ylabel("safe-and-fast score [%]"), ax.set_ylim(-3, 103), ax.grid(alpha=0.3), ax.legend(fontsize=7)
    ax.set_title("Success weighted by speed (each arrival counts min(1, 45 s / its time))")
    fig.tight_layout()
    fig.savefig(out / "headline.png", dpi=140)
    if not a.no_wandb:
        sys.path.insert(0, str(REPO / "tools"))
        from wandb_sync import api_key
        api_key()
        import wandb
        run = wandb.init(entity="astra-rl", project="usv-benchmark", id="headline-corridor",
                         name="headline metrics (breaking point, safe-and-fast)", job_type="analysis", resume="allow",
                         reinit=True)
        cell = lambda k, v: str(v) if k in ("who", "name") or k.startswith("break") else (None if v is None else float(v))
        run.log({"headline/table": wandb.Table(columns=keys, data=[[cell(k, r[k]) for k in keys] for r in rows]),
                 "headline/chart": wandb.Image(str(out / "headline.png"))})
        run.finish()


if __name__ == "__main__":
    main()
