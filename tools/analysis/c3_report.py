"""Study C + lidar height + sea transfer (10-11 Dec): figures and tables from ~/eval/c3 (eval_task.py --tag <who>_<cond>)
and the lidar detection measurements (tools/analysis/lidar_misses.py output).

    ~/.venvs/wandb/bin/python tools/analysis/c3_report.py [--lidar_txt <file>] [--no_wandb]
Writes out/sweeps/c3/: results.csv, heat_sea.png (trained x tested sea), heat_elev_policy.png (lidar height x sea),
heat_elev_sensor.png (lidar height x sea, share of obstacle beams seen; buoys separately), vop.png, tables.md.
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
from wandb_sync import LAB, api_key  # noqa: E402

CONDS = [("sea0", "flat"), ("sea2w", "SS2 chop"), ("sea3w", "SS3"), ("sea4w", "SS4"), ("sea5w", "SS5")]
NAMES = {"basic-calm-l06": "basic, trained calm (0.6 m), 34,560 steps", "basic-waves-l06": "basic, trained in waves (0.6 m), 34,560 steps",
         "vopboth-calm-l06": "VOP-Nav both, trained calm, 34,560 steps", "vopwave-waves-l06": "VOP-Nav both + wave-aware map, in waves, 34,560 steps",
         "basic-waves-l14-s1": "basic, trained in waves (1.4 m), full 57,600", "basic-calm-l14-s1": "basic, trained calm (1.4 m), full 76,800",
         "safespeed-plain": "SafeSpeedPilot, plain map", "safespeed-waveaware": "SafeSpeedPilot, wave-aware map",
         "basic-calm-l06-final": "basic, trained calm (0.6 m), full 57,600 steps",
         "basic-waves-l06-final": "basic, trained in waves (0.6 m), full 57,600 steps",
         "basic-ss3-l14": "basic, trained fixed SS3 (1.4 m), full 57,600", "basic-ss4-l14": "basic, trained fixed SS4 (1.4 m), full 57,600"}
# Study C policies are compared at checkpoint agent_34560 (60 % of the planned 57,600 steps; 11 Dec time budget); the
# basic 0.6 m runs also have full-budget rows ("-final"). The 1.4 m runs are full-budget runs from 8-9 Dec.
KEYS = ["success_pct", "collision_pct", "timeout_pct", "time_to_goal_s", "mean_speed_ms", "speed_weighted_success_pct",
        "collision_traffic_pct", "collision_obstacle_pct", "min_clearance_m", "roll_rms_deg", "lidar_water_pct", "success_ci95"]
T_REF = 45.0


def pull(local: Path) -> dict:
    local.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "-e", "ssh -o ConnectTimeout=10", f"{LAB}:eval/c3/", f"{local}/raw/"], check=False)
    out = {}
    for f in sorted((local / "raw").glob("result_*.json")):
        r = json.loads(f.read_text())
        tag = r.get("tag", "")
        if "_" in tag:
            who, cond = tag.rsplit("_", 1)
            out[(who, cond)] = r
    return out


def swt(r):
    v = r.get("speed_weighted_success_pct")
    if v is not None:
        return v
    t = r.get("time_to_goal_s")
    return 0.0 if t is None or t != t else r["success_pct"] * min(1.0, T_REF / t)


def breaking(points):
    pts = [(x, s) for x, s in points if s is not None]
    if not pts:
        return None
    if pts[0][1] < 50:
        return f"<{pts[0][0]}"
    for (x0, s0), (x1, s1) in zip(pts, pts[1:]):
        if s0 >= 50 > s1 and x1 - x0 > 2:
            return None                                       # crossing inside an untested gap (flat -> SS4 only)
        if s0 >= 50 > s1:
            return round(x0 + (s0 - 50) / (s0 - s1) * (x1 - x0), 1)
    return f">{pts[-1][0]}"


def heat(ax, rows, cols, grid, title, vmax=100, fmt="{:.0f}%"):
    import numpy as np
    im = ax.imshow(grid, cmap="viridis", vmin=0, vmax=vmax, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            ax.text(j, i, "–" if np.isnan(v) else fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if np.isnan(v) or v < 0.55 * vmax else "black")
    ax.set_xticks(range(len(cols)), cols), ax.set_yticks(range(len(rows)), rows), ax.set_title(title, fontsize=10)
    return im


def lidar_table(path: Path):
    """{(height, sea): {kind: seen %}} from lidar_misses.py output (lines 'lidar H m, sea S' then '  kind: seen X %')."""
    out, key = {}, None
    if not path or not path.exists():
        return out
    for line in path.read_text().splitlines():
        m = re.match(r"lidar ([0-9.]+) m, sea (\d)", line)
        if m:
            key = (float(m.group(1)), int(m.group(2)))
            out[key] = {}
            continue
        m = re.match(r"\s+(\w+)[^:]*: seen\s+([0-9.]+) %.*\(n=(\d+)\)", line)
        if m and key:
            out[key][m.group(1)] = (float(m.group(2)), int(m.group(3)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lidar_txt", nargs="*", default=[])
    ap.add_argument("--no_wandb", action="store_true")
    a = ap.parse_args()
    local = REPO / "out" / "sweeps" / "c3"
    res = pull(local)
    whos = [w for w in NAMES if any((w, c) in res for c, _ in CONDS)]
    with open(local / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["who", "condition", *KEYS])
        for (who, cond), r in sorted(res.items()):
            w.writerow([who, cond, *[r.get(k) for k in KEYS]])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    get = lambda who, cond, k="success_pct": (res[(who, cond)].get(k) if (who, cond) in res else None)
    G = lambda whos_, k="success_pct": np.array([[np.nan if get(w, c, k) is None else get(w, c, k) for c, _ in CONDS] for w in whos_], float)
    # 1. trained sea x tested sea (lidar 0.6 m, plus the 1.4 m ones and SafeSpeedPilot as references)
    # full-budget basic policies by training sea (0.6 m, then 1.4 m), the map policies (34,560 steps only), the controllers
    rows = [w for w in ("basic-calm-l06-final", "basic-waves-l06-final", "basic-calm-l14-s1", "basic-ss3-l14", "basic-ss4-l14",
                        "basic-waves-l14-s1", "vopboth-calm-l06", "vopwave-waves-l06", "safespeed-plain", "safespeed-waveaware")
            if w in whos]
    if rows:
        fig, ax = plt.subplots(figsize=(10, 0.6 * len(rows) + 1.6))
        im = heat(ax, [NAMES[r] for r in rows], [n for _, n in CONDS], G(rows), "Reached the goal (%): policy x tested sea")
        fig.colorbar(im, ax=ax), fig.tight_layout(), fig.savefig(local / "heat_sea.png", dpi=140), plt.close(fig)
    # 2. elevation, policy: same training, lidar 0.6 vs 1.4 m
    # full-budget runs on both sides (the 0.6 m waves run at 34,560 steps had not yet left the short-channel curriculum)
    er = [w for w in ("basic-calm-l06-final", "basic-calm-l14-s1", "basic-waves-l06-final", "basic-waves-l14-s1") if w in whos]
    if er:
        fig, ax = plt.subplots(figsize=(10, 0.6 * len(er) + 1.6))
        im = heat(ax, [NAMES[r] for r in er], [n for _, n in CONDS], G(er), "Lidar height: reached the goal (%)")
        fig.colorbar(im, ax=ax), fig.tight_layout(), fig.savefig(local / "heat_elev_policy.png", dpi=140), plt.close(fig)
    # 3. elevation, sensor: share of obstacle beams seen (all kinds pooled, and buoys)
    lt = {}
    for p in a.lidar_txt:
        lt.update(lidar_table(Path(p)))
    if lt:
        hs = sorted({h for h, _ in lt}); ss = sorted({s for _, s in lt})
        pooled = np.full((len(hs), len(ss)), np.nan); buoy = pooled.copy()
        for i, h in enumerate(hs):
            for j, s in enumerate(ss):
                d = lt.get((h, s))
                if not d:
                    continue
                tot = sum(n for _, n in d.values())
                pooled[i, j] = sum(p * n for p, n in d.values()) / max(tot, 1)
                if "buoy" in d:
                    buoy[i, j] = d["buoy"][0]
        fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(hs) + 1.8))
        heat(axes[0], [f"{h} m" for h in hs], [("flat" if s == 0 else f"SS{s}") for s in ss], pooled,
             "Obstacle beams seen (%), all kinds")
        im = heat(axes[1], [f"{h} m" for h in hs], [("flat" if s == 0 else f"SS{s}") for s in ss], buoy, "Buoy beams seen (%)")
        fig.colorbar(im, ax=axes), fig.savefig(local / "heat_elev_sensor.png", dpi=140, bbox_inches="tight"), plt.close(fig)
    # 4. VOP-Nav: success and collisions, basic vs both, by sea
    pairs = [("basic-calm-l06", "vopboth-calm-l06"), ("basic-waves-l06", "vopwave-waves-l06")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, k, lab in zip(axes, ("success_pct", "collision_pct"), ("reached the goal [%]", "collided [%]")):
        for (b, v), col in zip(pairs, (("#888888", "#c8553d"), ("#3b6ea8", "#e09f3e"))):
            for who, c in ((b, col[0]), (v, col[1])):
                if who in whos:
                    ax.plot(range(len(CONDS)), [np.nan if get(who, cc, k) is None else get(who, cc, k) for cc, _ in CONDS],
                            "o-", color=c, label=NAMES[who])
        ax.set_xticks(range(len(CONDS)), [n for _, n in CONDS]), ax.set_ylabel(lab), ax.set_ylim(-3, 103), ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("VOP-Nav in the corridor: safe-speed map as input + reward vs basic")
    fig.tight_layout(), fig.savefig(local / "vop.png", dpi=140), plt.close(fig)
    # 5. outcomes: goal / collision / time-out, flat and SS4
    ow = [w for w in NAMES if (w, "sea0") in res]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(ow) + 1.6), sharey=True)
    for ax, cond, title in zip(axes, ("sea0", "sea4w"), ("flat water", "sea state 4 (wind chop)")):
        y = np.arange(len(ow))
        left = np.zeros(len(ow))
        for k, col, lab in (("success_pct", "#2e7d4f", "goal"), ("collision_pct", "#b5482f", "collision"),
                            ("timeout_pct", "#9aa8b2", "time-out")):
            v = np.array([np.nan_to_num(get(w, cond, k) if get(w, cond, k) is not None else np.nan) for w in ow])
            ax.barh(y, v, left=left, color=col, label=lab)
            left += v
        ax.set_yticks(y, [NAMES[w] for w in ow], fontsize=8), ax.invert_yaxis(), ax.set_xlim(0, 100)
        ax.set_title(title, fontsize=10), ax.set_xlabel("% of 512 boats")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout(), fig.savefig(local / "outcomes.png", dpi=140), plt.close(fig)
    # tables
    md = ["| Policy / controller | " + " | ".join(n for _, n in CONDS) + " | Breaks at sea state | Safe-and-fast flat / SS4 |",
          "|---|" + "---|" * (len(CONDS) + 2)]
    seax = [("sea0", 0), ("sea2w", 2), ("sea3w", 3), ("sea4w", 4), ("sea5w", 5)]
    for who in whos:
        vals = [get(who, c) for c, _ in CONDS]
        bp = breaking([(x, get(who, c)) for c, x in seax])
        s0 = swt(res[(who, "sea0")]) if (who, "sea0") in res else None
        s4 = swt(res[(who, "sea4w")]) if (who, "sea4w") in res else None
        md.append(f"| {NAMES[who]} | " + " | ".join("–" if v is None else f"{v:.0f}" for v in vals)
                  + f" | {bp if bp is not None else '–'} | {'–' if s0 is None else f'{s0:.0f}'} / {'–' if s4 is None else f'{s4:.0f}'} |")
    (local / "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if not a.no_wandb:
        api_key()
        import wandb
        run = wandb.init(entity="astra-rl", project="usv-benchmark", id="c3-corridor", name="Study C + lidar height (10-11 Dec)",
                         job_type="analysis", resume="allow", reinit=True)
        imgs = {f"c3/{p.stem}": wandb.Image(str(p)) for p in local.glob("*.png")}
        run.log({**imgs, "c3/table": wandb.Table(columns=["who", "condition", *KEYS], data=[[w_, c_, *[
            str(r.get(k)) if isinstance(r.get(k), list) else r.get(k) for k in KEYS]] for (w_, c_), r in sorted(res.items())])})
        run.finish()


if __name__ == "__main__":
    main()
