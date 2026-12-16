"""Lidar height study (11 Dec): which lidar height to train at, then trained-sea x tested-sea at that height.

Round 1: fixed SS3 (no sea curriculum to get stuck in) at 0.6 / 1.0 / 1.4 m, seeds 1 and 2, full 1800 iterations.
Pick: the height with the highest mean goal rate over the five test seas (flat, SS2-5 wind) and both seeds.
Round 2: calm, fixed SS4 and the wave curriculum at that height (seed 1); with round 1's SS3 runs that fills the
trained x tested table. Every policy is tested on 512 boats at flat / SS2-5 wind (eval_task.py, seed 11).

    python3 tools/runs/lidar_study.py train1 --out q.json            # round 1 training queue
    python3 tools/runs/lidar_study.py smoke --out q.json             # 2-iteration smoke of two new tasks
    python3 tools/runs/lidar_study.py check --since <stamp>          # the smoke runs carry the right lidar height
    python3 tools/runs/lidar_study.py evalq --round 1 --since <stamp> --out q.json [--skip_done]
    python3 tools/runs/lidar_study.py pick                           # prints the table, writes ~/runs/lidar_study_pick.json
    python3 tools/runs/lidar_study.py train2 --out q.json            # round 2 at the picked height
    python3 tools/runs/lidar_study.py evalq --round 2 --since <stamp> --out q.json
Stdlib only (runs with the lab's system python3, like runq.py).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

HEIGHTS = {0.6: "", 1.0: "L10", 1.4: "L14"}
SEAS = ("calm", "ss3", "ss4", "waves")
TESTS = (("sea0", 0, False), ("sea2w", 2, True), ("sea3w", 3, True), ("sea4w", 4, True), ("sea5w", 5, True))
SEEDS1 = (1, 2)
ITERS, FINAL = 1800, "agent_57600.pt"
LOGS = Path(os.path.expanduser("~/IsaacLab/logs/skrl"))
EVAL_OUT = "~/eval/lh"
PICK = Path(os.path.expanduser("~/runs/lidar_study_pick.json"))


def task(sea: str, h: float) -> str:
    s = {"calm": "", "ss3": "SS3-", "ss4": "SS4-", "waves": "Waves-"}[sea]
    return f"Usv-Corridor-{s}{HEIGHTS[h] + '-' if HEIGHTS[h] else ''}v0"


def experiment(sea: str, h: float) -> str:
    return "usv_corridor" + ("" if sea == "calm" else f"_{sea}") + (f"_{HEIGHTS[h].lower()}" if HEIGHTS[h] else "")


def train_job(sea: str, h: float, seed: int, iters: int = ITERS, envs: int = 2048) -> dict:
    t = task(sea, h)
    return {"name": f"train {t} lidar {h} m seed {seed}", "kind": "train", "task": t, "script": "isaaclab:train",
            "args": ["--rl_library", "skrl", "--task", t, "--num_envs", str(envs), "--max_iterations", str(iters),
                     "--seed", str(seed)], "timeout_s": 21600}


def round1() -> list[tuple[str, float, int]]:
    # paired so each pair (2 slots) mixes heights: a slow height does not hold up one whole seed
    return [("ss3", 0.6, 1), ("ss3", 1.0, 1), ("ss3", 1.4, 1), ("ss3", 0.6, 2), ("ss3", 1.0, 2), ("ss3", 1.4, 2)]


def round2(h: float, seed: int = 1, seas: tuple = ("calm", "ss4", "waves")) -> list[tuple[str, float, int]]:
    return [(sea, h, seed) for sea in seas]


def run_seed(run: Path) -> int | None:
    f = run / "params" / "agent.yaml"
    if not f.exists():
        return None
    m = re.search(r"^seed:\s*(\d+)", f.read_text(), re.M)
    return int(m.group(1)) if m else None


def run_lidar_z(run: Path) -> float | None:
    """The lidar mount height (z, above the CoM) saved in the run's env.yaml."""
    f = run / "params" / "env.yaml"
    if not f.exists():
        return None
    m = re.search(r"^lidar:\n(?:  .*\n)*?  mount: !!python/tuple\n  - (\S+)\n  - (\S+)\n  - (\S+)", f.read_text(), re.M)
    return float(m.group(3)) if m else None


def find_run(sea: str, h: float, seed: int, since: str, logs: Path = LOGS, need: str | None = FINAL) -> Path | None:
    """Newest run folder of this experiment started at/after `since` (YYYY-mm-dd_HH-MM-SS) with this seed."""
    hits = []
    for d in sorted(glob.glob(str(logs / experiment(sea, h) / "*_ppo_torch"))):
        p = Path(d)
        if p.name[:19] >= since and run_seed(p) == seed and (need is None or (p / "checkpoints" / need).exists()):
            hits.append(p)
    return hits[-1] if hits else None


def tag(sea: str, h: float, seed: int, cond: str) -> str:
    return f"lh-{sea}-h{int(round(h * 10)):02d}-s{seed}_{cond}"


def eval_jobs(runs: list[tuple[str, float, int]], since: str, logs: Path = LOGS) -> tuple[list[dict], list[str]]:
    jobs, missing = [], []
    found = {r: find_run(*r, since, logs) for r in runs}
    for cond, code, wind in TESTS:                  # interleaved: every policy's row fills evenly
        for (sea, h, seed), run in found.items():
            if run is None:
                if cond == "sea0":
                    missing.append(f"{task(sea, h)} seed {seed}")
                continue
            a = ["--task", task(sea, h), "--policy", "trained", "--run", str(run), "--checkpoint", FINAL,
                 "--sea_state", str(code)] + (["--wind"] if wind else []) + [
                 "--num_envs", "512", "--seed", "11", "--tag", tag(sea, h, seed, cond), "--out", EVAL_OUT]
            jobs.append({"name": f"lh {sea} lidar {h} m seed {seed} {cond}", "kind": "eval", "task": task(sea, h),
                         "script": "usv_lab/scripts/eval_task.py", "args": a, "timeout_s": 2400})
    return jobs, missing


def results(path: str = EVAL_OUT) -> dict:
    out = {}
    for f in glob.glob(os.path.join(os.path.expanduser(path), "result_*.json")):
        r = json.loads(Path(f).read_text())
        m = re.match(r"lh-(\w+)-h(\d\d)-s(\d+)_(\w+)$", r.get("tag", ""))
        if m:
            out[(m.group(1), int(m.group(2)) / 10, int(m.group(3)), m.group(4))] = r
    return out


def pick(res: dict) -> tuple[float | None, dict]:
    """Height with the best mean goal rate over all five test seas and both seeds (round 1 only; complete rows only)."""
    scores = {}
    for h in HEIGHTS:
        vals = [res[("ss3", h, s, c)]["success_pct"] for s in SEEDS1 for c, _, _ in TESTS if ("ss3", h, s, c) in res]
        if len(vals) == len(SEEDS1) * len(TESTS):
            scores[h] = sum(vals) / len(vals)
    # every height must be complete: a crashed test must stop the study, not quietly hand the pick to the heights that
    # ran (12 Dec: the 1.0 / 1.4 m tests crashed and 0.6 m was picked as the only complete row)
    best = max(scores, key=scores.get) if len(scores) == len(HEIGHTS) else None
    return best, scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train1", "smoke", "check", "evalq", "pick", "train2"])
    ap.add_argument("--out", default="")
    ap.add_argument("--since", default="")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--height", type=float, default=None, help="train2 / evalq 2: override the picked height")
    ap.add_argument("--seed", type=int, default=1, help="train2 / evalq 2: training seed (16 Dec: second seeds)")
    ap.add_argument("--seas", default="calm,ss4,waves", help="train2 / evalq 2: training seas, comma-separated, in order")
    ap.add_argument("--skip_done", action="store_true", help="evalq: leave out tests whose result is already in ~/eval/lh")
    a = ap.parse_args()

    def write(jobs):
        Path(a.out).write_text(json.dumps(jobs, indent=1))
        print(f"{len(jobs)} jobs -> {a.out}")

    def picked():
        if a.height is not None:
            return a.height
        return json.loads(PICK.read_text())["height"]

    if a.cmd == "train1":
        write([train_job(*r) for r in round1()])
    elif a.cmd == "smoke":
        write([train_job("ss3", 1.0, 99, iters=2, envs=64), train_job("calm", 1.4, 99, iters=2, envs=64)])
    elif a.cmd == "check":
        bad = 0
        for sea, h in (("ss3", 1.0), ("calm", 1.4)):
            run = find_run(sea, h, 99, a.since, need=None)
            z = run_lidar_z(run) if run else None
            ok = z is not None and abs(z - (h + 0.1)) < 1e-6
            print(f"smoke {task(sea, h)}: run {run}, lidar z {z} (want {h + 0.1:.1f}) {'ok' if ok else 'BAD'}")
            bad += not ok
        return 1 if bad else 0
    elif a.cmd == "evalq":
        runs = round1() if a.round == 1 else round2(picked(), a.seed, tuple(a.seas.split(",")))
        jobs, missing = eval_jobs(runs, a.since)
        if a.skip_done:
            done = {f"lh-{k[0]}-h{int(round(k[1] * 10)):02d}-s{k[2]}_{k[3]}" for k in results()}
            jobs = [j for j in jobs if j["args"][j["args"].index("--tag") + 1] not in done]
        for m in missing:
            print(f"missing (no finished run since {a.since}): {m}")
        write(jobs)
        return 1 if not jobs else 0
    elif a.cmd == "pick":
        best, scores = pick(results())
        for h, s in sorted(scores.items()):
            print(f"lidar {h} m: mean goal {s:.1f} % (flat, SS2-5; seeds {SEEDS1})")
        if best is None:
            print(f"incomplete: {sorted(set(HEIGHTS) - set(scores))} m lack full results; nothing picked")
            return 1
        PICK.write_text(json.dumps({"height": best, "scores": {str(k): v for k, v in scores.items()}}))
        print(f"picked {best} m -> {PICK}")
    elif a.cmd == "train2":
        write([train_job(*r) for r in round2(picked(), a.seed, tuple(a.seas.split(",")))])
    return 0


if __name__ == "__main__":
    sys.exit(main())
