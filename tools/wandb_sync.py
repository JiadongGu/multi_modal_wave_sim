"""Mirror a lab training run to W&B from the Mac, so no W&B key ever sits on the shared lab account.

    ~/.venvs/wandb/bin/python tools/wandb_sync.py                       # latest run of the default experiment, once
    ~/.venvs/wandb/bin/python tools/wandb_sync.py --watch 120           # re-sync every 2 min while a run trains
    ~/.venvs/wandb/bin/python tools/wandb_sync.py --run 2026-11-30_11-26-07_ppo_torch --experiment usv_hold_course
    ~/.venvs/wandb/bin/python tools/wandb_sync.py --recent 12 --watch 300   # every run of every task from the last
                                                                             # 12 h, re-synced every 5 min

Copies the run folder's logs, settings and videos (not checkpoints) into out/runs/, reads the TensorBoard file,
and logs only the steps and clips not uploaded yet (state in out/runs/<run>/.wandb_sync.json), so the same W&B run
grows as training goes. The API key comes from WANDB_API_KEY or, failing that, the macOS Keychain (service
"wandb"); it is never printed or written anywhere.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LAB = "multy-surya@100.77.125.24"
LAB_LOGS = "IsaacLab/logs/skrl"
REPO = Path(__file__).resolve().parents[1]


def sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def api_key() -> None:
    if not os.environ.get("WANDB_API_KEY"):
        os.environ["WANDB_API_KEY"] = sh(["security", "find-generic-password", "-s", "wandb", "-w"])


def latest_run(experiment: str) -> str:
    return sh(["ssh", "-o", "ConnectTimeout=10", LAB, f"ls -t {LAB_LOGS}/{experiment} | head -1"])


def pull(experiment: str, run: str, local: Path) -> None:
    local.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "-e", "ssh -o ConnectTimeout=10", "--exclude", "checkpoints",
                    f"{LAB}:{LAB_LOGS}/{experiment}/{run}/", f"{local}/"], check=True)


def scalars(local: Path) -> dict[int, dict[str, float]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    by_step: dict[int, dict[str, float]] = {}
    for f in sorted(local.glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags()["scalars"]:
            for e in ea.Scalars(tag):
                by_step.setdefault(e.step, {})[tag.replace(" / ", "/")] = e.value
    return by_step


def sync_once(args, wandb, run_obj, local: Path, state: dict) -> int:
    pull(args.experiment, args.run, local)
    new = 0
    for step, values in sorted(scalars(local).items()):
        if step > state["last_step"]:
            run_obj.log(values, step=step)
            state["last_step"] = step
            new += 1
    for clip in sorted(local.glob("videos/**/*.mp4"), key=lambda p: p.name):
        if clip.name not in state["clips"]:
            run_obj.log({"video": wandb.Video(str(clip), format="mp4", caption=clip.name)}, step=state["last_step"])
            state["clips"].append(clip.name)
            new += 1
    for f in sorted(local.glob("eval/result_*.json")):           # evaluation results: headline numbers
        r = json.loads(f.read_text())
        tag = f.stem.replace("result_", "eval/")
        for k, v in r.items():
            if isinstance(v, (int, float)) and k not in ("boats", "seed", "sea_state"):
                run_obj.summary[f"{tag}/{k}"] = v
    (local / ".wandb_sync.json").write_text(json.dumps(state))
    return new


def recent_runs(hours: float) -> list[tuple[str, str]]:
    """(experiment, run) for every skrl run on the lab whose folder changed in the last `hours`."""
    out = sh(["ssh", "-o", "ConnectTimeout=10", LAB,
              f"cd {LAB_LOGS} && find . -mindepth 2 -maxdepth 2 -type d -mmin -{int(hours * 60)} | sort"])
    pairs = [tuple(line[2:].split("/", 1)) for line in out.splitlines() if line.startswith("./")]
    return [(e, r) for e, r in pairs if e != "watch"]


def sync_run(args, experiment: str, run: str, once: bool) -> None:
    import wandb
    import yaml

    local = REPO / "out" / "runs" / experiment / run
    pull(experiment, run, local)
    state_path = local / ".wandb_sync.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"last_step": -1, "clips": []}
    manifest = json.loads((local / "run.json").read_text()) if (local / "run.json").exists() else {}
    agent = yaml.safe_load((local / "params" / "agent.yaml").read_text()) if (local / "params" / "agent.yaml").exists() else {}
    run_obj = wandb.init(entity=args.entity, project=args.project, id=run.replace(":", "-"), resume="allow",
                         name=f"{manifest.get('task', experiment)} {run}", job_type="train", group=experiment,
                         config={"task": manifest.get("task"), "experiment": experiment, "agent": agent},
                         settings=wandb.Settings(silent=True))
    args.experiment, args.run = experiment, run
    n = sync_once(args, wandb, run_obj, local, state)
    print(f"wandb_sync: {experiment}/{run}: {n} new entries (last step {state['last_step']}) -> {run_obj.url}", flush=True)
    run_obj.finish()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--recent", type=float, default=0.0, help="sync every run of every task changed in the last N hours")
    p.add_argument("--experiment", default="usv_hold_course", help="folder under ~/IsaacLab/logs/skrl on the lab")
    p.add_argument("--run", default=None, help="run folder (default: the newest)")
    p.add_argument("--entity", default="astra-rl", help="W&B team space (the key cannot write to 'models' or a personal space)")
    p.add_argument("--project", default="usv-benchmark")
    p.add_argument("--watch", type=float, default=0.0, help="re-sync every this many seconds (0: once)")
    p.add_argument("--idle_stop", type=float, default=600.0, help="with --watch: stop after this long with no new data")
    args = p.parse_args()
    if args.recent > 0:
        api_key()
        idle_since = time.monotonic()
        while True:
            # A dropped connection to the lab (ssh exit 255; it happened on 2 Dec) skips this pass, not the whole sync.
            try:
                pairs = recent_runs(args.recent)
            except subprocess.CalledProcessError as err:
                print(f"wandb_sync: lab unreachable (exit {err.returncode}); retrying next pass", flush=True)
                pairs = None
            for experiment, run in pairs or []:
                try:
                    sync_run(args, experiment, run, once=True)
                except Exception as err:                       # one run failing must not stop the others
                    print(f"wandb_sync: {experiment}/{run} failed this pass: {type(err).__name__}: {err}", flush=True)
            if pairs is None:                                  # unreachable: not idle, just wait and retry
                if args.watch <= 0:
                    break
                time.sleep(args.watch)
                continue
            if args.watch <= 0 or not pairs and time.monotonic() - idle_since > args.idle_stop:
                break
            idle_since = time.monotonic() if pairs else idle_since
            time.sleep(args.watch)
        return
    args.run = args.run or latest_run(args.experiment)
    local = REPO / "out" / "runs" / args.experiment / args.run
    pull(args.experiment, args.run, local)
    state_path = local / ".wandb_sync.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"last_step": -1, "clips": []}

    api_key()
    import wandb
    import yaml

    manifest = json.loads((local / "run.json").read_text()) if (local / "run.json").exists() else {}
    agent = yaml.safe_load((local / "params" / "agent.yaml").read_text()) if (local / "params" / "agent.yaml").exists() else {}
    run_obj = wandb.init(entity=args.entity, project=args.project, id=args.run.replace(":", "-"), resume="allow",
                         name=f"{manifest.get('task', args.experiment)} {args.run}", job_type="train",
                         config={"task": manifest.get("task"), "experiment": args.experiment, "agent": agent},
                         settings=wandb.Settings(silent=True))
    for f in ("params/agent.yaml", "params/env.yaml", "run.json"):
        if (local / f).exists():
            run_obj.save(str(local / f), base_path=str(local), policy="now")

    idle_since = time.monotonic()
    while True:
        n = sync_once(args, wandb, run_obj, local, state)
        print(f"wandb_sync: {n} new entries (last step {state['last_step']}, {len(state['clips'])} clips) -> "
              f"{run_obj.url}", flush=True)
        if args.watch <= 0:
            break
        idle_since = time.monotonic() if n else idle_since
        if time.monotonic() - idle_since > args.idle_stop:
            print("wandb_sync: no new data for a while; stopping", flush=True)
            break
        time.sleep(args.watch)
    run_obj.finish()


if __name__ == "__main__":
    sys.exit(main())
