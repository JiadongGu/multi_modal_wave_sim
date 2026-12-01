"""Run a queue of jobs one after another, each into its own run folder (runfmt.py). The dashboard reads the folders.

    python3 tools/runs/runq.py run   queues/night.json            # on the lab, in tmux, after `conda deactivate`
    python3 tools/runs/runq.py check queues/night.json            # validate only: print the commands, run nothing
    touch ~/runs/STOP                                              # finish the current job, then stop

A queue file is a JSON list of jobs:
    {"name": "tanker checks, flat", "kind": "check", "task": "Usv-Float-Tanker-v0",
     "script": "usv_lab/scripts/check_tanker.py", "args": ["--sea", "flat"], "timeout_s": 900,
     "env": {"USV_HULL_VISUAL": "wigley"}, "media": ["~/tanker_check/*.png"]}
`script` is a path inside the repo (usv_lab/scripts/...) or Isaac Lab's own trainer ("isaaclab:train" / "isaaclab:play").
Only those may run: the queue never executes an arbitrary command (the lab account is shared).
Every output line goes to the run's log.txt and through runfmt.parse_line, so checks and metrics appear live.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runfmt  # noqa: E402

ISAAC_SCRIPTS = {"isaaclab:train": "scripts/reinforcement_learning/train.py",
                 "isaaclab:play": "scripts/reinforcement_learning/play.py"}
GAP_S = float(os.environ.get("USV_QUEUE_GAP", "12"))   # Isaac sometimes segfaults when started right after another run


def validate(job: dict, repo: Path, isaaclab: Path) -> list[str]:
    """The command for a job, or ValueError if the job is not one of ours."""
    for key in ("name", "kind", "script"):
        if not job.get(key):
            raise ValueError(f"job is missing {key!r}: {job}")
    if job["kind"] not in runfmt.KINDS:
        raise ValueError(f"kind {job['kind']!r} not in {runfmt.KINDS}")
    args = job.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, (str, int, float)) for a in args):
        raise ValueError("args must be a list of strings or numbers")
    script = job["script"]
    if script in ISAAC_SCRIPTS:
        path = isaaclab / ISAAC_SCRIPTS[script]
    else:
        path = (repo / script).resolve()
        allowed = (repo / "usv_lab" / "scripts").resolve()
        if path.parent != allowed or path.suffix != ".py":
            raise ValueError(f"script must be a .py file in usv_lab/scripts (or {sorted(ISAAC_SCRIPTS)}), not {script!r}")
    if not path.exists():
        raise ValueError(f"script not found: {path}")
    for k in job.get("env", {}):
        if not k.startswith("USV_"):
            raise ValueError(f"only USV_* environment variables may be set by a job, not {k!r}")
    args = [os.path.expanduser(a) if isinstance(a, str) and a.startswith("~/") else str(a) for a in args]
    return [str(isaaclab / "isaaclab.sh"), "-p", str(path), *args]


def run_job(job: dict, run: runfmt.Run, cmd: list[str], cwd: Path) -> str:
    run.set_status("running")
    env = dict(os.environ, **{k: str(v) for k, v in job.get("env", {}).items()})
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, errors="replace")
    timed_out = threading.Event()

    def kill_after(seconds: float):
        try:
            proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            timed_out.set()
            proc.kill()

    threading.Thread(target=kill_after, args=(float(job.get("timeout_s", 1800)),), daemon=True).start()
    buf = ""
    assert proc.stdout is not None
    while True:
        chunk = proc.stdout.read(1)
        if not chunk:
            break
        if chunk in "\r\n":                                  # progress bars redraw with \r: treat as a line end
            if buf.strip():
                run.log(buf)
                run.ingest(buf, time.monotonic() - t0)
            buf = ""
        else:
            buf += chunk
    if buf.strip():
        run.log(buf)
        run.ingest(buf, time.monotonic() - t0)
    rc = proc.wait()
    for pattern in job.get("media", []):
        for f in sorted(glob.glob(os.path.expanduser(pattern)))[:40]:
            if os.path.getsize(f) < 50 * 2**20:
                shutil.copy2(f, run.path / "media" / os.path.basename(f))
    return run.finish(rc, timed_out=timed_out.is_set())


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["run", "check"])
    p.add_argument("queue")
    p.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    p.add_argument("--isaaclab", default="~/IsaacLab")
    p.add_argument("--root", default=str(runfmt.ROOT))
    args = p.parse_args()
    repo, isaaclab, root = Path(args.repo).expanduser(), Path(args.isaaclab).expanduser(), Path(args.root).expanduser()
    jobs = json.loads(Path(args.queue).read_text())
    cmds = [validate(j, repo, isaaclab) for j in jobs]                       # all checked before anything runs
    if args.action == "check":
        for j, c in zip(jobs, cmds):
            print(f"OK  {j['kind']:6s} {j['name']}: {' '.join(c)}")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    runs = [runfmt.Run.create(j["name"], j["kind"], j.get("task", ""), c, j.get("settings", {}), root=root, repo=repo)
            for j, c in zip(jobs, cmds)]
    state = {"queue": str(Path(args.queue).resolve()), "pid": os.getpid(), "started": runfmt.now(),
             "runs": [r.meta["id"] for r in runs], "current": None, "finished": None}
    state_path = root / "queue_state.json"

    def save_state():
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(state_path)

    save_state()
    stop = root / "STOP"
    for i, (job, run, cmd) in enumerate(zip(jobs, runs, cmds)):
        if stop.exists():
            for r in runs[i:]:
                r.set_status("cancelled")
            break
        state["current"] = run.meta["id"]
        save_state()
        status = run_job(job, run, cmd, isaaclab)
        print(f"{runfmt.now()} {status:8s} {run.meta['id']}", flush=True)
        time.sleep(GAP_S)
    state["current"], state["finished"] = None, runfmt.now()
    save_state()
    if stop.exists():
        stop.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
