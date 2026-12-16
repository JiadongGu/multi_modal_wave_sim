"""Run a queue of jobs one after another, each into its own run folder (runfmt.py). The dashboard reads the folders.

    python3 tools/runs/runq.py run   queues/night.json            # on the lab, in tmux, after `conda deactivate`
    python3 tools/runs/runq.py run   queues/next.json --wait      # one queue at a time: this one runs after it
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
import fcntl
import glob
import json
import os
import shutil
import signal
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
# Lab protocol (docs/LAB_PROTOCOL.md): every run must leave evidence, the GPU gets to cool, and until the 30 Nov hang is
# explained no job runs more worlds than this (the hang came during a 4,096-world benchmark).
MAX_ENVS = int(os.environ.get("USV_MAX_ENVS", "2048"))
# All jobs running at once (--slots): Jiadong, 9 Dec 2026, after 27 h stable with turbo off: two 2,048-world
# trainings may share the machine (docs/LAB_PROTOCOL.md).
MAX_TOTAL_ENVS = int(os.environ.get("USV_MAX_TOTAL_ENVS", "4096"))
NO_TURBO = Path("/sys/devices/system/cpu/intel_pstate/no_turbo")
# --slots: another job starts beside running ones only with this much GPU memory free (9 Dec: four evaluations with
# 48 traffic draws each ran the 24 GB card out of memory at start-up).
MIN_FREE_GPU_MB = float(os.environ.get("USV_MIN_FREE_GPU_MB", "6000"))
SLOT_STAGGER_S = float(os.environ.get("USV_SLOT_STAGGER", "60"))   # between starts beside running jobs


def gpu_free_mb() -> float:
    """Free GPU memory [MB]; inf when nvidia-smi is not there (tests, Mac)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return float("inf")


def turbo_off(path: Path = NO_TURBO) -> bool:
    """True when CPU boost is off (or the switch does not exist: not this lab machine). Above MAX_ENVS together the
    jobs only share the machine with boost off: it does not survive a reboot yet (docs/LAB_PROTOCOL.md)."""
    try:
        return path.read_text().strip() == "1"
    except OSError:
        return True
HOT_C, COOL_C = 83.0, 75.0
# CPUs to keep our jobs off (the lab machine's failing core 5 = CPUs 10 and 11, docs/LAB_PROTOCOL.md section F)
AVOID_CPUS = os.environ.get("USV_AVOID_CPUS", "")


def allowed_cpus(avoid: str, total: int | None = None) -> str:
    """taskset list of every CPU except `avoid` ("10,11"), e.g. "0-9,12-31". Empty: no restriction."""
    bad = {int(x) for x in avoid.replace(" ", "").split(",") if x.strip().isdigit()}
    if not bad:
        return ""
    total = total or os.cpu_count() or 1
    keep = [c for c in range(total) if c not in bad]
    runs, start = [], None
    for i, c in enumerate(keep):
        if start is None:
            start = c
        if i + 1 == len(keep) or keep[i + 1] != c + 1:
            runs.append(f"{start}-{c}" if c > start else f"{start}")
            start = None
    return ",".join(runs)


def num_envs_of(args: list[str]) -> int | None:
    for flag, value in zip(args, args[1:]):
        if flag == "--num_envs":
            try:
                return int(value)
            except ValueError:
                return None
    return None


def startup_crash(run: runfmt.Run, within_s: float = 90.0) -> bool:
    """Crashed early with a segfault and produced no result lines: the start-up flakiness worth one retry."""
    import datetime as _dt
    try:
        took = (_dt.datetime.fromisoformat(run.meta["ended"]) - _dt.datetime.fromisoformat(run.meta["started"])).total_seconds()
    except (KeyError, TypeError, ValueError):
        return False
    text = (run.path / "log.txt").read_text(errors="replace")
    return took < within_s and "Segmentation fault" in text and run.meta["summary"]["checks_total"] == 0


def health_fresh(folder: str = "~/health", max_age_s: float = 180.0) -> bool:
    """Is tools/lab/health.py writing? (its newest line is younger than max_age_s)"""
    import csv as _csv
    import datetime as _dt
    files = sorted(glob.glob(os.path.join(os.path.expanduser(folder), "health-*.csv")))
    if not files:
        return False
    with open(files[-1], newline="") as f:
        rows = list(_csv.DictReader(f))
    if not rows:
        return False
    try:
        t = _dt.datetime.fromisoformat(rows[-1]["time"])
    except (KeyError, ValueError):
        return False
    return (_dt.datetime.now(t.tzinfo) - t).total_seconds() < max_age_s


def gpu_temp() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.split()[0])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def wait_cool(read=gpu_temp, sleep=time.sleep, max_wait_s: float = 1800.0, every_s: float = 30.0) -> float:
    """If the GPU is at HOT_C or above, wait until it is below COOL_C (at most max_wait_s). Seconds waited."""
    t = read()
    if t is None or t < HOT_C:
        return 0.0
    waited = 0.0
    while waited < max_wait_s:
        sleep(every_s)
        waited += every_s
        t = read()
        if t is None or t < COOL_C:
            break
    return waited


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
    cmd = [str(isaaclab / "isaaclab.sh"), "-p", str(path), *args]
    cpus = allowed_cpus(AVOID_CPUS)
    if cpus and shutil.which("taskset"):
        cmd = ["taskset", "-c", cpus, *cmd]                      # every thread it starts inherits this
    return cmd


def run_job(job: dict, run: runfmt.Run, cmd: list[str], cwd: Path) -> str:
    run.set_status("running")
    env = dict(os.environ, **{k: str(v) for k, v in job.get("env", {}).items()})
    t0 = time.monotonic()
    # Its own process group: Isaac runs as launcher -> python.sh -> python, and killing only the launcher left the
    # training running past its timeout (7-8 Dec: "timeout" runs that went on to finish). A timeout stops the group.
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, errors="replace", start_new_session=True)
    timed_out = threading.Event()
    grace = float(os.environ.get("USV_KILL_GRACE", "15"))

    def kill_after(seconds: float):
        try:
            proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            timed_out.set()
            for sig, pause in ((signal.SIGTERM, grace), (signal.SIGKILL, 0.0)):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    return
                time.sleep(pause)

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


def run_one(job: dict, run: runfmt.Run, cmd: list[str], cwd: Path) -> str:
    """run_job plus the one retry after a start-up crash."""
    status = run_job(job, run, cmd, cwd)
    if status == "crashed" and startup_crash(run):
        print(f"{runfmt.now()} retry    {run.meta['id']} (crashed while starting)", flush=True)
        time.sleep(GAP_S)
        run.meta["note"] = "crashed while starting; retried once"
        run.meta["summary"] = {"checks_passed": 0, "checks_total": 0, "headline": None}
        (run.path / "checks.jsonl").write_text("")
        run.log("===== retry after a start-up crash =====")
        status = run_job(job, run, cmd, cwd)
    return status


def run_parallel(jobs, runs, cmds, cwd: Path, slots: int, stop: Path, state: dict, save_state) -> None:
    """Up to `slots` jobs at once, in queue order. Each job within MAX_ENVS; a job starts only when the worlds of every
    running job plus its own stay within MAX_TOTAL_ENVS (a job without --num_envs counts as 0: plain scripts). STOP
    cancels what has not started."""
    lock = threading.Lock()
    running: dict[int, tuple[threading.Thread, int]] = {}
    pending = list(range(len(jobs)))

    def worker(i: int) -> None:
        status = run_one(jobs[i], runs[i], cmds[i], cwd)
        print(f"{runfmt.now()} {status:8s} {runs[i].meta['id']}", flush=True)

    while pending or running:
        with lock:
            for i in [i for i, (t, _) in running.items() if not t.is_alive()]:
                running.pop(i)
            if stop.exists():
                for i in pending:
                    runs[i].set_status("cancelled")
                pending = []
            while pending and len(running) < slots:
                i = pending[0]
                n = num_envs_of(jobs[i].get("args", [])) or 0
                if n > MAX_ENVS:
                    pending.pop(0)
                    runs[i].meta["note"] = f"skipped: {n} worlds is above the protocol cap of {MAX_ENVS}"
                    runs[i].set_status("cancelled")
                    print(f"{runfmt.now()} skipped  {runs[i].meta['id']} ({n} worlds > cap {MAX_ENVS})", flush=True)
                    continue
                total = sum(w for _, w in running.values()) + n
                cap = MAX_TOTAL_ENVS if turbo_off() else MAX_ENVS
                if running and (total > cap or gpu_free_mb() < MIN_FREE_GPU_MB):
                    break                                         # wait for room
                pending.pop(0)
                t = threading.Thread(target=worker, args=(i,), daemon=True)
                running[i] = (t, n)
                t.start()
                time.sleep(max(GAP_S, SLOT_STAGGER_S if len(running) > 1 else 0.0))   # let it allocate before the next
            state["current"] = [runs[i].meta["id"] for i in running]
            save_state()
        time.sleep(2.0)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["run", "check"])
    p.add_argument("queue")
    p.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    p.add_argument("--isaaclab", default="~/IsaacLab")
    p.add_argument("--root", default=str(runfmt.ROOT))
    p.add_argument("--slots", type=int, default=1,
                   help="run up to this many jobs of the queue at once (evaluations are CPU-bound: ~1 core and ~20 %% "
                        "GPU each); the worlds of all running jobs together stay within USV_MAX_TOTAL_ENVS (4,096)")
    p.add_argument("--wait", action="store_true",
                   help="if another queue is running, wait for it to finish, then run (the way to chain queues)")
    args = p.parse_args()
    repo, isaaclab, root = Path(args.repo).expanduser(), Path(args.isaaclab).expanduser(), Path(args.root).expanduser()
    jobs = json.loads(Path(args.queue).read_text())
    cmds = [validate(j, repo, isaaclab) for j in jobs]                       # all checked before anything runs
    if args.action == "check":
        for j, c in zip(jobs, cmds):
            print(f"OK  {j['kind']:6s} {j['name']}: {' '.join(c)}")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    # One queue at a time on this machine (two queues sharing the GPU halve both; 7 Dec a queue ran twice). The lock
    # is held until this process exits, whatever ends it. --wait queues behind the running one instead of refusing.
    lock = open(root / "runq.lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        if not args.wait:
            print("refusing to run: another queue is running on this machine (runq.lock); add --wait to run after it",
                  flush=True)
            return 2
        print(f"{runfmt.now()} waiting for the queue ahead to finish (runq.lock)", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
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
    if not health_fresh() and os.environ.get("USV_ALLOW_NO_HEALTH") != "1":
        for r in runs:
            r.meta["note"] = "not run: the health logger is not writing (start tools/lab/health.py; docs/LAB_PROTOCOL.md)"
            r.set_status("cancelled")
        print("refusing to run: the health logger is not writing (tools/lab/health.py)", flush=True)
        state["current"], state["finished"] = None, runfmt.now()
        save_state()
        return 1
    if args.slots > 1:
        run_parallel(jobs, runs, cmds, isaaclab, args.slots, stop, state, save_state)
        jobs = []                                                 # the sequential loop below has nothing left
    for i, (job, run, cmd) in enumerate(zip(jobs, runs, cmds)):
        if stop.exists():
            for r in runs[i:]:
                r.set_status("cancelled")
            break
        n = num_envs_of(job.get("args", []))
        if n is not None and n > MAX_ENVS:
            run.meta["note"] = f"skipped: {n} worlds is above the protocol cap of {MAX_ENVS} (set USV_MAX_ENVS to allow)"
            run.set_status("cancelled")
            print(f"{runfmt.now()} skipped  {run.meta['id']} ({n} worlds > cap {MAX_ENVS})", flush=True)
            continue
        waited = wait_cool()
        if waited:
            run.meta["note"] = f"waited {waited:.0f} s for the GPU to cool below {COOL_C:.0f} C"
            run.save()
        state["current"] = run.meta["id"]
        save_state()
        status = run_job(job, run, cmd, isaaclab)
        if status == "crashed" and startup_crash(run):            # Isaac sometimes segfaults while starting: once more
            print(f"{runfmt.now()} retry    {run.meta['id']} (crashed while starting)", flush=True)
            time.sleep(GAP_S)
            run.meta["note"] = "crashed while starting; retried once"
            run.meta["summary"] = {"checks_passed": 0, "checks_total": 0, "headline": None}
            (run.path / "checks.jsonl").write_text("")
            run.log("===== retry after a start-up crash =====")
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
