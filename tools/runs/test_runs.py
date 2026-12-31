"""Run format, output parser and queue runner. No Isaac needed: a fake isaaclab.sh runs plain Python.

    python3 -m pytest tools/runs/test_runs.py
"""

import json
import os
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runfmt  # noqa: E402

spec_q = __import__("importlib.util").util.spec_from_file_location("usv_queue", HERE / "runq.py")
usv_queue = __import__("importlib.util").util.module_from_spec(spec_q)
spec_q.loader.exec_module(usv_queue)

# real lines from today's logs
LINES = {
    "check_pass": "CHECK PASS  E1 tanker floats at its design draft: CoM height vs design: worst 0.3 mm over 4 worlds",
    "check_fail": "CHECK FAIL  autopilot holds speed and heading in waves: |speed - 3.0| mean 0.431 m/s (max 1.768)",
    "check_info": "CHECK info ego: engine mass [4534.8] inertia diag [4109.9, 10546.3, 10546.3]",
    "check_summary": "CHECK SUMMARY 5/6 PASS",
    "water": "WATER SUMMARY PASS: 3/3 samples clean",
    "core": "CORE C3 W= 4096 clearance 16 obj x 12 pts ms           0.494  PASS",
    "bench": "BENCH clean: 47884.4 env-steps/s, 21.385 ms/step, 1.559 sim s per real s per boat",
    "lidar": "LIDAR timing n= 1024:    312.3 ms per scan, peak 1.26 GB",
    "eval": "EVAL policy 2026-11-30_21-11-56_ppo_torch: last 10 s mean |speed error| 0.14 m/s, mean |heading error| 3.3 deg, within 0.3 m/s and 10 deg: 89 %",
    "smoke": "SMOKE step  299  t= 10.00s  heave vs design: mean +0.039 m [-0.450, +0.545]  surge +3.64 m/s  tilt max  10.3 deg  resets so far 0  finite=True",
    "tqdm": " 39%|███▉      | 3736/9600 [02:50<02:33, 38.29it/s]",
    "diag": "DIAG SUMMARY level: worst over 2 s, 4 worlds: |roll| 33.8 deg, |pitch| 36.0 deg, |yaw rate| 232.0 deg/s",
    "evalr": "EVAL RESULT Usv-StationKeep-v0 trained sea state 5: success 87.5 % of 64 boats; final distance 1.10 m",
    "noise": "2026-11-30T14:37:47Z [1,327ms] [Warning] [carb] Failed to startup plugin carb.windowing-glfw.plugin",
}


def test_checks_are_recognised_and_info_lines_are_not():
    assert runfmt.parse_line(LINES["check_pass"]) == [("check", "E1 tanker floats at its design draft", True,
                                                       "CoM height vs design: worst 0.3 mm over 4 worlds")]
    assert runfmt.parse_line(LINES["check_fail"])[0][:3] == ("check", "autopilot holds speed and heading in waves", False)
    assert runfmt.parse_line(LINES["check_info"]) == [] and runfmt.parse_line(LINES["check_summary"]) == []
    assert runfmt.parse_line(LINES["water"])[0][:3] == ("check", "water summary", True)
    name, ok = runfmt.parse_line(LINES["core"])[0][1:3]
    assert ok and name.startswith("C3 W=4096 clearance")


def test_metrics_and_headlines():
    assert ("headline", "env-steps/s", 47884.4, "steps/s") in runfmt.parse_line(LINES["bench"])
    assert ("metric", "lidar_ms_n1024", 312.3) in runfmt.parse_line(LINES["lidar"])
    ev = runfmt.parse_line(LINES["eval"])
    assert ("metric", "in_tolerance_pct", 89.0) in ev and ("metric", "speed_error_m_s", 0.14) in ev
    assert ("metric", "tilt_max_deg", 10.3) in runfmt.parse_line(LINES["smoke"])
    tq = dict((n, v) for _, n, v in runfmt.parse_line(LINES["tqdm"]))
    assert abs(tq["progress_pct"] - 38.9167) < 1e-3 and tq["it_per_s"] == 38.29
    assert ("metric", "yaw_rate_max_deg_s", 232.0) in runfmt.parse_line(LINES["diag"])
    assert ("headline", "success", 87.5, "%") in runfmt.parse_line(LINES["evalr"])
    assert runfmt.parse_line(LINES["noise"]) == []


def test_run_folder_lifecycle(tmp_path):
    run = runfmt.Run.create("tanker checks", "check", "Usv-Float-Tanker-v0", ["x"], root=tmp_path)
    assert run.meta["status"] == "queued" and (run.path / "media").is_dir()
    run.set_status("running")
    for i, key in enumerate(("check_pass", "check_fail", "bench", "smoke")):
        run.ingest(LINES[key], float(i))
    assert run.finish(0) == "failed"                            # one check failed
    again = runfmt.Run(run.path)
    assert again.meta["summary"]["checks_passed"] == 1 and again.meta["summary"]["checks_total"] == 2
    assert again.meta["summary"]["headline"]["value"] == 47884.4
    assert again.metrics()["env_steps_per_s"] == [(2.0, 47884.4)]
    assert [c["pass"] for c in again.checks()] == [True, False]
    assert again.meta["started"] and again.meta["ended"]
    with pytest.raises(ValueError):
        runfmt.Run.create("x", "nonsense", root=tmp_path)


def test_status_rules(tmp_path):
    for rc, timed_out, checks, expected in ((0, False, [], "passed"), (1, False, [], "crashed"),
                                            (0, True, [], "timeout"), (0, False, [True, True], "passed")):
        run = runfmt.Run.create(f"r{rc}{timed_out}{len(checks)}", "check", root=tmp_path)
        for ok in checks:
            run.check("c", ok)
        assert run.finish(rc, timed_out) == expected


def fake_lab(tmp_path):
    """A repo with one script and an isaaclab.sh that runs `python3 <script> args...` (dropping -p)."""
    repo, lab = tmp_path / "repo", tmp_path / "IsaacLab"
    (repo / "usv_lab" / "scripts").mkdir(parents=True)
    lab.mkdir()
    (repo / "usv_lab" / "scripts" / "fake.py").write_text(textwrap.dedent("""
        import os, sys, time
        if "--segv-once" in sys.argv:
            flag = os.path.join(os.path.dirname(os.path.abspath(__file__)), "segv.flag")
            if not os.path.exists(flag):
                open(flag, "w").close(); print("Segmentation fault (core dumped)"); sys.exit(139)
        print("CHECK PASS  first: fine", flush=True)
        print(" 50%|#####     | 5/10 [00:01<00:01, 9.5it/s]", end="\\r", flush=True)
        print("CHECK " + ("FAIL" if "--fail" in sys.argv else "PASS") + "  second: env " + os.environ.get("USV_X", "-"), flush=True)
        if "--sleep" in sys.argv: time.sleep(30)
        if "--crash" in sys.argv: sys.exit(3)
        if "--tree" in sys.argv:                      # like Isaac: the real work is a grandchild holding stdout
            import subprocess
            kid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kid.pid"), "w").write(str(kid.pid))
            kid.wait()
    """))
    sh = lab / "isaaclab.sh"
    sh.write_text(f"#!/bin/bash\nshift\nexec {sys.executable} \"$@\"\n")
    sh.chmod(sh.stat().st_mode | stat.S_IEXEC)
    return repo, lab


def test_queue_runs_jobs_in_order_and_records_them(tmp_path):
    repo, lab = fake_lab(tmp_path)
    jobs = [{"name": "ok", "kind": "check", "script": "usv_lab/scripts/fake.py", "env": {"USV_X": "7"}},
            {"name": "fails", "kind": "check", "script": "usv_lab/scripts/fake.py", "args": ["--fail"]},
            {"name": "crashes", "kind": "check", "script": "usv_lab/scripts/fake.py", "args": ["--crash"]},
            {"name": "too slow", "kind": "check", "script": "usv_lab/scripts/fake.py", "args": ["--sleep"], "timeout_s": 2}]
    q = tmp_path / "q.json"
    q.write_text(json.dumps(jobs))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", USV_QUEUE_GAP="0", USV_ALLOW_NO_HEALTH="1")
    out = subprocess.run([sys.executable, str(HERE / "runq.py"), "run", str(q), "--repo", str(repo), "--isaaclab", str(lab),
                          "--root", str(tmp_path / "runs")], capture_output=True, text=True, timeout=120, env=env)
    assert out.returncode == 0, out.stderr
    runs = {r.meta["name"]: r for r in runfmt.list_runs(tmp_path / "runs")}
    assert {n: r.meta["status"] for n, r in runs.items()} == {"ok": "passed", "fails": "failed", "crashes": "crashed",
                                                               "too slow": "timeout"}
    assert runs["ok"].checks()[1]["detail"] == "env 7"                       # job env reached the script
    assert runs["ok"].metrics()["it_per_s"][0][1] == 9.5                     # \r-terminated progress line parsed
    state = json.loads((tmp_path / "runs" / "queue_state.json").read_text())
    assert state["finished"] and state["current"] is None and len(state["runs"]) == 4


def test_queue_refuses_anything_that_is_not_ours(tmp_path):
    repo, lab = fake_lab(tmp_path)
    bad = [{"name": "x", "kind": "check", "script": "../../etc/passwd"},
           {"name": "x", "kind": "check", "script": "tools/runs/runq.py"},
           {"name": "x", "kind": "check", "script": "usv_lab/scripts/fake.py", "env": {"LD_PRELOAD": "evil.so"}},
           {"name": "x", "kind": "check", "script": "usv_lab/scripts/fake.py", "args": "--oops"},
           {"name": "x", "kind": "weird", "script": "usv_lab/scripts/fake.py"}]
    for job in bad:
        with pytest.raises(ValueError):
            usv_queue.validate(job, repo, lab)
    with pytest.raises(ValueError):                                           # Isaac Lab's trainer, but not installed
        usv_queue.validate({"name": "t", "kind": "train", "script": "isaaclab:train"}, repo, lab)
    (lab / "scripts" / "reinforcement_learning").mkdir(parents=True)
    (lab / "scripts" / "reinforcement_learning" / "train.py").write_text("")
    cmd = usv_queue.validate({"name": "t", "kind": "train", "script": "isaaclab:train", "args": ["--num_envs", 64]}, repo, lab)
    assert cmd[1:] == ["-p", str(lab / "scripts/reinforcement_learning/train.py"), "--num_envs", "64"]
    cmd = usv_queue.validate({"name": "t", "kind": "check", "script": "usv_lab/scripts/fake.py", "args": ["--out", "~/x"]}, repo, lab)
    assert cmd[-1] == os.path.expanduser("~/x")                              # no shell: the runner expands ~ itself


def test_ingest_an_old_batch_folder(tmp_path):
    spec = __import__("importlib.util").util.spec_from_file_location("ingest", HERE / "ingest.py")
    ingest = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(ingest)
    batch = tmp_path / "night1"
    (batch / "T_flat").mkdir(parents=True)
    (batch / "done.txt").write_text("23:00:11 start T_flat\n23:00:40 end T_flat rc=0\n23:01:00 start E6_bench\n")
    (batch / "T_flat.log").write_text(LINES["check_pass"] + "\n" + LINES["check_fail"] + "\n")
    (batch / "E6_bench.log").write_text(LINES["bench"] + "\n")
    (batch / "T_flat" / "ego.png").write_bytes(b"\x89PNG")
    made = ingest.ingest(batch, "2026-11-30", tmp_path / "runs")
    runs = {r.meta["name"]: r for r in runfmt.list_runs(tmp_path / "runs")}
    assert len(made) == 2 and runs["T_flat"].meta["status"] == "failed" and runs["T_flat"].media() == ["ego.png"]
    assert runs["E6_bench"].meta["status"] == "crashed" and runs["E6_bench"].meta["kind"] == "bench"   # never ended
    assert runs["T_flat"].meta["started"] == "2026-11-30T23:00:11"
    assert ingest.ingest(batch, "2026-11-30", tmp_path / "runs") == []                                    # idempotent


def test_protocol_guards(tmp_path, monkeypatch):
    assert usv_queue.num_envs_of(["--task", "x", "--num_envs", "4096"]) == 4096 and usv_queue.num_envs_of(["--x"]) is None
    # health logger freshness
    h = tmp_path / "health"
    h.mkdir()
    assert not usv_queue.health_fresh(str(h))
    import datetime as dt
    now = dt.datetime.now().astimezone()
    (h / "health-x.csv").write_text(f"time,load1\n{(now - dt.timedelta(minutes=10)).isoformat()},1\n")
    assert not usv_queue.health_fresh(str(h))
    (h / "health-y.csv").write_text(f"time,load1\n{now.isoformat()},1\n")
    assert usv_queue.health_fresh(str(h))
    # GPU cool-down: hot, then cooling
    temps = iter([86.0, 84.0, 79.0, 74.0])
    naps = []
    assert usv_queue.wait_cool(read=lambda: next(temps), sleep=naps.append, every_s=30) == 90 and len(naps) == 3
    assert usv_queue.wait_cool(read=lambda: 60.0, sleep=naps.append) == 0.0
    assert usv_queue.wait_cool(read=lambda: None, sleep=naps.append) == 0.0


def test_queue_skips_jobs_above_the_world_cap_and_refuses_without_health(tmp_path):
    repo, lab = fake_lab(tmp_path)
    jobs = [{"name": "big", "kind": "bench", "script": "usv_lab/scripts/fake.py", "args": ["--num_envs", "4096"]},
            {"name": "small", "kind": "check", "script": "usv_lab/scripts/fake.py", "args": ["--num_envs", "1024"]}]
    q = tmp_path / "q.json"
    q.write_text(json.dumps(jobs))
    base = [sys.executable, str(HERE / "runq.py"), "run", str(q), "--repo", str(repo), "--isaaclab", str(lab)]
    env = dict(os.environ, USV_QUEUE_GAP="0", USV_ALLOW_NO_HEALTH="1", USV_MAX_ENVS="2048")
    assert subprocess.run(base + ["--root", str(tmp_path / "a")], env=env, capture_output=True, timeout=120).returncode == 0
    runs = {r.meta["name"]: r.meta for r in runfmt.list_runs(tmp_path / "a")}
    assert runs["big"]["status"] == "cancelled" and "cap" in runs["big"]["note"] and runs["small"]["status"] == "passed"
    env.pop("USV_ALLOW_NO_HEALTH")
    env["HOME"] = str(tmp_path)                                   # no ~/health here
    out = subprocess.run(base + ["--root", str(tmp_path / "b")], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 1 and "health logger" in out.stdout
    assert all(r.meta["status"] == "cancelled" for r in runfmt.list_runs(tmp_path / "b"))


def test_cpu_avoid_list():
    assert usv_queue.allowed_cpus("", 32) == ""
    assert usv_queue.allowed_cpus("10,11", 32) == "0-9,12-31"
    assert usv_queue.allowed_cpus("0", 4) == "1-3" and usv_queue.allowed_cpus("3", 4) == "0-2"
    assert usv_queue.allowed_cpus("1, 3", 6) == "0,2,4-5"


def test_a_start_up_segfault_is_retried_once(tmp_path):
    repo, lab = fake_lab(tmp_path)
    jobs = [{"name": "flaky start", "kind": "check", "script": "usv_lab/scripts/fake.py", "args": ["--segv-once"]},
            {"name": "real crash", "kind": "check", "script": "usv_lab/scripts/fake.py", "args": ["--crash"]}]
    q = tmp_path / "q.json"
    q.write_text(json.dumps(jobs))
    env = dict(os.environ, USV_QUEUE_GAP="0", USV_ALLOW_NO_HEALTH="1")
    out = subprocess.run([sys.executable, str(HERE / "runq.py"), "run", str(q), "--repo", str(repo), "--isaaclab", str(lab),
                          "--root", str(tmp_path / "r")], env=env, capture_output=True, text=True, timeout=120)
    runs = {r.meta["name"]: r for r in runfmt.list_runs(tmp_path / "r")}
    assert runs["flaky start"].meta["status"] == "passed" and "retried" in runs["flaky start"].meta["note"]
    assert runs["real crash"].meta["status"] == "crashed" and out.stdout.count("retry") == 1


def test_same_second_names_that_share_a_stem_get_separate_folders(tmp_path):
    a = runfmt.Run.create("eval Usv-Refuel-Residual-v0 run 1 agent_3840 sea state 3", "eval", root=tmp_path)
    b = runfmt.Run.create("eval Usv-Refuel-Residual-v0 run 1 agent_3840 sea state 5", "eval", root=tmp_path)
    assert a.path != b.path and a.path.exists() and b.path.exists()


def test_one_queue_at_a_time_and_wait_chains(tmp_path):
    """A second queue is refused while one runs (no run folders made); with --wait it runs after the first ends."""
    repo, lab = fake_lab(tmp_path)
    slow = tmp_path / "slow.json"
    slow.write_text(json.dumps([{"name": "slow", "kind": "check", "script": "usv_lab/scripts/fake.py", "args": ["--sleep"],
                                 "timeout_s": 4}]))
    quick = tmp_path / "quick.json"
    quick.write_text(json.dumps([{"name": "quick", "kind": "check", "script": "usv_lab/scripts/fake.py"}]))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", USV_QUEUE_GAP="0", USV_ALLOW_NO_HEALTH="1")
    base = [sys.executable, str(HERE / "runq.py"), "run"]
    tail = ["--repo", str(repo), "--isaaclab", str(lab), "--root", str(tmp_path / "runs")]
    first = subprocess.Popen(base + [str(slow)] + tail, env=env, stdout=subprocess.PIPE, text=True)
    deadline = time.time() + 30
    while not list((tmp_path / "runs").glob("*slow*")) and time.time() < deadline:
        time.sleep(0.1)
    time.sleep(0.5)
    refused = subprocess.run(base + [str(quick)] + tail, env=env, capture_output=True, text=True, timeout=60)
    assert refused.returncode == 2 and "another queue is running" in refused.stdout
    assert not list((tmp_path / "runs").glob("*quick*"))                    # refused before making any run folder
    chained = subprocess.run(base + [str(quick), "--wait"] + tail, env=env, capture_output=True, text=True, timeout=120)
    first.wait(timeout=60)
    assert chained.returncode == 0 and "waiting for the queue ahead" in chained.stdout
    runs = {r.meta["name"]: r.meta for r in runfmt.list_runs(tmp_path / "runs")}
    assert runs["slow"]["status"] == "timeout" and runs["quick"]["status"] == "passed"
    assert runs["quick"]["started"] >= runs["slow"]["ended"]                 # ran after the first queue, not beside it


def test_a_timeout_stops_the_whole_job_not_just_its_launcher(tmp_path):
    """The job's grandchild (Isaac's python under isaaclab.sh) must die at the timeout too, and the queue move on."""
    repo, lab = fake_lab(tmp_path)
    q = tmp_path / "q.json"
    q.write_text(json.dumps([{"name": "tree", "kind": "check", "script": "usv_lab/scripts/fake.py", "args": ["--tree"],
                              "timeout_s": 2}]))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", USV_QUEUE_GAP="0", USV_ALLOW_NO_HEALTH="1", USV_KILL_GRACE="1")
    t0 = time.time()
    out = subprocess.run([sys.executable, str(HERE / "runq.py"), "run", str(q), "--repo", str(repo), "--isaaclab", str(lab),
                          "--root", str(tmp_path / "runs")], capture_output=True, text=True, timeout=60, env=env)
    assert out.returncode == 0 and time.time() - t0 < 20, out.stdout     # not the grandchild's 60 s
    pid = int((repo / "usv_lab" / "scripts" / "kid.pid").read_text())
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert [r.meta["status"] for r in runfmt.list_runs(tmp_path / "runs")] == ["timeout"]


def test_slots_run_jobs_side_by_side_within_the_world_cap(tmp_path):
    """--slots 3: three small jobs overlap; with USV_MAX_TOTAL_ENVS 150 two 100-world jobs may not overlap."""
    repo, lab = fake_lab(tmp_path)
    job = lambda name, n: {"name": name, "kind": "check", "script": "usv_lab/scripts/fake.py",
                           "args": ["--sleep", "--num_envs", str(n)], "timeout_s": 3}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", USV_QUEUE_GAP="0", USV_ALLOW_NO_HEALTH="1", USV_KILL_GRACE="1",
               USV_SLOT_STAGGER="0", USV_MIN_FREE_GPU_MB="0")              # whatever other programs hold on the real card
    base = [sys.executable, str(HERE / "runq.py"), "run"]
    small = tmp_path / "small.json"
    small.write_text(json.dumps([job("a", 10), job("b", 10), job("c", 10)]))
    t0 = time.time()
    out = subprocess.run(base + [str(small), "--slots", "3", "--repo", str(repo), "--isaaclab", str(lab), "--root",
                                 str(tmp_path / "r1")], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert time.time() - t0 < 8                                              # ~3 s together, not ~9 s one by one
    meta = [r.meta for r in runfmt.list_runs(tmp_path / "r1")]
    assert {m["status"] for m in meta} == {"timeout"} and len(meta) == 3
    big = tmp_path / "big.json"
    big.write_text(json.dumps([job("x", 100), job("y", 100)]))
    out = subprocess.run(base + [str(big), "--slots", "2", "--repo", str(repo), "--isaaclab", str(lab), "--root",
                                 str(tmp_path / "r2")], env=dict(env, USV_MAX_TOTAL_ENVS="150"), capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    runs = {r.meta["name"]: r.meta for r in runfmt.list_runs(tmp_path / "r2")}
    assert runs["y"]["started"] >= runs["x"]["ended"]                        # 200 worlds would exceed the cap
    assert {m["status"] for m in runs.values()} == {"timeout"}                # each within the per-job cap (2,048)


def test_turbo_switch_reading(tmp_path):
    import runq
    f = tmp_path / "no_turbo"
    f.write_text("1\n")
    assert runq.turbo_off(f)
    f.write_text("0\n")
    assert not runq.turbo_off(f)
    assert runq.turbo_off(tmp_path / "missing")
