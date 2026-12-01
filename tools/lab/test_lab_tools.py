"""Lab diagnostics: the logger writes well-formed lines anywhere (even without GPU tools); the post-mortem verdicts.

    python3 -m pytest tools/lab/test_lab_tools.py
"""

import csv
import datetime as dt
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


health, postmortem = load("health"), load("postmortem")


def test_one_sample_is_a_full_line_even_without_gpu_tools(tmp_path):
    out = subprocess.run([sys.executable, str(HERE / "health.py"), "--once", "--out", str(tmp_path)],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    files = list(tmp_path.glob("health-*.csv"))
    assert len(files) == 1
    rows = list(csv.DictReader(open(files[0])))
    assert len(rows) == 1 and list(rows[0]) == health.COLUMNS
    assert dt.datetime.fromisoformat(rows[0]["time"])                  # parseable, with a time zone
    assert rows[0]["load1"] != "" and rows[0]["disk_free_gb"] != ""    # these exist on any Unix


def test_lines_append_and_keep_one_header(tmp_path):
    path = tmp_path / "h.csv"
    for _ in range(3):
        health.append(str(path), health.sample())
    text = path.read_text().splitlines()
    assert sum(1 for line in text if line.startswith("time,")) == 1 and len(text) == 4


def fake_log(folder, start, minutes, gap=None, offline=None, temps=None):
    """Write a health CSV: one line a minute; `gap` = (from_min, to_min) with no lines; `offline` = minutes range."""
    path = folder / f"health-{start.date().isoformat()}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=health.COLUMNS)
        w.writeheader()
        for m in range(minutes):
            if gap and gap[0] < m < gap[1]:
                continue
            row = {c: "" for c in health.COLUMNS}
            row["time"] = (start + dt.timedelta(minutes=m)).isoformat(timespec="seconds")
            row["tailscale_online"] = "False" if offline and offline[0] <= m < offline[1] else "True"
            row["gpu_temperature_gpu"] = str(temps(m)) if temps else "40"
            row["gpu_power_draw"] = "60.0"
            w.writerow(row)
    return path


START = dt.datetime(2026, 11, 19, 22, 0, tzinfo=dt.timezone(dt.timedelta(hours=-5)))


def test_a_gap_means_the_machine_stopped_and_shows_the_trend(tmp_path):
    fake_log(tmp_path, START, 300, gap=(87, 290), temps=lambda m: 40 + m // 2)   # GPU warming up before it stops
    r = postmortem.analyse(postmortem.load_health(str(tmp_path), 96))
    assert r["verdict"] == "stopped"
    assert r["last_alive"].startswith("2026-11-19T23:27")                         # 22:00 + 87 min
    lo, hi, last = r["last_30_min"]["gpu_temperature_gpu"]
    assert hi == last and hi > lo                                                  # rising into the stop
    assert postmortem.analyse(postmortem.load_health(str(tmp_path), 96), clean_shutdown=True)["verdict"] == "clean stop"


def test_logging_through_an_outage_means_network_only(tmp_path):
    fake_log(tmp_path, START, 300, offline=(60, 200))
    rows = postmortem.load_health(str(tmp_path), 96)
    r = postmortem.analyse(rows, now=rows[-1]["_t"] + dt.timedelta(minutes=1))
    assert r["verdict"] == "network only" and r["offline_from"].startswith("2026-11-19T23:00")


def test_quiet_log_and_no_log(tmp_path):
    fake_log(tmp_path, START, 120)
    rows = postmortem.load_health(str(tmp_path), 96)
    assert postmortem.analyse(rows, now=rows[-1]["_t"] + dt.timedelta(minutes=1))["verdict"] == "no outage in the log"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert postmortem.analyse(postmortem.load_health(str(empty), 96))["verdict"] == "no health log"


def test_postmortem_runs_where_linux_tools_are_missing(tmp_path):
    fake_log(tmp_path, START, 30)
    out = subprocess.run([sys.executable, str(HERE / "postmortem.py"), "--health", str(tmp_path)],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "=== 3. health log" in out.stdout and "verdict" in out.stdout


netwatch = load("netwatch")


def test_netwatch_escalates_then_keeps_retrying_and_never_reboots():
    actions = {n: netwatch.decide(n) for n in range(0, 26)}
    assert actions[0] is None and actions[1] is None and actions[2] is None
    assert actions[3] == ["nmcli", "connection", "up", "MWireless"]
    assert "radio wifi off" in " ".join(actions[10])
    assert [n for n, a in actions.items() if a] == [3, 10, 15, 20, 25]
    assert not any("reboot" in " ".join(a) or "shutdown" in " ".join(a) for a in actions.values() if a)


def test_netwatch_writes_one_line_per_check(tmp_path):
    out = subprocess.run([sys.executable, str(HERE / "netwatch.py"), "--once", "--out", str(tmp_path)],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    rows = list(csv.DictReader(open(next(tmp_path.glob("netwatch-*.csv")))))
    assert len(rows) == 1 and list(rows[0]) == netwatch.COLUMNS and rows[0]["down_for"] in ("0", "1")


def test_a_log_that_just_stops_is_a_stop(tmp_path):
    """30 Nov: the logger died with the machine at 23:09 and nothing followed until the next boot."""
    fake_log(tmp_path, START, 70, temps=lambda m: 60 + m % 5)
    rows = postmortem.load_health(str(tmp_path), 96)
    r = postmortem.analyse(rows, now=rows[-1]["_t"] + dt.timedelta(hours=13))
    assert r["verdict"] == "stopped" and r["last_alive"].startswith("2026-11-19T23:09") and r["silent_for"].startswith("13:")
