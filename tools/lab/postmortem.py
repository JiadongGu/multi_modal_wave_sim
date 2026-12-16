"""After the lab machine comes back from an outage: what happened? Run once, read the report.

    python3 ~/dev/mmws-usv-core/tools/lab/postmortem.py              # previous boot + health logs in ~/health
    python3 tools/lab/postmortem.py --health ~/health --hours 96

Reports, from records a normal user can read:
  1. boots, and whether the last one ended cleanly or not ("crash" in `last -x` = no clean shutdown recorded)
  2. the previous boot's last log lines, and any GPU-driver / overheating / out-of-memory / kernel errors in it
  3. the health log (tools/lab/health.py) around the outage, and a verdict:
       network only   lines kept coming but Tailscale was offline: the machine was alive
       stopped        lines stop: froze or lost power. The last readings show any temperature/power trend
       clean stop     the previous boot shut down normally: someone or something turned it off
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import os
import re
import shutil
import subprocess

FLAGS = re.compile(r"Xid|NVRM|thermal|throttl|oom|out of memory|watchdog|BUG|panic|hung_task|soft lockup|Oops|"
                   r"NX-protected|invalid opcode|general protection|segfault|"
                   r"machine check|MCE|EDAC|I/O error|Power key|power button", re.IGNORECASE)
NOISE = re.compile(r"CrowdStrike|falcon-sensor|gnome-session-binary|blkmapd|bluetoothd|gdm-x-session", re.IGNORECASE)


def run(cmd: list[str], timeout: float = 30.0) -> str:
    if shutil.which(cmd[0]) is None:
        return f"({cmd[0]} not available here)"
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (out.stdout or out.stderr).strip()
    except (subprocess.TimeoutExpired, OSError) as err:
        return f"({' '.join(cmd)} failed: {err})"


def load_health(folder: str, hours: float) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(os.path.expanduser(folder), "health-*.csv"))):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    r["_t"] = dt.datetime.fromisoformat(r["time"])
                except (KeyError, ValueError):
                    continue
                rows.append(r)
    if not rows:
        return []
    cutoff = rows[-1]["_t"] - dt.timedelta(hours=hours)
    return sorted((r for r in rows if r["_t"] >= cutoff), key=lambda r: r["_t"])


def _num(r: dict, key: str) -> float | None:
    try:
        return float(r.get(key, ""))
    except ValueError:
        return None


def analyse(rows: list[dict], every_s: float = 60.0, clean_shutdown: bool = False, offline_min: float = 10.0,
            now: dt.datetime | None = None) -> dict:
    """Verdict on the health log. A gap is a stretch longer than 3 sampling intervals with no lines."""
    if not rows:
        return {"verdict": "no health log", "detail": "the logger was not running; start it (docs/LAB_RECOVERY.md)"}
    gaps = [(a, b) for a, b in zip(rows, rows[1:]) if (b["_t"] - a["_t"]).total_seconds() > 3 * every_s]
    if gaps:
        a, b = max(gaps, key=lambda g: g[1]["_t"] - g[0]["_t"])
        before = [r for r in rows if a["_t"] - dt.timedelta(minutes=30) <= r["_t"] <= a["_t"]]
        trend = {}
        for key in ("gpu_temperature_gpu", "gpu_power_draw", "cpu_temp_c", "mem_avail_mb"):
            vals = [v for v in (_num(r, key) for r in before) if v is not None]
            if vals:
                trend[key] = (min(vals), max(vals), vals[-1])
        throttles = sorted({r.get("gpu_clocks_throttle_reasons_active", "") for r in before} - {"", "0x0000000000000000"})
        verdict = "clean stop" if clean_shutdown else "stopped"
        return {"verdict": verdict, "last_alive": a["time"], "back": b["time"],
                "down_for": str(b["_t"] - a["_t"]), "last_30_min": trend, "throttle_flags": throttles,
                "last_gpu_procs": a.get("gpu_procs", "")}
    now = now or dt.datetime.now(rows[-1]["_t"].tzinfo)
    silent = (now - rows[-1]["_t"]).total_seconds()
    if silent > 3 * every_s:                     # the log just stops: the machine (or the logger) died and stayed down
        last = rows[-1]
        before = [r for r in rows if last["_t"] - dt.timedelta(minutes=30) <= r["_t"]]
        trend = {}
        for key in ("gpu_temperature_gpu", "gpu_power_draw", "cpu_temp_c", "mem_avail_mb"):
            vals = [v for v in (_num(r, key) for r in before) if v is not None]
            if vals:
                trend[key] = (min(vals), max(vals), vals[-1])
        return {"verdict": "clean stop" if clean_shutdown else "stopped", "last_alive": last["time"],
                "back": "not in the log (the logger was not running after it)", "silent_for": str(now - last["_t"]),
                "last_30_min": trend, "last_gpu_procs": last.get("gpu_procs", "")}
    offline = [r for r in rows if r.get("tailscale_online") == "False"]
    if offline and (offline[-1]["_t"] - offline[0]["_t"]).total_seconds() >= offline_min * 60:
        return {"verdict": "network only", "offline_from": offline[0]["time"], "offline_to": offline[-1]["time"],
                "detail": "the machine kept logging while Tailscale was offline"}
    return {"verdict": "no outage in the log", "first": rows[0]["time"], "last": rows[-1]["time"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--health", default="~/health")
    p.add_argument("--hours", type=float, default=96.0, help="how far back to read the health log")
    p.add_argument("--boot", default="-1", help="journal boot to inspect (-1 = the one before this)")
    args = p.parse_args()

    print("=== 1. boots")
    print("\n".join(run(["journalctl", "--list-boots", "--no-pager"]).splitlines()[-6:]))
    last = run(["last", "-x", "-n", "12", "shutdown", "reboot"])
    print(last)
    # `last -x` lists newest first: the current boot's reboot line, then how the previous one ended
    lines = [l for l in last.splitlines() if l.startswith(("reboot", "shutdown"))]
    clean = len(lines) >= 2 and lines[1].startswith("shutdown")
    print(f"previous boot ended {'with a clean shutdown' if clean else 'WITHOUT a clean shutdown (crash, hang or power loss)'}")

    print(f"\n=== 2. boot {args.boot}: last log lines")
    print(run(["journalctl", "-b", args.boot, "--no-pager", "-n", "25"]))
    print(f"\n=== 2b. boot {args.boot}: warnings worth a look")
    flagged = [l for l in run(["journalctl", "-b", args.boot, "--no-pager", "-p", "warning"]).splitlines()
               if FLAGS.search(l) and not NOISE.search(l)]
    print("\n".join(flagged[-30:]) if flagged else "(none matched: no GPU-driver, thermal, OOM or kernel errors logged)")

    print("\n=== 3. health log")
    result = analyse(load_health(args.health, args.hours), clean_shutdown=clean)
    for k, v in result.items():
        print(f"{k:16s} {v}")


if __name__ == "__main__":
    main()
