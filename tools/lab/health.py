"""Health logger for the lab machine: one line a minute, forced to disk, so the next outage leaves evidence.

    tmux new -d -s health "python3 ~/dev/mmws-usv-core/tools/lab/health.py"      # start by hand after each boot
    python3 tools/lab/health.py --once --out /tmp/h                               # one sample (testing)

Writes ~/health/health-YYYY-MM-DD.csv (a new file each day). Every line is flushed and fsync'ed, so it survives a
hard freeze or power loss up to the last minute. Reading it after an outage:
    lines continue through the outage  -> the machine was alive; only the network (Wi-Fi / Tailscale) dropped
    lines stop                         -> the machine froze or lost power; look at the last minutes (GPU temperature,
                                          power, throttle flags, memory) for a trend
Standard library only; every probe has a timeout and a missing tool just leaves its fields empty.
Needs no admin rights. See docs/LAB_RECOVERY.md and tools/lab/postmortem.py.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
import os
import shutil
import subprocess
import time

GPU_FIELDS = ["temperature.gpu", "power.draw", "utilization.gpu", "memory.used", "clocks.sm",
              "clocks_throttle_reasons.active", "pstate", "fan.speed"]
COLUMNS = (["time", "uptime_s", "load1", "mem_avail_mb", "swap_used_mb", "disk_free_gb", "cpu_temp_c"]
           + ["gpu_" + f.replace(".", "_") for f in GPU_FIELDS]
           + ["gpu_procs", "wifi_quality", "wifi_level_dbm", "ip", "tailscale_online", "errors"])


def run(cmd: list[str], timeout: float = 10.0) -> str | None:
    """Output of a command, or None if it is missing, fails or hangs past `timeout`."""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout.strip() if out.returncode == 0 else None
    except (subprocess.TimeoutExpired, OSError):
        return None


def read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def sample() -> dict[str, str]:
    row = {c: "" for c in COLUMNS}
    errors = []
    row["time"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")

    up = read("/proc/uptime")
    if up:
        row["uptime_s"] = up.split()[0]
    try:
        row["load1"] = f"{os.getloadavg()[0]:.2f}"
    except OSError:
        pass
    mem = read("/proc/meminfo")
    if mem:
        info = {line.split(":")[0]: int(line.split()[1]) for line in mem.splitlines() if line.split()[1:2]}
        row["mem_avail_mb"] = str(info.get("MemAvailable", 0) // 1024)
        row["swap_used_mb"] = str((info.get("SwapTotal", 0) - info.get("SwapFree", 0)) // 1024)
    try:
        row["disk_free_gb"] = f"{shutil.disk_usage(os.path.expanduser('~')).free / 2**30:.1f}"
    except OSError:
        pass
    temps = []
    for zone in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        t = read(zone)
        if t and t.strip().lstrip("-").isdigit():
            temps.append(int(t) / 1000.0)
    if temps:
        row["cpu_temp_c"] = f"{max(temps):.1f}"

    gpu = run(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"])
    if gpu:
        for f, v in zip(GPU_FIELDS, [x.strip() for x in gpu.splitlines()[0].split(",")]):
            row["gpu_" + f.replace(".", "_")] = v
    elif shutil.which("nvidia-smi"):
        errors.append("nvidia-smi failed or hung")
    procs = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"])
    if procs:
        row["gpu_procs"] = ";".join(
            f"{p.split(',')[0].strip()}:{os.path.basename(p.split(',')[1].strip())}:{p.split(',')[2].strip()}MB"
            for p in procs.splitlines() if p.count(",") >= 2)

    wireless = read("/proc/net/wireless")
    if wireless:
        lines = wireless.splitlines()[2:]
        if lines:
            parts = lines[0].split()
            row["wifi_quality"], row["wifi_level_dbm"] = parts[2].rstrip("."), parts[3].rstrip(".")
    ip = run(["hostname", "-I"])
    if ip:
        row["ip"] = ip.split()[0] if ip.split() else ""
    ts = run(["tailscale", "status", "--json"])
    if ts:
        try:
            row["tailscale_online"] = str(json.loads(ts).get("Self", {}).get("Online", ""))
        except ValueError:
            errors.append("tailscale status unreadable")
    row["errors"] = "; ".join(errors)
    return row


def append(path: str, row: dict[str, str]) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())                          # on disk now, not in a cache a freeze would lose


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="~/health", help="folder for the daily CSV files")
    p.add_argument("--every", type=float, default=60.0, help="seconds between samples")
    p.add_argument("--once", action="store_true", help="take one sample and exit")
    args = p.parse_args()
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    print(f"health: logging every {args.every:.0f} s to {out}/health-YYYY-MM-DD.csv", flush=True)
    while True:
        started = time.monotonic()
        append(os.path.join(out, f"health-{dt.date.today().isoformat()}.csv"), sample())
        if args.once:
            return
        time.sleep(max(1.0, args.every - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
