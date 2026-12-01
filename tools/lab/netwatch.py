"""Network self-heal for the lab machine, run as the normal user (no admin rights). See docs/LAB_PROTOCOL.md.

    tmux new -d -s netwatch "python3 ~/dev/mmws-usv-core/tools/lab/netwatch.py"
    python3 tools/lab/netwatch.py --once                     # one check, print it

Every minute: can we reach the default gateway, the internet (1.1.1.1), and is Tailscale online? One line goes to
~/health/netwatch-YYYY-MM-DD.csv either way. When the network has been down for 3 checks in a row it reconnects
the saved Wi-Fi (`nmcli connection up MWireless`); after 10 it switches the Wi-Fi radio off and on; then it keeps
retrying the reconnect every 5 checks. It never reboots anything. Reconnecting needs NetworkManager to allow this
user (the admin script's polkit rule); without it the attempt is logged as refused, which is still evidence.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import time

COLUMNS = ["time", "gateway", "gateway_ok", "internet_ok", "tailscale_online", "down_for", "action", "action_result"]


def sh(cmd: list[str], timeout: float = 15.0) -> tuple[int, str]:
    if shutil.which(cmd[0]) is None:
        return 127, f"{cmd[0]} not found"
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.returncode, (out.stdout + out.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def gateway() -> str:
    rc, out = sh(["ip", "route", "show", "default"])
    parts = out.split()
    return parts[parts.index("via") + 1] if rc == 0 and "via" in parts else ""


def ping(host: str) -> bool:
    return bool(host) and sh(["ping", "-c", "1", "-W", "2", host], timeout=5)[0] == 0


def tailscale_online() -> bool | None:
    rc, out = sh(["tailscale", "status", "--json"])
    if rc != 0:
        return None
    try:
        return bool(json.loads(out).get("Self", {}).get("Online"))
    except ValueError:
        return None


def decide(down_for: int, connection: str = "MWireless") -> list[str] | None:
    """What to do after `down_for` consecutive bad checks (pure, tested): reconnect at 3, radio cycle at 10, then a
    reconnect every 5 checks. None: do nothing."""
    if down_for == 3:
        return ["nmcli", "connection", "up", connection]
    if down_for == 10:
        return ["sh", "-c", "nmcli radio wifi off; sleep 5; nmcli radio wifi on"]
    if down_for > 10 and down_for % 5 == 0:
        return ["nmcli", "connection", "up", connection]
    return None


def append(folder: str, row: dict) -> None:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"netwatch-{dt.date.today().isoformat()}.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="~/health")
    p.add_argument("--every", type=float, default=60.0)
    p.add_argument("--connection", default="MWireless")
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    out = os.path.expanduser(args.out)
    down_for = 0
    while True:
        started = time.monotonic()
        gw = gateway()
        gw_ok, net_ok, ts = ping(gw), ping("1.1.1.1"), tailscale_online()
        down_for = 0 if (net_ok or gw_ok) else down_for + 1
        action = decide(down_for, args.connection)
        result = ""
        if action:
            rc, text = sh(action, timeout=60)
            result = f"rc={rc} {text[:120]}".replace("\n", " ")
        row = {"time": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "gateway": gw, "gateway_ok": gw_ok,
               "internet_ok": net_ok, "tailscale_online": ts, "down_for": down_for,
               "action": " ".join(action) if action else "", "action_result": result}
        append(out, row)
        if args.once:
            print(row)
            return
        time.sleep(max(1.0, args.every - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
