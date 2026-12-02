#!/usr/bin/env bash
# Show a policy learning on the lab machine's own screen: one Isaac window (tmux session 'watch') playing the newest
# checkpoint of a task, reloading every minute. Runs beside training; training stays headless and full speed.
#
#   bash tools/lab/watch.sh [task] [extra args for watch_policy.py]     e.g.  bash tools/lab/watch.sh Usv-StationKeep-v0
#   bash tools/lab/watch.sh --stop
#
# Starting another task replaces the window (one viewer at a time, ~5 GB of GPU memory).
# Tasks: Usv-Transit-v0 Usv-Refuel-v0 Usv-StationKeep-v0 Usv-PathFollow-v0 Usv-Waypoints-v0 Usv-HoldCourse-v0
# Needs the desktop session on the monitor (display :0). Keeps off the failing CPUs 10/11 (LAB_PROTOCOL F).
set -euo pipefail
stop_all() { for s in $(tmux ls -F '#S' 2>/dev/null | grep '^watch'); do tmux kill-session -t "=$s"; done; }
if [[ "${1:-}" == "--stop" ]]; then stop_all; echo "watcher stopped"; exit 0; fi
TASK="${1:-Usv-Refuel-v0}"; shift || true
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
XAUTH="/run/user/$(id -u)/gdm/Xauthority"; [[ -f "$XAUTH" ]] || XAUTH="$HOME/.Xauthority"
stop_all
tmux new-session -d -s watch "bash -ic 'conda deactivate 2>/dev/null; cd ~/IsaacLab && DISPLAY=:0 XAUTHORITY=$XAUTH \
  taskset -c 0-9,12-31 ./isaaclab.sh -p $REPO/usv_lab/scripts/watch_policy.py --task $TASK --visualizer kit $* 2>&1 \
  | tee ~/runs/watch.log'"
echo "watcher started for $TASK on the lab screen (tmux 'watch', log ~/runs/watch.log); stop: bash tools/lab/watch.sh --stop"
