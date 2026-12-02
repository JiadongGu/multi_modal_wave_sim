#!/usr/bin/env bash
# Show policies learning on the lab machine's own screen: one Isaac window per task, each playing the newest
# checkpoint of its task and reloading every minute. Runs beside training; training stays headless and full speed.
#
#   bash tools/lab/watch.sh [task] [extra args for watch_policy.py]     e.g.  bash tools/lab/watch.sh Usv-Transit-v0
#   bash tools/lab/watch.sh --stop [task]                                one task's window, or all of them
#   bash tools/lab/watch.sh --list
#
# Each task has its own quarter of the screen (1920x1080) and tmux session watch-<task>, log ~/runs/watch-<task>.log:
#   top left Usv-Transit-v0 | top right Usv-StationKeep-v0 | bottom left Usv-PathFollow-v0 | bottom right the rest.
# Each window needs ~5 GB of GPU memory. Needs the desktop session on the monitor (display :0).
# Keeps off the failing CPUs 10/11 (LAB_PROTOCOL F).
set -euo pipefail
session() { echo "watch-${1#Usv-}" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9\n-' '-'; }
if [[ "${1:-}" == "--list" ]]; then tmux ls 2>/dev/null | grep '^watch' || echo "no watchers"; exit 0; fi
if [[ "${1:-}" == "--stop" ]]; then
  if [[ -n "${2:-}" ]]; then tmux kill-session -t "=$(session "$2")" 2>/dev/null && echo "stopped $2"; exit 0; fi
  for s in $(tmux ls -F '#S' 2>/dev/null | grep '^watch'); do tmux kill-session -t "=$s"; echo "stopped $s"; done; exit 0
fi
TASK="${1:-Usv-Refuel-v0}"; shift || true
case "$TASK" in
  Usv-Transit-v0) X=0; Y=0 ;;  Usv-StationKeep-v0) X=960; Y=0 ;;  Usv-PathFollow-v0) X=0; Y=540 ;;  *) X=960; Y=540 ;;
esac
S="$(session "$TASK")"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
XAUTH="/run/user/$(id -u)/gdm/Xauthority"; [[ -f "$XAUTH" ]] || XAUTH="$HOME/.Xauthority"
KIT="--/app/window/title=watch_${TASK} --/app/window/width=960 --/app/window/height=540 --/app/window/x=$X --/app/window/y=$Y"
tmux kill-session -t "=$S" 2>/dev/null || true
tmux kill-session -t =watch 2>/dev/null || true                     # the old single-window session
tmux new-session -d -s "$S" "bash -ic 'conda deactivate 2>/dev/null; cd ~/IsaacLab && DISPLAY=:0 XAUTHORITY=$XAUTH \
  taskset -c 0-9,12-31 ./isaaclab.sh -p $REPO/usv_lab/scripts/watch_policy.py --task $TASK --visualizer kit \
  --kit_args \"$KIT\" $* 2>&1 | tee ~/runs/$S.log'"
echo "watcher for $TASK started on the lab screen at ($X, $Y) (tmux '$S', log ~/runs/$S.log); stop: bash tools/lab/watch.sh --stop $TASK"
