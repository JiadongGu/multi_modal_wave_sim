#!/bin/bash
# Lidar height study (11 Dec; tools/runs/lidar_study.py), on the lab in tmux, after any queue already running:
#   smoke (two new tasks load with the right lidar height) -> round 1: fixed SS3 at 0.6 / 1.0 / 1.4 m x seeds 1, 2
#   -> tests -> pick the best height (only when every height has all its tests) -> round 2: calm / fixed SS4 / wave
#   curriculum at that height -> tests.
#   bash lidar_study.sh                         # from the start
#   bash lidar_study.sh eval1 <T0>              # resume at a stage (smoke train1 eval1 pick train2 eval2); T0 = the
#                                               # first run's start stamp (YYYY-mm-dd_HH-MM-SS); tests already done are kept
# Progress: ~/runs/lidar_study.log. Stop after the current stage: touch ~/runs/STOP_CHAIN (runq's ~/runs/STOP stops
# the current queue after its running jobs).
set -u
cd ~/dev/mmws-usv-core || exit 1
export USV_AVOID_CPUS=10,11
LOG=~/runs/lidar_study.log
Q=~/runs/lidar_study_queues
mkdir -p "$Q"
STAGES=(smoke train1 eval1 pick train2 eval2)
FROM=${1:-smoke}
T0=${2:-$(date +%Y-%m-%d_%H-%M-%S)}
idx() { local i; for i in "${!STAGES[@]}"; do [ "${STAGES[$i]}" = "$1" ] && echo "$i" && return; done; echo 99; }
[ "$(idx "$FROM")" = 99 ] && { echo "unknown stage $FROM (${STAGES[*]})"; exit 2; }
at() { [ "$(idx "$1")" -ge "$(idx "$FROM")" ]; }
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
halt() { if [ -e ~/runs/STOP_CHAIN ]; then say "STOP_CHAIN: stopping before $1"; exit 0; fi; }
LS="python3 tools/runs/lidar_study.py"
runq() { python3 tools/runs/runq.py run "$Q/$1.json" --slots "$2" --wait > ~/runs/lidar_study_"$1".runner.log 2>&1; }

say "start at $FROM; runs from $T0 count"
if at smoke; then
  halt smoke
  $LS smoke --out "$Q/smoke.json" >> "$LOG" && runq smoke 1
  $LS check --since "$T0" >> "$LOG" 2>&1 || { say "smoke failed: stopping"; exit 1; }
fi
if at train1; then
  halt train1
  $LS train1 --out "$Q/train1.json" >> "$LOG" && runq train1 2
  say "round 1 training finished"
fi
if at eval1; then
  halt eval1
  $LS evalq --round 1 --since "$T0" --skip_done --out "$Q/eval1.json" >> "$LOG" 2>&1 && runq eval1 4
  say "round 1 tests finished"
fi
if at pick; then
  $LS pick >> "$LOG" 2>&1 || { say "no height picked (see above): stopping"; exit 1; }
fi
T2=$(date +%Y-%m-%d_%H-%M-%S)
if at train2; then
  halt train2
  $LS train2 --out "$Q/train2.json" >> "$LOG" && runq train2 2
  say "round 2 training finished"
fi
if at eval2; then
  halt eval2
  [ -n "${3:-}" ] && T2=$3
  $LS evalq --round 2 --since "$T2" --skip_done --out "$Q/eval2.json" >> "$LOG" 2>&1 && runq eval2 4
  say "lidar study done"
fi
