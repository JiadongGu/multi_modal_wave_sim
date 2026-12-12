#!/bin/bash
# Lidar height study (11 Dec; tools/runs/lidar_study.py), on the lab in tmux, after any queue already running:
#   smoke (two new tasks load with the right lidar height) -> round 1: fixed SS3 at 0.6 / 1.0 / 1.4 m x seeds 1, 2
#   -> tests -> pick the best height -> round 2: calm / fixed SS4 / wave curriculum at that height -> tests.
# Progress: ~/runs/lidar_study.log. Stop after the current stage: touch ~/runs/STOP_CHAIN (runq's ~/runs/STOP stops
# the current queue after its running jobs).
set -u
cd ~/dev/mmws-usv-core || exit 1
export USV_AVOID_CPUS=10,11
LOG=~/runs/lidar_study.log
Q=~/runs/lidar_study_queues
mkdir -p "$Q"
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
halt() { if [ -e ~/runs/STOP_CHAIN ]; then say "STOP_CHAIN: stopping before $1"; exit 0; fi; }
LS="python3 tools/runs/lidar_study.py"
runq() { python3 tools/runs/runq.py run "$Q/$1.json" --slots "$2" --wait > ~/runs/lidar_study_"$1".runner.log 2>&1; }

T0=$(date +%Y-%m-%d_%H-%M-%S)
say "start; runs from $T0 count"
halt smoke
$LS smoke --out "$Q/smoke.json" >> "$LOG" && runq smoke 1
$LS check --since "$T0" >> "$LOG" 2>&1 || { say "smoke failed: stopping"; exit 1; }
halt round1
$LS train1 --out "$Q/train1.json" >> "$LOG" && runq train1 2
say "round 1 training finished"
halt eval1
$LS evalq --round 1 --since "$T0" --out "$Q/eval1.json" >> "$LOG" 2>&1 && runq eval1 4
say "round 1 tests finished"
$LS pick >> "$LOG" 2>&1 || { say "no height picked: stopping"; exit 1; }
halt round2
T2=$(date +%Y-%m-%d_%H-%M-%S)
$LS train2 --out "$Q/train2.json" >> "$LOG" && runq train2 2
say "round 2 training finished"
halt eval2
$LS evalq --round 2 --since "$T2" --out "$Q/eval2.json" >> "$LOG" 2>&1 && runq eval2 4
say "lidar study done"
