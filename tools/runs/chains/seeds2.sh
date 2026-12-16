#!/bin/bash
# 16 Dec, on the lab in tmux: (1) 3D lidar cost: bench.py on the corridor at 2,048 boats with 1-32 lidar rings, alone
# on the GPU (the viewer is paused: it would skew the timings); (2) second seeds (seed 2) of the 1.4 m trained-x-tested
# heatmap rows (wave curriculum + calm, then fixed SS4) with the lab-screen viewer following the live training;
# (3) their tests. Progress: ~/runs/seeds2.log. Stop after the current stage: touch ~/runs/STOP_CHAIN.
set -u
cd ~/dev/mmws-usv-core || exit 1
export USV_AVOID_CPUS=10,11
LOG=~/runs/seeds2.log
Q=~/runs/seeds2_queues
mkdir -p "$Q" ~/bench/lidar3d
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
halt() { if [ -e ~/runs/STOP_CHAIN ]; then say "STOP_CHAIN: stopping before $1"; exit 0; fi; }
LS="python3 tools/runs/lidar_study.py"
VIEW=~/dev/mmws-next/tools/lab/watch.sh
runq() { python3 tools/runs/runq.py run "$1" --slots "$2" --wait > ~/runs/seeds2_"$3".runner.log 2>&1; }
T0=$(date +%Y-%m-%d_%H-%M-%S)
say "start; runs from $T0 count"

halt lidar3d
bash "$VIEW" --stop >> "$LOG" 2>&1
runq tools/runs/queues/lidar3d_cost.json 1 lidar3d
grep -q "passed .*smoke" ~/runs/seeds2_lidar3d.runner.log || say "WARNING: 3D lidar smoke did not pass (see the runner log)"
say "3D lidar cost done: ~/bench/lidar3d/results.csv"

halt seeds_a
$LS train2 --height 1.4 --seed 2 --seas waves,calm --out "$Q/train_a.json" >> "$LOG"
bash "$VIEW" Usv-Corridor-Waves-L14-v0 --num_envs 4 >> "$LOG" 2>&1     # newest checkpoint, reloaded every minute
runq "$Q/train_a.json" 2 train_a
say "seed 2: wave curriculum + calm trained"

halt seeds_b
$LS train2 --height 1.4 --seed 2 --seas ss4 --out "$Q/train_b.json" >> "$LOG"
bash "$VIEW" Usv-Corridor-SS4-L14-v0 --num_envs 4 >> "$LOG" 2>&1
runq "$Q/train_b.json" 2 train_b
say "seed 2: fixed SS4 trained"

halt eval
$LS evalq --round 2 --height 1.4 --seed 2 --seas waves,calm,ss4 --since "$T0" --skip_done --out "$Q/eval.json" >> "$LOG" 2>&1 \
  && runq "$Q/eval.json" 4 eval
say "seeds2 done"
