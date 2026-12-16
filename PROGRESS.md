# multi_modal_wave_sim (usv-core) — progress

## Now
T2 best is PPO v4-resume (52 / 47 % at SS3 / SS5 vs TransitPilot 77 / 75 %); 5.3 % of full-task T2 scenes are
unwinnable (overtaking boats placed too close; fix proposed, not applied). Safe-speed labels and a 15x faster full
lidar (Warp) are in. T2 v5 (privileged critic) was lost at 58 % when the lab reset itself on 5 Dec 21:26, the third
silent reset and the first under the 2,048-world cap. Corridor task specified (docs/CORRIDOR_SPEC.md), not built.

## Next
1. Jiadong: the lab reset. `sudo ls /sys/fs/pstore` for a saved panic; decide whether to keep running long jobs.
   Then restart T2 v5 (queue transit_critic1 minus the smoke job) and compare with v4 (30 / 20 %).
2. Apply the T2 overtaking fix (t_meet floor for >= 50 m closing distance) after v5, then re-measure baselines.
3. Full lidar as a policy input (sector x row reduction, stacking, noise, water / object tags), detection rate.
4. T2 safe-speed shortcut (72 x 16 labels every 0.5 s as input + reward; Mac reward check first).
5. Send Tim the reply and the corridor spec; decide on the dashboard @reboot crontab line.

## Where things are
- Code: `~/gz_ws/multi_modal_wave_sim`, branch `usv-core` (pushed). Lab clone `~/dev/mmws-usv-core` (pull-only,
  runs training); `~/dev/mmws-next` (pull-only worktree, runs the viewer). Never push from the lab.
- Results: `docs/HARNESS_PLAN.md` (T1/T2 tables), `~/gz_ws/bug_log.md` (every bug and result, dated),
  W&B https://forge.coreweave.com/wandb/astra-rl/usv-benchmark (sync: `~/.venvs/wandb/bin/python tools/wandb_sync.py
  --recent 12`; key in macOS Keychain service `wandb`).
- Lab: `ssh multy-surya@100.77.125.24`; dashboard `http://localhost:8770` (tunnel from the Mac:
  `ssh -N -L 8770:127.0.0.1:8770 multy-surya@100.77.125.24`); viewer `bash tools/lab/watch.sh <task>` from
  `~/dev/mmws-next` (keys C free camera, N next world; `--traffic_level N`); queues `tools/runs/queues/*.json` run with
  `USV_AVOID_CPUS=10,11 python3 tools/runs/runq.py run <queue>` in tmux; protocol `docs/LAB_PROTOCOL.md`.
- Videos: `~/gz_ws/videos/refuel_long_ss5.mp4` (best: 32 m approach, SS5, 2x).

## Results (eval_task.py, 64 boats, seed 11)
| Task | Result | Reference |
|---|---|---|
| HoldCourse | 89 % | — |
| StationKeep | 87.5 % (was 28 %) | — |
| Waypoints | 73.4 % (3.61 of 4) | — |
| PathFollow | 95.3 % (was 0 %) | — |
| T1 Refuel, PPO direct v2 | SS3 94 / SS4 81 / SS5 45 / SS6 22 % | SlotKeeper 89 / 80 / 67 / 25 % |
| T1 Refuel, residual v4/v5 | 66-69 % at SS3 (parked) | |
| T2 Transit, PPO v4-resume | SS3 52 / SS5 47 % (38-39 % collisions) | TransitPilot 77 / 75 % |
| T2 Transit, PPO v4-resume2 (+3,600 it more) | SS3 41 / SS5 31 % (plateau at traffic level ~3, late dip) | |

## Log
- 2026-12-05: v4-resume2 worse (41 / 31 %); T2 videos; corridor spec, ARCHITECTURE.md, CLAUDE.md; drift and encounter
  analyses; safe-speed labels; T2 v5 built (lost in the 21:26 lab reset); lidar 15x faster with Warp.
- 2026-12-03: T2 v4 resumed for 3,600 it (queue transit5): 30 / 20 % -> 52 / 47 %; curriculum reached 3.1 of 4.
- 2026-12-03: handoff. Lab up 24 h since the 2 Dec 12:02 self-reboot; nothing training; W&B sync stopped (idle).
- 2026-12-02: spawn kick fixed (hull inertia authored in USD before sim start; verified, autopilot heading 31 -> 1 deg).
  Traffic in the scene (kinematic Wigley workboats, checks K1-K8 pass). T1 refuel: SlotKeeper baseline tuned on a Mac
  6-DOF sim; PPO fixed with discount 0.998 (0.99 = 3 s horizon was the root cause), progress x10, touch > lose penalty;
  residual RL tried (v1-v5), parked. T2 transit: TransitPilot (candidate-scoring MPC-like) baseline; traffic
  curriculum; timidity fixed with a time cost; layout fixed so obstacles avoid traffic courses (re-drawing traffic
  had removed most encounters). Older tasks retrained with discount 0.998 and rewards x10 (see Results).
  Lab: admin hardening applied (CPUs 10/11 offline, panic -> reboot, softdog, 350 W GPU cap); machine reset itself
  12:01 during a 4,096-world run (second crash at 4,096; cap back to 2,048; no panic text saved). Viewer
  (watch_policy.py: per-task window, follow/free camera, goal ring marker, no treadmill). W&B mirror from the Mac.
  Videos of T1. Verified: Mac tests (usv_core + usv_lab) pass; every result above from Isaac runs on the lab.
  Not verified: Isaac vs Mac TransitPilot gap (77 vs 81 %); the 12:01 crash cause; drift realism (ask Eric).
- 2026-11-30 to 12-01: manager-based env, 7 tasks, skrl PPO, run tools, dashboard, lab protocol (see bug_log).
