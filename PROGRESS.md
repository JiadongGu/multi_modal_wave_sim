# multi_modal_wave_sim (usv-core) — progress

## Now
USV benchmark harness on Isaac Lab 3.0 has 7 trained tasks with baselines and fixed-seed evaluation; T2 transit PPO
(v4-resume) is at 52 / 47 % (SS3 / SS5) vs the controller's 77 / 75 %; lab idle, up since the 2 Dec 12:02 reboot.

## Next
1. T2: decide between resuming again from v4-resume (`~/IsaacLab/logs/skrl/usv_transit/2026-12-03_15-49-37_ppo_torch`,
   agent_115200.pt; it ended at traffic level 3.1 of 4, still improving) and going to v5 first.
2. T2 v5: asymmetric critic (`critic` obs group with time left, full traffic/obstacle lists, curriculum level, sea
   state; `separate: True`). Explainer: `asymmetric_ppo.html` in the session folder.
3. Ask Jiadong: add the dashboard to the lab's @reboot crontab (it did not come back after the 12:02 reboot).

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

## Log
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
