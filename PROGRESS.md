# multi_modal_wave_sim (usv-core) — progress

## Now
Corridor benchmark complete for lidar policies: five training seas, two seeds, tested from flat water to sea state 5.
The focus has moved to fidelity: honest water and light, then spray that blocks lidar and camera (docs/FIDELITY_PLAN.md).

## Next
1. Lidar returns off water that depend on angle and foam; re-test today's policies.
2. Ripples and whitecaps from wind; sun and sky by date and hour.
3. Interference engine: spray from bow slams, lens drops, fog, rain.
4. Safe-speed-map policy (VOP-Nav) at full budget, with a penalty that does not reward waiting.
5. Raised bow, then mesh hulls.

## Corridor results (1.4 m lidar, goal % at flat / SS2 / SS3 / SS4 / SS5, seed 1 and seed 2, 512 boats)
| Trained in | Seed 1 | Seed 2 |
|---|---|---|
| Calm | 64 / 55 / 38 / 11 / 1 | 60 / 46 / 29 / 12 / 4 |
| Fixed SS3 | 76 / 69 / 59 / 34 / 12 | 73 / 67 / 57 / 40 / 15 |
| Fixed SS4 | 61 / 57 / 54 / 39 / 25 | 66 / 62 / 51 / 42 / 29 |
| Wave curriculum | 58 / 58 / 50 / 38 / 28 | 71 / 65 / 54 / 40 / 21 |
| SafeSpeedPilot (perfect knowledge) | 91 / 72 / 52 / 41 / 38 | |

Known doubt: nearly every lidar beam that meets water counts as a hit, which is probably too harsh in rough seas.

## How to work here
docs/TEAM.md (sectors, orders, gate). Where things are: ARCHITECTURE.md.

## Earlier tasks (eval_task.py, 64 boats, seed 11)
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
- 2026-12-19: fidelity plan, sectors and gate, seed-2 results, water optics check.
- 2026-12-16: 3D lidar cost; viewer with boat camera and 6 km water; seed-2 trainings.
- 2026-12-11 to 12: lidar height study (0.6 and 1.4 m tie), trained x tested heatmap at 1.4 m.
- 2026-12-08 to 11: corridor task, wind seas, traffic that never collides, sea-state transfer, safe-speed maps.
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
