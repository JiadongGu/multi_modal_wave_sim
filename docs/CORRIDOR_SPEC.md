# Corridor task (`Usv-Corridor-v0`): spec draft

Status: draft for Jiadong and Tim, 4 Dec 2026; direction updated 8 Dec (environment first, Wigley, 2D lidar). Build
started 8 Dec.

## Goal

A congested harbour waterway: the boat runs a channel past moored boats, piles and traffic to a goal at the far
end. The environment and sensor model are kept deliberately simple, following VOP-Nav (below), so a policy trained
here has a chance of transferring to a real vessel.

**Acceptance test (Tim):** the environment is built right if VOP-Nav's approach can be replicated in it. Concretely:
in the corridor, the VOP-Nav-style policy (safe speeds as input and reward) beats its own stage-1 policy and a
velocity-obstacle controller, with clearly fewer collisions, as it does in the paper.

**Out of scope for now:** COLREG compliance, reactive traffic, photorealistic sensors, a full 3D lidar in the policy
input, real-boat deployment.

## Reference: VOP-Nav

arXiv 2607.15036, "Learning Agile Navigation in Crowded Environments for Quadruped Robots" (Shanghai Jiao Tong
University, Midea; Isaac Gym, PPO, Unitree Go2). A legged robot, not a boat; taken for its simplified environment
and sensors, which transferred to the real robot (indoors 15/15, outdoors 12/15). No code is linked.

- **World:** a 10 x 5 m walled arena; up to 8 cylinders moving in straight lines that bounce off the walls; up to
  2 static cylinders and 4 boxes. 10 s training episodes.
- **Inputs:** robot state (50), a 22 x 40 depth image (880), a 40-sector 360 deg lidar (40); the final policy adds
  its velocity (3) and VOP-Net's safe-speed map (720 = 360 directions x min/max).
- **VOP-Net:** from the last 5 lidar scans, predicts the safe speed range in each of 360 directions. Trained on
  exact labels computed from the simulator (their Algorithm 1). Loss 0.2 x IoU + 0.8 x MSE.
- **Reward term (Eq. 12):** zero while the robot's speed is inside the safe range for its direction of travel,
  otherwise the distance outside it. In the final stage it uses VOP-Net's *predicted* ranges. Weight and the
  velocity-obstacle time horizon are not stated.
- **Training:** 3 stages (plain policy; VOP-Net; final policy from scratch). 1,024 worlds, 10-level curriculum.

What their ablations say (training scene, success / collision %):

| Variant | Success | Collision |
|---|---|---|
| Basic (no safe speeds) | 63.8 | 35.3 |
| Safe speeds as reward only | 61.1 | 27.2 |
| Safe speeds as input only | 68.8 | 30.6 |
| Both (VOP-Nav) | 78.4 | 18.9 |
| Both, exact labels instead of VOP-Net (8 seeds) | 79.6 | 14.2 |

Reward alone made the policy timid in one scene (Office: 46.7 % time-outs). Exact labels do as well as or better
than VOP-Net; VOP-Net exists because a real robot cannot compute them. Lessons: give safe speeds as input *and*
reward; exact labels are a fair first step.

## What changes from T2 (`Usv-Transit-v0`)

| | T2 now | Corridor |
|---|---|---|
| World | open water, goal 60-100 m ahead, obstacles along the route | channel with quay walls, goal at the far end, moored boats / piles / buoys along the sides |
| Traffic | aimed at the boat (head-on, crossing, overtaking), never gives way | runs up and down the channel, turns back at the ends, a few crossing; never gives way |
| Sea | sea states 3-5 | calm to light (sheltered harbour), waves as a difficulty knob |
| Policy input | exact lists: 3 nearest obstacles, 2 nearest boats (T2 has up to 6 and 4) | lidar scan (+ optional depth), own state, goal, time left, previous action |
| Crash warning | near-miss cost inside 3 m, -40 on impact | safe-speed set as input and reward, from metres away |
| Critic | same inputs as the policy | privileged: exact lists, safe sets, curriculum level, sea state (v5 idea) |

## World

- Straight channel with quay walls on both sides (capsules). Defaults (8 Dec, until Tim gives sizes): 200 m long,
  60 m between the walls; goal at the far end; a clear fairway kept open through the clutter.
- Static clutter along the quays: 4-10 items (moored boats as boxes, piles and buoys as circles).
- Traffic: 2-6 workboats (20 x 5 m), 2-4 m/s, on lanes both ways with turn-backs at the ends, plus a few crossing.
- Traffic is kinematic, never gives way (as in T2); count and speed set by the curriculum level.
- Ego: the 6 m Wigley (decided 8 Dec) through the force-model socket, so the GPPH or a ROM replaces it later;
  thrusters, 6-DOF in waves, 30 control steps/s. Start at one end, goal at the other.
- Fair placement (from the T2 encounter check, 5 Dec): never place a boat that no escape can avoid. Check each
  placed boat against the ego (start gap, closing distance; T2 needed >= ~50 m for overtakers), not only against
  other traffic and obstacles. Note the thruster model gives full astern the same 5.3 m/s as ahead (unrealistic).
- Episode ends on: goal reached, any contact, capsize, time-out (set from channel length and cruise speed).

## Sensors and policy input

**Decision (8 Dec, Tim's view): a 2D lidar for ranging / obstacle detection only.** Horizon-level (heading only, so
roll and pitch do not tilt it), 40 sectors over 360 deg, nearest return per sector, last 5 scans stacked; optional
2.5D: 2-3 rows a few degrees apart for low objects. Noise and dropouts in training; each return tagged water or
object (simulator truth). Tim: the hull works in plane, near-surface vegetation can be ignored for now, and RGBD /
radar are the field trend; lidar stays because the real vessel has one. This replaces the 5 Dec "full 3D lidar"
choice; the full lidar stays for sensor studies (after the speed-up below it is affordable too).

What it needs before training with it:
1. Speed: ~77 ms per step at 1,024 worlds today (the largest single cost). Profile by part and sea state
   (`usv_lab/scripts/profile_sensing.py`, queue profile1), then speed up the slow part (likely the wave search: one
   fused GPU kernel per ray with Warp; skip rays that cannot reach the wave band).
2. A policy input: 2,880 ranges reduced to per-sector, per-row nearest returns, or a small encoder; last few scans
   stacked; noise and dropouts; each return tagged water / object (simulator truth) to measure clutter.
3. Detection rate per sea state (objects in range that the scan sees, vs truth), SS0-6.

Profile (5 Dec, RTX 4090, 2,048 boats, ms per scan): full lidar SS0 161 (wave search 36, obstacles 75, hulls 50);
SS3 / SS5 731 (wave search 606). At 10 Hz that is ~244 ms per training step on top of T2's ~91 ms (~3.7x slower).
Where the time goes: every march step evaluates all 2,880 rays x 32 wave components even where a ray is outside
the wave band or already found (masked after the fact), and the band (sum of amplitudes, 6.18 m at SS5) is far
looser than real crests, so at SS5 even sky rays search. Speed-up plan, in order: (a) tighter band and work only on
rays still searching; (b) one fused Warp kernel per ray (no [boats x rays x waves] tensors); (c) shape hits by kind
only (today every slot computes circle, capsule and box tests). Target: full lidar <= ~30 ms per scan at 2,048.

Done 5 Dec: (b) Warp kernel (`usv_core/lidar_warp.py`, default on CUDA): wave search 606 -> 11 ms (SS3) / 16 ms (SS5),
identical hits, ranges within 1 cm; flat water 36 -> 3 ms. (c) shape tests by kind only: obstacles 75 -> 20 ms, hulls
50 -> 14.5 ms. Full lidar now ~38 / 45 / 50 ms per scan at SS0 / 3 / 5 (was 161 / 731 / 731): ~+17 % training time
at 10 Hz. (a) not needed. Remaining option if needed: shapes in the Warp kernel too (~35 ms of the 45-50).

The cheaper rungs stay as fallbacks and comparisons: exact lists (T2 today, not transferable); a horizon-level ring
(the paper's choice); a few horizon-level rows.

Optional: a 22 x 40 forward depth image computed from the same simple geometry (not Isaac's camera rendering, too
slow at 2,048 worlds). Off at first; switched on to match the paper exactly.

Every rung gets sensor noise and dropouts in training. Own velocity enters the policy with the noise and
filtering a real GPS/IMU would give.

## Safe-speed labels

Status (5 Dec): implemented in `usv_core/safe_speed.py`, 11 Mac tests incl. two brute-force cross-checks
(instant and acceleration-limited). GPU (RTX 4090, 2,048 boats, 6 shapes + 4 boats): 72 x 16 grid 237 ms per
update (0.33 GB), 180 x 24 1.9 s, 360 x 32 5.9 s; after skipping unused transition pieces, instant labels: 72 x 16
48 ms, 180 x 24 371 ms, 360 x 32 1.17 s. Plan: 72 x 16 every 0.5 s for the T2 shortcut (~3 ms per step);
the paper's 360 x 32 needs a faster method (closed form for static shapes, culling far shapes). Defaults: 10 s look-ahead, ego bounding circle 3.05 m + 0.5 m margin.

For each of 360 directions, the slowest and fastest speed that does not lead to contact within a look-ahead time,
from the exact positions and velocities of every boat, obstacle and wall (paper's Algorithm 1). Computed in
`usv_core`, pure torch, tested on the Mac against hand-built cases (head-on boat, crossing boat, wall).

Boat-specific changes:

- **Reachability:** only velocities the boat can reach within the look-ahead, given its acceleration and turning
  limits, count as safe. A legged robot changes velocity in a fraction of a second; a boat cannot.
- **Waves:** the simulator knows the future sea, so labels may use it (the policy never sees it). Idea: shift or
  widen each safe set by where the coming waves will push the boat over the look-ahead; for robustness, use the
  spread over a few possible seas instead of the one future. Whether one forward rollout per boat is enough depends
  on how much drift depends on the boat's own velocity: being measured (section "Wave drift", below).
- **The boat's own velocity in the reward check:** raw vs short filter vs longer filter, chosen by a Mac test
  (how often the penalty flickers on a steady course in SS5 without lagging).
- Labels recomputed every ~0.5 s rather than every step, if cost requires.

## Rewards

Kept from T2: progress to goal, time cost, goal bonus, collision penalty, smoothness. Added: the safe-speed term
(paper Eq. 12). Paper weights are not stated, so ours are set with the usual Mac scripted check: good > slow >
wait > crash, plus a new case: "on a collision course but not yet close" must score below "same path, clear".
Safe speeds are never used as reward alone (timidity, see ablation).

## Curriculum

Up one level on a clean arrival, down one after contact (as T2). About 10 levels: traffic count and speed, then
clutter, then waves.

## Training stages

0. **Shortcut:** exact safe sets as input and reward (the paper's exact-label variant). Tests the idea before
   building VOP-Net. Can be tried on T2 first.
1. Plain policy on the chosen sensor rung (the paper's Basic).
2. Record scans with exact safe sets (driven by TransitPilot or the stage-1 policy); train VOP-Net (supervised).
3. Final policy from scratch with VOP-Net's map as input and reward.

Critic: privileged in every stage (exact lists, safe sets, curriculum level, sea state; may include the future
sea). Network: larger than T2's [128, 128] or a small encoder for the stacked scans; to be measured.

## Baselines and metrics

- TransitPilot (our candidate-scoring controller), a velocity-obstacle controller (the paper compares ORCA), zero.
- Metrics (eval_task.py already reports them): success, collisions, time-outs, smallest clearance, closest approach
  to traffic, path efficiency, time to goal. Fixed seed, 64 boats, per sea state.

## Wave drift (measurement, 4 Dec)

Question: does wave drift depend on the velocity the boat is trying to hold? If not, one forward rollout per boat
gives the drift for every candidate velocity in a safe-speed label.

Mac 6-DOF sim, `tools/analysis/drift_vs_velocity.py` (summary: `tools/analysis/drift_summary_2026-12-04.csv`):
SS3-5, 6 seeds each, 48 commands (12 headings relative to the waves x 0.5 / 1.5 / 2.5 m/s, plus no thrust), held by
the TransitPilot autopilot. Drift(T) = position in waves minus a calm-water twin started from the same state.
The label case ("branch"): one boat at 1.5 m/s is copied into all 48 commands at the same moment.

| Sea state | Mean drift, T = 2 / 5 / 10 s [m] | Error of using one drift for all commands (RMS) [m] | Error / drift |
|---|---|---|---|
| 3 | 0.24 / 0.70 / 0.77 | 0.011 / 0.095 / 0.42 | 0.05 / 0.14 / 0.54 |
| 4 | 0.34 / 1.03 / 1.22 | 0.018 / 0.14 / 0.61 | 0.05 / 0.14 / 0.50 |
| 5 | 0.45 / 1.38 / 1.69 | 0.028 / 0.20 / 0.74 | 0.06 / 0.14 / 0.44 |

- **Look-ahead up to 5 s: one rollout per boat is enough** (error 5-14 % of the drift, at most ~0.3 m).
- **10 s:** one drift is off by 0.4-0.75 m RMS (worst command 1.2-1.6 m). One rollout per heading barely helps
  (0.33-0.54 m). Options: per-command rollouts, or one rollout plus ~1.5 m extra margin.
- Cost (Mac CPU, float64, batched 1,024 boats): ~3 ms per boat per simulated second, so ~30 ms per boat for a 10 s
  rollout plus its calm twin. Lab GPU not measured.
- Caveats: most seeds were long swell (Tp drawn across the whole table range); only 3 base headings at one base
  speed in the label case; the 10 s spread includes unfinished turns of up to 180 deg. Placing every boat at the
  same start point instead mixes in where each boat sits in the wave pattern (error ~ drift), so the label case is
  the right comparison.

Decision for the spec: look-ahead up to 5 s uses one drift rollout per boat; longer look-aheads add a margin until
measured otherwise.

## Code reuse (survey, 4 Dec)

Reuse as is:
- **Flat 40-ray scan:** `LidarCfg(channels=1, vertical_fov=(0, 0), horizontal_res=9.0)` (`usv_core/lidar.py`).
  Hits `WorldObjects` (circle, capsule, rotated box; `world.ray_ranges`) and other hulls (`VesselBoxes`, own hull
  masked). Passing `FlatWater` as the sea makes the wave search near free. No cost measured yet for this setup
  (the 16 x 180 wave lidar is 75-77 ms/step at 1,024 worlds on waves, 3.5 ms on flat water).
- **Analytic depth image:** `world.ray_ranges` takes any ray set, so a 22 x 40 image is a different set of rays.
- **Quay walls:** `world.polyline()` (joined capsules) or long boxes; `signed_distance`, `clearance`, `collided`.
- **Lane traffic:** `Traffic.set_waypoints(points=[A, B], loop=True)` already runs a lane and turns back
  (kinematic, turn-rate limited), up to 8 boats per world (`max_vessels=8`).
- **Label helpers:** `Traffic.cpa` (closest approach and time to it), `Traffic.velocity`, `course_conflicts`;
  `TransitPilot.choose` scores candidate velocities against threats in batch, the nearest thing to velocity
  obstacles. No exact safe-speed code exists.
- **Task skeleton:** `transit_cfg.py` + `gym.register` in `tasks/__init__.py`; curriculum `mdp.traffic_levels`
  works for any task with terminations named `goal_reached`, `hit_obstacle`, `hit_traffic`.
- **Evaluation loop:** `eval_task.py` seeds, sea override, curriculum off, zero / random policies, JSON output.

Needs new code:
- **Horizon-level scan:** rays are fixed to the hull (full attitude). Add a yaw-only mode (or pass a yaw-only pose).
- **Mount height:** a level ray at deck + 1 m passes over pontoons (top 0.6 m). Set the scan height, or a low row.
- **Batched lane setup:** `set_waypoints` is one world at a time in Python; resets at 2,048 worlds need a batched
  version (only `set_steady_rows` is batched).
- **Channel placement:** a new event term (traffic placement today only plans encounters at the boat).
- **Obstacle slots:** fixed at 6 with fixed shapes (`obstacles_cfg.SLOTS`), tied to the scene bodies. Walls and
  more clutter mean new slots and bodies.
- **Observation terms:** no lidar, depth, previous-action or time-left term exists; frame stacking via Isaac Lab
  `history_length` is not used anywhere yet (not verified on Isaac 3.0).
- **Critic:** no `critic` observation group; every agent YAML has `separate: False`.
- **Safe-speed labels:** all new (`usv_core`). Note `TransitPilot._threats` treats every object as a circle at one
  end point, which is wrong for capsules and long walls; do not copy that for walls.
- **Evaluation:** `eval_task.py` hard-codes `Usv-Transit-v0` for its metrics and baseline; generalise to "any
  task with a goal, objects and traffic".

## Order of work

Status in brackets.

1. This spec, agreed with Tim. [draft sent to Jiadong; not yet to Tim]
2. Safe-speed labels in `usv_core` with tests (calm, then reachability, then waves). [done 5 Dec, c2596af; GPU
   cost being measured]
3. Shortcut on T2 (exact safe sets as input + reward; Mac reward check first). [next after GPU timing]
3a. T2 v5, privileged critic (`Usv-Transit-Critic-v0`: critic sees every obstacle and boat, time left, traffic
   level, Hs; separate value net). Tests the critic idea the corridor will use in every stage. [built 5 Dec,
   c7376ba; smoke passed; full run lost at 58 % in the lab's 5 Dec 21:26 reset; restart on Jiadong's word]
3b. T2 encounter fairness. [done 5 Dec: 5.3-5.4 % of full-task scenes hold an unavoidable overtaking boat
   (planned for an ego already at speed, starting 5-20 m behind); fix proposed, not applied. Corridor rule: every
   traffic boat must be avoidable by some escape when placed (minimum closing distance ~50 m for overtakers).]
3c. Full lidar: profile, speed up, policy input, detection rate (section "Sensors"). [speed-up done 5 Dec: 731 ->
   45-50 ms per scan in waves at 2,048 boats; next: policy input (sector x row reduction, stacking, noise, water /
   object tags), then detection rate per sea state]
4. Corridor world, flat scan, task config; Mac reward check; baselines. [world pieces done 8 Dec in
   `usv_core/corridor.py`: channel builder, lane traffic + ferries, fair placement; 6 tests. 2D/2.5D lidar mode done
   8 Dec (`LidarCfg(level=True, channels=1 or 2-3)`, `lidar.sectors()`, source tags, noise / dropouts; 5 tests).
   Isaac task `Usv-Corridor-v0` built 8 Dec (tasks/corridor_cfg.py, mdp/corridor.py); Mac reward order: drive
   58.0 > pass a buoy 1.6 m off 56.6 > hug a quay 2 m off 30.0 > dawdle 6.7 > wait -20 > crash -26 / -28.
   Lab 8 Dec: smoke passes (policy 216 / critic 270 inputs). Baselines (64 boats, SS2): zero 0 % (95 % time-outs);
   TransitPilot 64 % success, 34 % collisions, 72 s (before hardening).
   Hardened 8 Dec (the first layout let a boat just drive the axis): 2-5 fairway intrusions (buoys / piles on the
   axis, items and jetties at the fairway edge), all >= 4 m off the traffic lanes, so an 8 m gap always stays open
   each side of the axis; ferries plus overtakers that swing out to the axis mid-channel; every traffic path checked
   clear of every object (ferries with half length + half beam, since they turn 90 deg). All on the curriculum
   (CORRIDOR_LEVELS: clutter, traffic, intrusions, ferry share, overtaker share). Realised mix at the full task
   (60 scenes): 2.7 boats per scene, 8 % overtakers, 12 % ferries (below the nominal 30 / 20 %: boats failing the
   fairness or clearance checks are re-drawn and lane boats pass most); axis blocked in 42 of 60. Collision cost
   raised to -100 for the corridor (a crash late in the 185 m run scored above waiting at -40). Drawings:
   tools/analysis/plot_corridor.py.
   Baselines (step 4, lab, 64 boats, SS2, hardened full task): zero 0 %; TransitPilot with circles (T2's) 33 %
   (66 % collisions); TransitPilot with exact shapes 61 % (34 %); SafeSpeedPilot (velocity obstacles on the exact
   labels, 15 s look-ahead, acceleration limit) 80 % (19 % collisions, mostly ferries turning back), 62 s.
   Step 5, PPO lidar only (8-9 Dec, 2,048 worlds, 2,400 iterations, goal-distance curriculum 40 -> 185 m):
   seed 1 73.4 % (27 % collisions, 44.7 s), seed 2 68.8 % (31 %, 52.3 s); 0 time-outs, closest to traffic
   6.1 / 7.6 m. Beats TransitPilot exact (61 %), below SafeSpeedPilot (80 %). Needed on the way: non-finite
   guard (+ |x| > 1e6), learning-rate cap 1e-3, batched traffic placement. Sea state 2 is visually and
   physically near flat (surface std 4-11 cm); seed 1 at sea state 4 untrained: 3/12 in a video sample.
   Waves (9-10 Dec): sea_state(code, period="wind") (ECKV-consistent chop; the open-ocean table gave swell);
   traffic never passes through itself (placement runs all boats for the episode). Study A, sea-state transfer,
   512 boats, flat / SS2-5 wind, goal reached %: calm 74/53/28/15/8; fixed SS3 76/69/59/34/13; fixed SS4
   61/57/54/39/25; curriculum 2->5 65/62/52/39/24 (wave policies 1800 it; SS3, SS4 one seed). Training in
   waves doubles-to-triples success at SS3-5; SS3 costs nothing in calm water; SS4 / curriculum lose ~10 points
   there. Lidar returns on water: 9.5 % at SS4, 22 % at SS5. Report: claude.ai artifact "Corridor in Waves".
   Study C + lidar height (10-11 Dec; lidar now 0.6 m, was 1.4 m and blind to 1 m buoys). Policies compared at
   34,560 of 57,600 steps (time budget), 512 boats, flat / SS2-5 wind, goal %: basic calm 62/46/18/5/4; basic
   waves 0/0/0/0/0 (still on the short-channel curriculum at that step; full budget: flat 48, SS4 0); VOP both
   (map input + penalty, weight 1) calm 12/6/2/0/0, 63 % time-outs: the penalty taught it to hang back; VOP both
   with wave-aware map (margin 1.9 sqrt(Hs)) in waves 52/31/10/2/0, fewest collisions of any policy (10 % flat)
   but 39-58 % time-outs. SafeSpeedPilot plain 91/72/52/41/38, wave-aware 91/61/41/30/16 (the wider margin hurts).
   Lidar height: 0.6 m returns water on 43 % of beams at SS4 (1.4 m: 10 %); full-budget policies at SS4: 0.6 m
   calm 4, waves 0; 1.4 m calm 21, waves 38 (the 0.6 m waves run only reached sea level 2.16 vs 3.3; one seed).
   Sensor grid (out/sweeps/lidar_heights_all.txt): 1.0 m sees all buoys in flat water and 75 % of obstacle beams
   at SS4. Report: claude.ai artifact "Corridor Maps and Lidar"; figures tools/analysis/c3_report.py.
   Lidar height study (11-12 Dec, controlled: fixed SS3, 57,600 steps, seeds 1-2, tools/runs/lidar_study.py):
   mean goal % over flat/SS2-5: 0.6 m 49.3, 1.0 m 37.1 (seed 2 weak), 1.4 m 50.2 -> 0.6 and 1.4 m tie; 0.6 m better
   at SS5 (23 vs 14), 1.4 m at SS3 (58 vs 52). Trained x tested at 1.4 m: calm 64/55/38/11/1, fixed SS3 76/69/59/
   34/12 (seed 2: 73/67/57/40/15), fixed SS4 61/57/54/39/25, curriculum 58/58/50/38/28. Training at SS3 is the best
   all-round choice; SS4 / curriculum trade ~15 points in calm water for ~10-15 at SS5. Figures tools/analysis/lh_report.py.
   Next: retune the map penalty against waiting; map policies at full budget; study B (obstacle transfer)]
5. Stage 1 and the shortcut in the corridor on the lab (2,048 worlds).
6. VOP-Net (stage 2), then stage 3. Compare against the acceptance test.

## Open questions

1. Channel size, traffic count and speeds, boat sizes (Tim).
2. Keep our full boat model in the corridor, or start simpler (Tim)?
3. Target real boat and sensor for transfer: decides scan range, noise and rows (Tim).
4. Look-ahead time for the safe sets (paper: not stated). Proposal: from the boat's stopping distance at cruise.
5. Which sensor rung counts as "the minimum that transfers": decided by results, not up front.
