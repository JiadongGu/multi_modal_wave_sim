# Tests to run when Isaac Sim is available again

Living list, updated as work lands. Everything here needs the lab GPU (or a cloud GPU with an RTX card);
everything that can be tested without Isaac is already covered by `usv_core/tests` (173 tests, Mac CPU).
Last update: 2026-11-29 (lab offline since 2026-11-19 23:27 EST).

Conventions: run from `~/IsaacLab` after `conda deactivate`; scripts are in `~/dev/mmws-usv-core/usv_lab/scripts`;
results go to `~/bench/<name>/` and are copied into the repo's `bench/results/<name>/`. Stop the live stream
before any timing run. "Pass" criteria are fixed in advance; record failures, don't loosen them after the fact.

## Order for the first session back (about 2.5 h)

1. A (machine health, 15 min) → 2. B (regression, 30 min) → 3. C (new usv_core code on the GPU, 20 min)
→ 4. D (manager-based check, P0, 1 h) → the rest as the corresponding work lands.

---

## A. Machine health (after the 2026-11-19 outage)

| # | What | How | Pass / record |
|---|---|---|---|
| A1 | Why it dropped off at 2026-11-19 23:27:51 EST | `python3 tools/lab/postmortem.py --boot <that boot>` (find it with `journalctl --list-boots`); recovery steps in `docs/LAB_RECOVERY.md` | Record the verdict and flagged lines. Second silent stop in a week (first: 2026-11-13 06:30). No health log existed then, so the verdict rests on the boot records |
| A2 | Start the health logger | `tmux new -d -s health "python3 ~/dev/mmws-usv-core/tools/lab/health.py"` (by hand after each boot; the account is shared) | `~/health/health-<date>.csv` gains a line a minute |
| A3 | Backup route | `hostname -I` → note the campus IP in memory | Recorded |
| A4 | Driver and kernel unchanged | `uname -r`, `nvidia-smi`, `dkms status` | Kernel 6.8.0-149, driver 565.77 (or note what changed) |

**Done 2026-11-30.** A1: no reboot happened (up 14 days), so the journal, not the post-mortem, gave the answer:
Wi-Fi dropped at 23:26:48 and NetworkManager stopped retrying. Network only, fixed (`docs/LAB_RECOVERY.md`). The 11-13
hang stays unexplained. A2: logging since 09:33. A3: 67.194.42.221. A4: unchanged (6.8.0-149, 565.77, DKMS for 138
and 149).

## B. Regression: nothing that worked has changed

Code changed since the last GPU run: `waves.py` (select/version counter), new `fleet.py`, `world.py`. The env
does not use the new code yet, so these runs must match the 11-16 results.

| # | What | Command | Pass |
|---|---|---|---|
| B1 | Smoke, flat and waves | `smoke.py --sea flat --steps 300`; `smoke.py --sea waves --throttle 1.0 --steps 300` | Flat: heave mean 0.000 m, tilt 0.0 deg; waves: no NaN, no resets except the known spawn dip |
| B2 | Sensors | `check_sensors.py --num_envs 4` | All 6 CHECK PASS (IMU at rest 9.81, IMU under thrust within 5 %, camera mount 0 cm, isolation) |
| B3 | Water | `check_water.py --num_envs 16`; `--num_envs 1024 --res 129x97` | 16: PASS, 0 GPU fallbacks; 1024: every eligible camera within 0.15 m except patch-edge views |
| B4 | Lidar | `check_lidar.py --num_envs 16` | Worst hit error < 1 mm; timing within 10 % of 7 / 76 / 300 ms (16 / 256 / 1024) |
| B5 | Throughput parity | `bench.py --num_envs 1024 --sensors none`; `--sensors all --water -1` | Within 3 % of `bench/results/full` (49.7k and 4.29k env-steps/s) |

**B1–B4 done 2026-11-30, all pass** (logs in lab `~/bench/regress-1130/`). B1 flat: heave 0.000 m, tilt 0.0 deg,
0 resets; waves: finite, 0 resets, tilt peak 23.5 deg at 2 s (spawn). B2: 6/6 CHECK PASS (IMU at rest 9.813, thrust
2.8 %). B3 16: PASS 3/3, no GPU fallback; 1024: 4 of ~1020 cameras past the patch edge at t=2 s only (known PLAN item,
0.4 %), the rest within 0.017 m. B4: worst 0.8 mm; 7.2 / 78.7 / 312 ms (+3–4 %, old GUI still open then); again
with the GPU free: 6.8 / 78.8 / 315 ms. B5: none 47.9k, 48.8k, 49.7k, 48.6k (mean 48.7k, -1.9 %, run-to-run ±2 %); all
4.23k (-1.3 %). PASS. Logs: lab `~/bench/batch-1130/`.

## C. New usv_core code on the GPU (micro-benchmarks, no Isaac scene needed)

Write `usv_lab/scripts/bench_core.py` (plain python with torch on cuda).

| # | What | Pass / record |
|---|---|---|
| C1 | `fleet.VesselGroup` wrench, 1 vs 2 groups per world, 1,024 and 4,096 worlds | Same forces as on CPU (allclose 1e-4); ms per call recorded |
| C2 | `SeaView` overhead vs the plain sea | < 5 % extra per force call |
| C3 | `world.WorldObjects.clearance`, 4,096 worlds × 16 objects × 12 points | ms recorded (CPU was 32 ms); expect a few ms |
| C4 | Treadmill with several vessels: shift + apply_shift on cuda | Forces before/after allclose |

**C done 2026-11-30, 10/10 PASS** (`usv_lab/scripts/bench_core.py`). C1 wrench GPU == CPU: 2.66 ms one group, 5.3–5.5 ms
two groups, same at 1,024 and 4,096 (launch-bound, not size-bound). C2 SeaView: -2 to -1 % (no overhead). C3 clearance
4,096 × 16 objects × 12 points: 0.49 ms (CPU 32 ms). C4 treadmill with ego + tanker: voyage positions and forces unchanged.

**G1, G3, G4, H6 run early 2026-11-30** (`usv_lab/scripts/bench_core2.py`, pure GPU). G1: 0 hit/miss disagreements in
737k rays; worst 3.05 mm at 88 m (3.4e-5 relative: PASS on the plan's 1e-4 rule; the script first used a 1 mm bar and
printed FAIL, now fixed). G3 lidar with 0 / 4 / 16 objects + 1 vessel: 1,024 worlds 304 / 320 / 367 ms vs 299 sea only
(+1 / +7 / +23 %); 4,096: 1,249 / 1,382 / 1,781 vs 1,215 ms (+3 / +14 / +47 %), peak 4.98 GB. G4: 0 own-hull hits with
`self_slot` (52k without), tanker seen in 64/64 worlds at 20.00 m. H6 traffic step + riding + CPA: 0.57–0.60 ms for
2 or 8 per world at 1,024 and 4,096 (CPU 43 ms). PASS.

## D. Harness P0: Isaac Lab manager-based environment (docs/HARNESS_PLAN.md)

| # | What | Pass |
|---|---|---|
| D1 | Port the float env to manager-based (action term does thrust + hydrodynamics each substep; treadmill + water before physics) | Runs; same obs layout |
| D2 | Physics parity | `smoke.py` numbers identical to B1 (same seed) |
| D3 | Sensor parity | `check_sensors.py`, `check_water.py`, `check_lidar.py` as in B |
| D4 | Speed parity at 1,024 and 4,096 worlds, none and all sensors | Within 5 % of the direct env. **More than 10 % slower → keep the direct env** (plan D1 alternative) |
| D5 | Isaac Lab's standard train script runs the task for a few iterations (rsl_rl or skrl), optional W&B logging | Finishes; rewards logged |

**D1–D4 done 2026-11-30: PASS, manager-based adopted** (`Usv-Float-Manager-v0`, logs in lab `~/bench/p0/`).
D2: smoke.py output identical, character for character, to the direct env (seed 42, waves + throttle 1.0 and flat,
300 steps). D3: 6/6 CHECK PASS, water 3/3, lidar worst 0.7 mm. D4 (env-steps/s, direct vs manager): 1,024 none
49.3k vs 48.3k (-2.1 %), 4,096 none 190.8k vs 186.4k (-2.3 %), 1,024 all 4,285 vs 4,259 (-0.6 %; rerun 4,367 vs
4,375). Run-to-run noise is about ±2 %. 4,096 all sensors crashes on both (known 2,048 camera ceiling). Per-step
breakdown matches (forces 16.5 vs 16.8 ms, lidar 77 vs 77, sensor read-out 125 vs 125). D5 moves to step 2 (P1).

**D5 done 2026-11-30 (step 2): PASS.** skrl PPO trains `Usv-HoldCourse-v0` (hold a target speed 0.5-3 m/s and
heading in Hs 0.5-2 m; privileged observations) with Isaac Lab's standard `train.py --rl_library skrl`. Run 2:
1,024 boats, 600 iterations, staggered episode starts, 12 min including video. Replay (`eval_course.py`, 16 boats,
seed 7, last checkpoint, mean actions), last 10 s of the episode: speed error 0.14 m/s, heading error 3.3 deg,
89 % of boat-time within 0.3 m/s and 10 deg; zero commands on the same seeds: 1.78 m/s, 77.8 deg, 0 %. Run 1
(300 iterations, lockstep episodes) had 0.59 m/s / 2.0 deg / 85 % and some boats reversing at full speed; run 2 has
none reversing, one boat turns the long way round (converges at ~23 s). Training-log episode numbers are not
comparable between the two runs (lockstep vs staggered); the replay is the fair test. TensorBoard: lab tmux `tb`,
`ssh -N -L 6006:127.0.0.1:6006 multy-surya@100.77.125.24`. Old direct env retired after this; regression on
`Usv-Float-v0`: smoke output identical to the retired env, sensors 6/6, water 3/3, lidar 0.7 mm.

## E. Several vessels in the Isaac scene (P2c, after the env wiring)

| # | What | Pass |
|---|---|---|
| E1 | Spawn a second vessel (60 m tanker) per world, physics-driven via its own `VesselGroup` | Floats at its design draft (±5 mm) in flat water |
| E2 | Both vessels ride the same sea | Tanker and ego placed at the same point in a test: same heave (within 1 cm) |
| E3 | Treadmill with two vessels | After a recenter: relative position unchanged (< 1 mm), voyage positions continuous, no jump in either vessel's IMU |
| E4 | Kinematic (scripted) vessel mode | Follows its prescribed path exactly; drawn pose matches |
| E5 | Cameras see the other vessel, only in their own world | Ego camera depth at the tanker equals the analytic distance (±2 cm); env 1's tanker never appears in env 0's camera |
| E6 | Cost per extra vessel at 1,024 worlds | ms per step and GB recorded (physics, forces, rendering) |

**Step 3 status 2026-11-30 (night 1).** Physics-driven tanker (Usv-Float-Tanker-v0), box and then Wigley visuals.
E1 PASS (0.3 mm), E2 PASS (tanker forces read its world's sea, exact), E3 PASS (gap change 0.004 mm, IMU unchanged),
E5 PASS on the Wigley hull (depth worst 0.31 cm, median 0.26 cm; the first box-hull version failed by 3 m because the
check counted pixels the backdrop hides: check fixed), E5 isolation PASS, G5 PASS (20.003 m, 0 own-hull hits), touch
ending PASS. Single-boat physics identical to before (smoke byte-identical). E4 (scripted mode) belongs to traffic.
OPEN: autopilot in waves FAILS (heading off up to 59 deg) because of a spawn kick in waves on the first step after a
reset (bug_log): engine inertia and torque handling verified exact; the env.step comparison is queued
(diag_torque.py). E6 cost: queued (the 4,096-world tanker run was cut off by the lab going offline at ~23:12).

## F. Objects in the scene (world.py → USD prims)

| # | What | Pass |
|---|---|---|
| F1 | Spawn visuals for `WorldObjects` (circle/capsule/box/polyline) from the asset registry | Prims at the shape positions |
| F2 | Camera depth matches the physics shape | Centre-pixel depth vs analytic distance to the shape, ±2 cm |
| F3 | Per-world isolation | No world's objects in another world's camera |
| F4 | Treadmill moves object visuals with the world | Depth image continuous across a recenter |
| F5 | Collision agrees with what the camera sees | Drive into a pier: `collided` turns true at contact; depth at that moment ≈ 0 |
| F6 | Model swap | Same seed with two asset variants: physics outputs bit-identical, images differ |
| F7 | Cost per object at 1,024 worlds (1, 4, 16 objects) | ms and GB recorded; camera ceiling with objects |

**Step 4 status 2026-11-30 (written, not yet run):** six drawn slots per world (4 pillars, 2 pontoons) mirrored by the
WorldObjects table, Usv-Float-Obstacles-v0. check_objects.py covers F1 (drawn = table), F2 (treadmill), G2 (lidar and
camera vs exact ray-cylinder distance), F4 (isolation), F5 (collision ending). Queued in tools/runs/queues/night2.json.

## G. Lidar sees objects and vessels (Step 3 landed 2026-11-29: `lidar.scan(..., objects=, vessels=, rows=, self_slot=)`)

| # | What | Pass |
|---|---|---|
| G1 | Same scans on cuda as on CPU (objects + vessel boxes, 256 worlds) | allclose 1e-4 on ranges |
| G2 | In the scene: lidar hits vs camera depth on the same object (pillar, pontoon top, tanker side) | Agree within 2 cm |
| G3 | Cost at 1,024 / 4,096 worlds with 0 / 4 / 16 objects + 1 other vessel | ms recorded vs B4. CPU baseline: 16 objects added ~4 % to a sea scan (256 worlds) |
| G4 | Own hull never appears in its lidar, the other vessel does | With `self_slot`: no hits closer than the hull edge on downward channels; tanker hits at the expected range |
| G5 | Lidar in the env uses `rows` + a `VesselGroup` sea view with 2 vessels per world | Ranges match a single-vessel scan placed at the same pose |

## H. Scripted traffic (Step 4 landed 2026-11-29: `usv_core/traffic.py`)

| # | What | Pass |
|---|---|---|
| H1 | Traffic drawn where the physics says (steady and waypoint vessels, with and without wave riding) | Drawn pose vs `Traffic.pose()` < 1 cm, < 0.1 deg |
| H2 | Encounter generator in the scene: head-on, crossing (both sides), overtaking | Measured closest approach and time match the requested values (±0.5 m, ±0.2 s) |
| H3 | Cameras and lidar see the moving traffic | Lidar range vs camera depth on a traffic hull within 2 cm |
| H4 | Traffic far from the ego is hidden or respawned | Nothing drawn beyond ~50 m of the plot centre; no traffic ever visible in a neighbouring world's camera |
| H5 | Collision with traffic ends the episode | `objects().collided` fires at contact; episode ends that step |
| H6 | Cost at 1,024 / 4,096 worlds with 0 / 2 / 8 traffic vessels | ms and GB recorded. CPU baseline: step + riding + CPA for 4,096 x 8 = 43 ms |

## I. Photorealism (P2c visuals)

| # | What | Pass / record |
|---|---|---|
| I1 | Water material variants (reflective, darker, glints) and lower sun | Pictures sent for review; render ms recorded |
| I2 | Horizon ring | `check_water.py` "looking past the patch" count drops to 0 at Hs up to 2 m |
| I3 | Visual randomisation between variants | Images differ per episode; physics bit-identical |

## J. Older open items (PLAN.md F)

| # | What | Pass |
|---|---|---|
| J1 | Spawn dip fix (boat diving at start in waves) | No boat below -1.5 m in the first 4 s of `smoke.py --sea waves --throttle 1.0` |
| J2 | Treadmill continuity of IMU and camera | No spike in IMU readings at a recenter; camera image continuous |
| J3 | W&B logging from bench/sweep (if added) | Run appears in Forge W&B with its metrics; key read from the environment, never printed |
