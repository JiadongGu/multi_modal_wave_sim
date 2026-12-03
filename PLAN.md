# PLAN: what Tim asked for, as a checklist

Scope: tooling to run a dynamics model (Eric's ROM, or our stand-ins) on many boats in Isaac Lab,
add sensors, and measure how far it scales. Since late Nov also a USVBench-style RL benchmark (Tim's ask): tasks,
baselines, training and fixed-seed evaluation (section G; current state in PROGRESS.md). Work top to bottom inside each section; sections B and C can run in parallel.

Legend: `[x]` done · `[ ]` to do · **blocked:** needs someone else first.

## A. Dynamics model plug-in (ready for Eric's ROM)

- [x] `HullModel` socket, `ModelContext`, `Composite` (`usv_core/model.py`)
- [x] `ConventionAdapter` for models in another convention, e.g. Fossen FRD, 6-vector tau (`usv_core/adapters.py`)
- [x] Applied in Isaac Lab every physics substep, world-frame wrench at the CoM (`usv_lab/tasks/usv_env.py`)
- [~] Drafted `docs/ROM_INTERFACE.md` + `docs/rom_example.py` (2026-11-13); waiting on Eric's answers.
      Write the input/output contract for Eric: inputs, frames, units, time step, memory/reset, and which forces
      the ROM owns (buoyancy? waves? propulsion?) so nothing is counted twice. `docs/ROM_INTERFACE.md`.
      **blocked:** answers from Eric and Tim.
- [x] `TorchModel`: load a saved PyTorch model file as a `HullModel` (batched on the GPU, optional history window)
      (`usv_core/rom.py`: TorchScript file + JSON description; modes add / replace / cost_only)
- [x] Cost knob: an untrained network of configurable size run every step with zero effect, standing in
      for a heavy ROM so its cost can be measured before it exists (`make_stand_in`, `bench.py --rom 3x256`).
      Result: ~7.5 ms/step whatever the size up to 6x1024 at 4,096 boats (10.4 ms); input gathering, not the
      network, is the cost. `bench/results/romcost/`

## B. Dynamics versions to benchmark

- [ ] Plain Fossen: flat water + buoyancy + damping + thrust (config switch, no new physics)
- [x] Waves + Fossen: the current stack (sea + buoyancy + damping + thrust)
- [ ] BEM + waves + Fossen: a `HullModel` from BEM coefficients (added mass, radiation damping, excitation).
      **blocked:** the BEM data or tool the team used.
- [ ] Added mass term (needed for a complete Fossen; uses `ctx.lin_acc` from the previous step)
- [ ] Compare against the existing (Cody's) implementation. **blocked:** access to that code.

## C. Sensors

- [x] IMU on every boat (`ImuCfg`, checked at rest and under thrust)
- [x] Top camera on every boat, isolated per boat (checked with a negative control)
- [x] Lidar on every boat against its own sea (`usv_core/lidar.py`)
- [x] Waves visible to cameras at training scale: GPU water (`tasks/water_kernel.py`), run on the lab 2026-11-16.
      Correct at 16/256/1,024 boats (mean 1 mm). Drawing all 1,024 seas: 1.8 ms; rendering them costs ~55 ms more per
      step (1,024 boats, camera: 10.8k -> 6.7k env-steps/s, 13.8 GB). `bench/results/gpuwater/`
- [ ] Water patch edge: 80 m patch; a boat pitched up in Hs 1.5-2 m sees past its edge (~0.3% of cameras).
      Add a coarse outer ring out to the horizon, or a bigger patch (costs rendering)
- [ ] Radar. **blocked:** Tim's answers (see "Questions for Tim"). Leaning: our own analytic marine radar in
      usv_core (like the lidar): 360 deg PPI image per boat, test targets, optional sea clutter and wave
      shadowing from our sea. Isaac's RTX radar is experimental, automotive-style, needs Motion BVH, and has
      no Isaac Lab wrapper (checked 2026-11-13)
- [ ] Measure the per-sensor cost (see D)

## D. Scaling benchmark (Tim's main question)

- [x] Timing breakdown inside the environment: physics, usv_core forces, lidar, water drawing, rendering (`tasks/timing.py`)
- [x] Benchmark scripts (`scripts/bench.py` one run, `scripts/sweep.py` the grid): boats × flat/waves × sensor set
      × camera resolution; headless, held random commands, warm-up excluded, GPU synchronised. Cost-knob size: to do
- [x] Record per run: env-steps/s, simulated s per real s, ms per step by component, peak GPU memory,
      reset count, GPU/driver/Isaac versions; flag black or corrupted camera images at scale
- [x] Full sweep 128 -> 4,096 boats (2026-11-16, `bench/results/full/`; camera runs draw water on every boat).
- [x] Find each configuration's ceiling (out of memory, or no further gain). RTX 4090 24 GB, 128x96 camera:
      no sensors / IMU: past 4,096 (2.6 GB); lidar: 4,096 ok but throughput flat at ~11k env-steps/s on waves;
      camera + water: 2,048 (21 GB), 4,096 fails; all sensors: 2,048 on waves (22.9 GB), flat 2,048 OOM (borderline)
- [ ] Results table and plots for Tim (CSV plus a page or doc)
- [x] Live viewer (`tasks/live_feed.py` + `scripts/live_view.py`). Cost at 1,024 boats, all sensors:
      metrics +0.4%, with camera and lidar +0.6% (identical runs differ by 0.1%). `bench/results/feed/`
- [x] First sweep, 128-1,024 boats: `bench/results/first/`. Fixed ~20 ms/step in usv_core forces dominates
      without sensors; lidar on waves and camera read-out dominate with them
- [x] usv_core forces: no per-step CPU->GPU copies, column depths computed once. Forces 19.9 -> 16.3 ms/step,
      1,024 boats no sensors 41.5k -> 49.3k env-steps/s. `bench/results/forcefix/`
- [ ] usv_core forces: the remaining ~16 ms is hundreds of tiny GPU launches; try torch.compile / CUDA graphs
- [ ] Lidar on waves: 77 ms/step at 1,024 boats (largest single cost with sensors on); faster surface search
- [ ] Camera read-out: 63 ms/step at 1,024 boats (128x96); check Isaac Lab's tiled camera

## E. Testbeds

- [x] Wigley hull (analytic, columns)
- [ ] BlueBoat: build hull columns from a mesh (`HullCfg(shape="mesh")`), reusing `tools/load_hull.py`'s loading

## F. Housekeeping

- [x] Verify the treadmill jump: IMU, camera and traffic across a recentre (check_tanker E3, check_traffic K2)
- [x] Spawn transient in waves: cause was PhysX's mass-only placeholder inertia on the first step; hull inertia now
      authored in USD before the sim starts (2026-12-02, bug_log)
- [ ] `usv_core`/`usv_lab` section in `docs/METHODS.md`
- [ ] Pull request: `usv-core` → `main`, after review

## G. Task harness (refuelling alongside, obstacles + traffic, docking)

- [x] Plan drafted: `docs/HARNESS_PLAN.md` (2026-11-25). Decisions D1-D5 first, then phases P0-P5.
- [x] P2a fleet batching (`usv_core/fleet.py`, `WaveField.select`): several vessels per world share its sea and
      treadmill offset; single-boat forces bit-identical. Isaac side (P2c) not started.
- [x] P2b part 1, world shapes (`usv_core/world.py`): circle / capsule / box / polyline per world, signed distance,
      vessel clearance and collision from a footprint outline, berths; each shape carries an asset name for visuals.
- [x] P2b part 2, lidar sees objects and other vessels (`lidar.scan(objects=, vessels=, self_slot=)`, exact
      ray vs extruded shapes incl. tops; `VesselBoxes`). Plain scans bit-identical. GPU checks: ISAAC_TEST_PLAN G.
- [x] P2b part 3, scripted traffic (`usv_core/traffic.py`): steady and waypoint vessels, wave riding, encounter
      generator (head-on / crossing / overtaking at a chosen CPA and time), CPA/TCPA, lidar boxes, clearance shapes.
- [x] Sea-state presets (`usv_core/seastate.py`): WMO heights + NATO modal periods (USNA EN400 Table 8.1), spans
      for curricula, Froude scaling, code_of(), steepness check (1/15 rule of thumb).
- [x] P0/P1 manager-based env + term library (`usv_lab/mdp/`), 7 trainable tasks + 4 check scenes; skrl PPO.
- [x] P2c Isaac scene: physics tanker, obstacles, scripted traffic (Wigley hulls), viewer with target marker.
- [x] T1 refuel alongside (`Usv-Refuel-v0`): SlotKeeper reference 89/80/67/25 %; PPO 94/81/45/22 % (SS3-6).
- [~] T2 transit (`Usv-Transit-v0`): TransitPilot reference 77/75 %; PPO v4 30/20 %. Next: longer training, asymmetric critic.
- [ ] T3 docking.
- [ ] Sensor tiers: IMU (0.5-1 d), lidar (3-4 d incl. speed-up), camera via teacher-student (4-6 d).
- [ ] Container image (move work off the lab machine); scenario file (YAML stage format).

## Questions for Tim

1. Radar: a spinning marine navigation radar (km range, PPI image) or a short-range radar (tens of m,
   point detections)? What should it detect (vessels, buoys, shoreline)? Is our own analytic model fine,
   or does he want Isaac Sim's RTX radar specifically?
2. Harness (docs/HARNESS_PLAN.md): Isaac Lab manager-based configs as the standard? Which ego hull for the
   reference tasks (Wigley / BlueBoat / GPPH)? Reuse, co-develop with, or stay separate from USVBench
   (github.com/whymy421/usvbench; who owns it)?

## Removed (2026-11-11), to keep the code lean

RL tasks and training configs (station keeping, pillar navigation), the old training dashboard and
sensor feed (replaced by the live viewer in D), the camera snapshot script, and lidar cylinders. All are in git history if needed.
Not planned: reward tuning, a trajectory-tracking task, photorealistic water, RTX lidar.
