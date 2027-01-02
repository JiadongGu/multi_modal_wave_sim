# multi_modal_wave_sim (usv-core): architecture

Wave simulation and an RL benchmark for uncrewed surface vessels (USVs) on Isaac Lab 3.0 / Isaac Sim. Vessel
physics (waves, buoyancy, damping, thrusters, ROM socket, lidar, obstacles, scripted traffic, baseline controllers)
is plain batched PyTorch in `usv_core` (no Isaac imports, tested on the Mac). `usv_lab` wraps it as Isaac Lab
manager-based environments: one env class, a term library, 11 registered task ids (7 trainable with skrl PPO, 4
check scenes), plus scripts to evaluate, view and benchmark. `tools/` runs queued jobs on the lab GPU machine and
shows them on a dashboard. The older Isaac Sim extension (`exts/`) is legacy reference.

Last updated: 2026-12-04 (branch `usv-core`; generated and untracked: `bench/report/`, `bench/train_snaps/`).

**How to keep this file living** (rule also in the repo `CLAUDE.md`): any commit that changes structure, a public
class or function, a task definition, an observation / reward / termination / curriculum term, run tooling or a
convention updates the matching section here in the same commit, and adds a dated line to the Change log (section
11). Edit in place; keep one line per item; cite `path:line` for code claims; write "not checked" rather than guess.
Results live in PROGRESS.md and docs/HARNESS_PLAN.md; section 8 only mirrors them.

---

## 1. Repository map

```
ARCHITECTURE.md        this file
CLAUDE.md              commands, context files, rules for agents
PROGRESS.md            current state, next steps, results table (read first when resuming)
PLAN.md                Tim's asks as a checklist, sections A-G
DECISIONS.md           settled choices (date, decision, why, rejected)
README.md              what this is, for newcomers; points to docs/SCENARIOS.md
scenarios/             one YAML file per scenario: what world a test runs in (docs/SCENARIOS.md)
boats/                 one YAML file per boat, asv.yaml (ours) and catamaran.yaml (imported; make_catamaran.py writes its model)
docs/
  BOATS.md             how to import a boat from a 3D model, what can go wrong, what to trust; its table is written by tools/boat.py refresh
  SCENARIOS.md         how to run, write and check a scenario; its tables are written by tools/scenario.py refresh
  HARNESS_PLAN.md      task-harness design (layers, D1-D5, phases P0-P5) + T1/T2 result tables
  ISAAC_TEST_PLAN.md   GPU checks by section (A-J); check_* / bench_core* scripts print against it
  LAB_PROTOCOL.md      lab machine rules: health logger, hardening, runq rules, failing CPU core
  LAB_RECOVERY.md      bringing a dead lab machine back; reading the post-mortem
  METHODS.md           wave + hydrodynamics method of the extension era (last updated 24 Oct 2026)
  ROM_INTERFACE.md     contract for Eric's reduced-order model (+ rom_example.py); waiting on answers
  CORRIDOR_SPEC.md     draft spec for Usv-Corridor-v0 (4 Dec; nothing built; untracked)
usv_core/              pip package `usv_core` (deps: torch, numpy). Physics, pure PyTorch
  usv_core/*.py        see section 3
  tests/               Mac tests + sim6dof.py (CPU 6-DOF sim for controller tuning)
usv_lab/               pip package `usv_lab` (dep: usv_core); entry point `isaaclab.tasks` -> usv_lab.tasks
  usv_lab/tasks/       env class, base cfgs, one *_cfg.py per task, agents/*.yaml, drawn water, timing, live feed
  usv_lab/mdp/         term library (actions, observations, rewards, terminations, events, alongside, transit)
  usv_lab/perception/  boat_view.py: what the boat's camera shows in a scenario
  usv_lab/assets.py    Wigley visual hull USD, generated from the hull formula (with the raised bow, if set); V-bottomed `planing` hulls too
  usv_lab/asv.py       our standard boat: SENSORS (the one table of sensor places), `AsvHull` (HullCfg + the outline spray meets), `asv_usd(full)`
  usv_lab/asv_mesh.py  its drawn shape, made from numbers: parts, materials, USD text (light and full); by hand: tools/make_asv.py
  usv_lab/boats.py     another boat in a task: `with_boat(cfg, name)`, its sensors, its drawn model as USD, `policy_note`
  scripts/             eval, viewer, residual training, checks (check_*), diagnostics (diag_*), benchmarks
  tests/               Mac tests with stand-in envs (no Isaac)
exts/mmws.wave_sim/    LEGACY Isaac Sim extension (spectra, FFT/flat/wake fields, pressure buoyancy, damping,
                       thruster, hulls, USD bridge). usv_lab does not import it; see section 7
tools/
  runs/                runfmt.py (run folder format), runq.py (queue runner), ingest.py, queues/*.json, tests
  dashboard/           server.py (read-only page on :8770), doctor.py (setup check), static/, tests
  lab/                 health.py, netwatch.py, postmortem.py, watch.sh, install_user.sh, admin_hardening.sh, tests
  team/                team.py (work orders, gate, verdict, merge), sectors.json (one owner per file), tests
  boat.py              list, show, check boats; refresh the generated comments and table. No Isaac, no GPU
  scenario.py          list, show, check, explain scenarios; JSON Schema; refresh the generated comments and tables. No Isaac, no GPU
  wandb_sync.py        mirrors lab skrl runs to W&B from the Mac
  analysis/            drift_vs_velocity.py (Mac: wave drift vs held velocity, SS3-5) + drift_summary_*.csv;
                       encounter_fairness.py (Mac: unavoidable T2 traffic encounters) + encounter_summary_*.csv
  *.py, run_isaac.sh   extension-era scripts (make_hull, load_hull, make_scene, selftest, sweep_run, ...)
bench/                 plot_results.py, plots/*.png, results/<sweep>/*.csv (tracked);
                       report/, train_snaps/ (untracked images)
out/                   GENERATED, git-ignored: hulls, skies, run captures; out/runs/ = wandb_sync copies
wandb/                 GENERATED, git-ignored: W&B local run folders
usv_lab/logs/, outputs/  git-ignored (usv_lab/.gitignore)
```

Outside the repo: `~/gz_ws/bug_log.md` (every bug and result, dated); lab clones `~/dev/mmws-usv-core` (training)
and `~/dev/mmws-next` (viewer), both pull-only; lab skrl logs `~/IsaacLab/logs/skrl/<experiment>/<run>/`; lab run
folders `~/runs/<id>/` (`USV_RUNS`, tools/runs/runfmt.py:25).

## 2. Layers and data flow

```
TASK      objective, rewards, terminations, observations, curriculum   usv_lab/tasks/*_cfg.py + usv_lab/mdp/
SCENARIO  vessels, obstacles, traffic, sea state                       usv_lab cfgs -> usv_core fleet/world/traffic
ENGINE    physics, sea, sensors, treadmill                             usv_core + UsvManagerEnv
```
(layer names from docs/HARNESS_PLAN.md "Layers").

Per policy step (30 Hz; physics 120 Hz, `decimation = 4`, `sim.dt = 1/120`, usv_manager_env_cfg.py:116-118).
Order from the env docstring (usv_lab/usv_lab/tasks/usv_manager_env.py:1-12) and mdp/actions.py:

| # | Step | Owner |
|---|---|---|
| 1 | `process_actions` (once): clamp action, or SlotKeeper + `residual_scale` x action | mdp/actions.py:56 |
| 2 | lidar scan if due (every `LidarCfg.update_period` = 0.1 s), before the treadmill | `UsvManagerEnv.update_lidar` :373 |
| 3 | treadmill: worlds whose ego is > `recenter_radius` (10 m) from plot centre shift back; offset grows | `recenter` :386, `Fleet.apply_shift` |
| 4 | traffic advance + draw (pose writes only when rendering) | `update_traffic` :321, `usv_core.Traffic.step` |
| 5 | drawn water update (if `draw_water_envs` > 0) | tasks/water_visual.py, water_kernel.py |
| 6 | `apply_actions` (every substep, 4x): `Actuators.step` -> `Composite` model(BodyState, ModelContext) -> world-frame force/torque at CoM via `permanent_wrench_composer` | mdp/actions.py:82 |
| 7 | tanker (if any): Autopilot -> its actuators -> `fleet["tanker"].wrench` | mdp/actions.py:92 |
| 8 | PhysX integrates; `sim_time += physics_dt` | Isaac / actions.py:99 |
| 9 | terminations, rewards (x weight x dt), curriculum on reset, reset events, observations | Isaac Lab ManagerBasedRLEnv (order inside Isaac Lab: not checked here) |

Force model per vessel: `ColumnBuoyancy + HydroDamping + TwinThruster` (+ `TorchModel` ROM if `cfg.rom`; mode
`replace` drops buoyancy and damping), usv_manager_env.py:117-128. With `cfg.added_mass = AddedMassCfg()` (ego) or
`cfg.tanker.added_mass` the sum is wrapped in `AddedMass` (with `AddedMassCfg(planing=PlaningCfg())` a `planing` hull planes); None (default) is the physics all policies so far learned in. Policy sees privileged state only (no sensor
terms in any trained task). Timing per named part: `tasks/timing.py` (`StepTimer`, wraps physics/render/forces/...).

Positions: plot frame (PhysX, near the env origin) + `sea_offset` (per-world treadmill offset, `Fleet.world_offset`)
= voyage frame, used by the sea, goals, obstacles, traffic and observations (usv_manager_env.py:191).

## 3. usv_core (usv_core/usv_core/)

Every tensor has a leading batch dim N (one row per env). `__init__.py` re-exports the public names.

| File | Main names | What |
|---|---|---|
| conventions.py | `BodyState`, `Wrench`, `quat_to_matrix`, `body_to_world`, `world_to_body`, `wxyz_to_xyzw`, `xyzw_to_wxyz` | Frames, units, quaternion order (section 7); state in, wrench out |
| constants.py | `GRAVITY`, `WATER_DENSITY_FRESH/SALT` | Same values as the extension's globals.py |
| spectrum.py | `pierson_moskowitz`, `jonswap`, `cos2s_spreading`, `SeaCfg`, `WaveComponents`, `sample_components` | Spectrum -> K waves per env (default 32, JONSWAP gamma 3.3, band 0.6-3 omega_p) |
| waves.py | `WaveField` (socket), `FlatWater`, `SineWaveField`, `DriftingSea` (the same on a steady current), `SeaView` | height / velocity / slope at points, per env; `motion`: height, pressure height, velocity and its rate in one call; `select(rows)` gives a `SeaView` (row j answers with world rows[j]) |
| seastate.py | `sea_state`, `code_of`, `steepness`, `check_steepness` | WMO codes (heights) + NATO modal periods (USNA EN400 Table 8.1; open ocean, mostly swell) -> `SeaCfg`; `period="wind"`: fetch-limited wind sea, Tp from each world's Hs at ECKV steepness (`WIND_STEEPNESS` 1/30-1/19), 48 waves to 5 x omega_p (harbour chop); Froude `scale=` |
| scenario.py | `TABLE` (`Row`: name, unit, range, default, meaning, readers, WORKS or PLANNED), `Scenario` (frozen), `load`, `parse`, `to_yaml`, `contradictions`, `notes` (what will show only in part, or not at all), `summary`, `schema`, `usv_bow`, `ScenarioError` | A scenario file and everything that is checked about it. The files' comments, the guide and the schema come from `TABLE`; wrong, contradictory or PLANNED settings are refused when the object is made, from a file or in Python |
| weather.py | `Weather(scenario, num_worlds)` (`sea`, `wind`, `resample(ids)`), `Wind` (`at(points, t, height)`), `fetch_sea`, `wind_speed`, `period_of`, `profile` | Wind first, sea from it (JONSWAP fetch law, both ways); log profile; gusts: 8 sines of 30-600 m carried by the wind; its own random numbers, so the sea's stay as they are |
| windage.py | `WindageCfg`, `Windage(geometry, wind)` (`felt`, `wrench`) | Wind push, heel and turning moment on the drawn ASV: Blendermann 1994, row "speed boat"; only in the `Composite` when the scenario has wind |
| hull.py | `HullCfg`, `HullGeometry`, `ColumnBuoyancy` (`slanted=True`, used with added mass: full volume at any tilt) | Hull as vertical columns (shape `wigley`, `box`, `wedge` for drop tests, or `planing`: V bottom of constant deadrise, cut-off stern, rounded bow, drawn by assets.py; `chine`, `keel_rise`, `breadth` give its lines; `a2`: fuller Wigley ends as in Journee's models, not drawn by assets.py); mass from displacement; inertia from gyration radii; buoyancy + wave-slope force per column. `HullCfg.bow_freeboard` (default None: flat deck) raises the deck from midship to the stem; reserve buoyancy only, mass and drag unchanged |
| hull_mesh.py | `Model` (`load`, `solid`, `faults`, `shadow`), `float_hull` -> `Floating`, `MeshHull`, `ModelError` | A hull from an OBJ, STL or USD model, one or more hulls side by side: lines up through the model give bottom and deck, bisection the draft for a mass, a grid of cells the columns (shape `mesh`, `HullGeometry` reads its table). Also water line, areas for the wind, drag widths without the gap between hulls. Open cockpits count as dry; a bottom with holes, a wrong unit or axis is refused with a sentence. Numpy only |
| boatfile.py | `TABLE`, `Boat`, `load`, `parse`, `to_yaml`, `build` -> `Built`, `measure` -> `Found`, `check`, `trust`, `BoatError` | A boat file and what follows from it: hull, drag, propellers, sensor places, force model. Places in a file count from the middle of the hull and its lowest point; the water line is worked out. `check` floats, tilts and swings the boat with the tasks' own physics |
| damping.py | `DampingCfg`, `derived_coefficients`, `HydroDamping` | Linear + quadratic body-frame damping relative to the water, scaled by wet fraction; coefficients from the bounding box; step-stable form tau = -k nu / (1 + k dt / m). A `planing` hull's surge drag is skin friction (ITTC 1957) instead of the box |
| added_mass.py | `AddedMassCfg`, `AddedMass`, `without_heave_pitch`, `section_coefficients`, `pile_up`, `ellipsoid_ratios` | Off by default. Wraps the other force models and adds heave and pitch added mass, radiation damping (2D sources per section at the hull's heave frequency, with one time lag), slams (momentum theory with pile-up, entering only) and the fading of wave pressure with depth; solves (M + A) a = forces and returns the wrench that gives an engine with mass M that acceleration. Replaces damping.py's heave and pitch drag. Keeps memory: one call per physics step. `AddedMassCfg(planing=PlaningCfg())` adds planing.py |
| planing.py | `PlaningCfg`, `PlaningLift`, `savitsky` | Off by default, `planing` hulls only, used by `AddedMass`. Savitsky's lift from the wet length and the angle of the water, at his centre of pressure; the buoyancy lost behind a dry stern (from speed / sqrt(g x stern depth) 2.5); the steady part of the strip-theory momentum taken out, its unsteady part kept. Blended in between volume Froude 0.85 and 1.0. **Calm water only:** trim within 20 % of Fridsma's towing tank in 95 of 110 points, rise in 39, drag up to half too low on average (62 % for the worst hull); the blend speeds were chosen on the same tank data. Slams in waves are unproven (a blind comparison with footage failed), motions overdamped above Froude 1 |
| propulsion.py | `ActuatorCfg`, `Actuators`, `ThrusterCfg`, `TwinThruster` | (surge, turn) in [-1, 1] with lag/rate limit; two swivelling stern screws (or any number, `positions`, sharing 2 x `max_thrust`) + small differential; no thrust when a screw is out of water |
| model.py | `ModelContext`, `HullModel`, `ZeroModel`, `Composite` | The force-model socket; `Composite` sums named parts |
| rom.py | `RomSpec`, `RomCfg`, `TorchModel`, `make_stand_in`, `parse_size`, `ring` | TorchScript ROM (`.pt` + `.json` spec) as a HullModel; modes add / replace / cost_only; optional history |
| adapters.py | `ConventionAdapter`, `flu_to_frd`, `split6`, `join6`, `torque_about_com`, `body_velocity_inputs` | Wrap a model written in Fossen FRD / 6-vector tau |
| fleet.py | `VesselGroup` (`per_world`, `sea`, `voyage_state`, `wrench`), `Fleet` (`world_offset`, `apply_shift`, `reset_worlds`) | Several vessels per world share its sea and treadmill offset |
| world.py | `WorldObjects` (circle/capsule/box/polyline; `signed_distance`, `clearance`, `collided`), `Berths`, `VesselBoxes`, `footprint_outline`, `place_outline`, `ray_ranges` | Obstacles/docks per world, SDF distances, footprint clearance, hull boxes for lidars |
| lidar.py | `LidarCfg` (backend auto/torch/warp; level, noise_std, noise_rel, dropout, water, ref_range; for spray: reflectance, drop_ratio, blind, pulse), `LidarScan` (ranges, hits, source: NONE/WATER/OBJECT/VESSEL/SPRAY; water: true range to the water, "angle" only; clear, clear_source, light: the scan without the spray and the light left, with spray only), `water_return_chance(...)`, `sectors(ranges, cfg)`, `SeaLidar.scan(state, sea, t, objects=, vessels=, rows=, self_slot=, foam=, ripple=, spray=)` | Ray march vs own sea, plus exact rays vs shapes and vessel boxes. `water="solid"` (default): every beam that meets water returns; `"angle"`: a chance by angle, range and foam share, else inf / NONE (formulas and sources: top of the file). `spray=` (a SprayCloud, off by default): targets are lost with the light, spray itself returns, the stronger wins. Default 16 ch x 2 deg, 100 m. Wave search on CUDA via lidar_warp.py |
| lidar_warp.py | `available(device)`, `sea_ranges(...)`, `hit_cosine(origin, dirs, ranges, waves)`, `waves_of(sea, t, ...)` | The wave search as one Warp kernel per ray, and the angle to the water where each beam lands (SineWaveField / SeaView); matches the torch loop to float32 (check: usv_lab/scripts/check_lidar_warp.py); 37-56x faster at 2,048 boats |
| interference.py | `SprayCfg` (`SprayCfg.light()`: for training), `SprayCloud(hull, num_boats)` (`step(state, sea, t, dt, wind)`, `reset(ids)`, `depth()`, `in_air()`, `balls()`; puffs pos, vel, radius, mass, drop, age [N, 640]; ledger thrown, landed, thinned, crowded, aboard; truth slam, closing, sides, slams; `boat`; `keep_out(b, p, points, size)`; `foam` [N, 128, 128], `drift`, `level` for the camera), `outline(hull, x, z)` | Spray from bow slams (keel out, back at > 0.093 sqrt(gL)). `source="beams"` (default): splash.py at every step while the bow goes down; its water gathered into plumes and scaled BY EYE to look like clips from boats. `"wedge"`: the older Wagner wedge jets, one burst per slam, each side by how fast it closes with the water. Large drops land, mist hangs and drifts; amounts drawn per boat from ranges (sources: top of the file). The boat is solid (`solid`): puffs stop at its side, land on its deck (`aboard`), and none of what the sensors see reaches into it. Water that lands leaves white water that drifts and fades (`foam` seconds; 0: none). Sensors see each puff as `SprayCfg.lumps` smaller balls (`balls()`; for the wedge torn at the edge, `ragged`) and trace them with `chord(to, d, radius, limit, phase, ragged)`. Only a scan or a picture given one reads it; a scenario with `spray.detail` creates it |
| splash.py | `Shape` (`wigley`, `bow`, `of(HullCfg)`), `beams(shape, nose, heel, fall, ahead, left, depth, turn)` -> `Beams(pos, vel, water, lasts, spread_speed, spread_angle, known)` | The splash of a bow that hits still water, from hull shape, attitude and speeds: one beam per place and side, wedge flows plus a few corrections fitted to 16 particle splashes in 3D; `known` False outside what they covered, where the corrections fade out. No switches: a small change of the hit is a small change of the spray |
| interference_beams.py | `cross(origin, dirs, limit, cloud, blind, pulse, ratio)` -> `BeamSpray(depth, signal, range)` | Beams through a SprayCloud: optical depth by chords through the lumps of its puffs; the strongest echo of one pulse length of spray, with the few drops a narrow beam holds drawn at random. Torch reference and one Warp kernel per ray (different random numbers) |
| interference_air.py | `extinction(visibility_km, rain)`, `rain_extinction(rain)` [1/m], `falling(rain, wind, vel, quat, K, depth, height, ...)` -> [N, H, W] share of each pixel behind drops | Haze (Koschmieder, 3.9 / visibility), rain's own (Shipley et al. 1974), and streaks of the drops near the camera: sizes and wind as on the glass, one Warp kernel per drop. Used by water_fast.py and `BoatView` |
| interference_camera.py, light | `through_spray(..., light=True, sun=(way, light), sea=mask)` | rgb is linear light that may exceed 1 and comes back so; drops on the glass show the sun they bend, also from outside the picture; `sea`: where white water may lie |
| interference_camera.py | `CameraCfg` (glint, exposure, pupil, glass, sky, dim, sea, advancing / receding angle, coated, humidity, wiper, slots), `through_spray(rgb, depth, pos, quat, K, cloud, vel, cfg, glass, sky)` -> `SprayView(rgb, lost, wet)`, `LensWater(num_boats, K, (width, height), cfg)` (`step(cloud, pos, quat, vel, dt, wind)`, `reset(ids)`, `wipe(ids)`, `wet()`; drops place, volume; haze; landed, arrivals) | A SprayCloud in a camera's picture, torch only, made to look like spray (by eye): every ball of the cloud as specks and streaks that keep their places from picture to picture, white, darker under other spray; white water on the sea; hides within about 20 % what the lidar loses, over a whole picture, with the default source (the older `"wedge"`: 1.23-1.40 times). Water that lands on the lens merges, runs, dries and is seen through refraction and the pupil. Pictures without spray come back bit for bit. Called by `BoatView`, where the light on the spray comes from the painted sky. On Isaac's own plain background pass `sky=` (linear 0-1; 0.8): that grey is not the light |
| interference_camera.py, rain | `LensWater.step(..., rain=)` (mm/h, a number or [N]; None or 0: as before), `rain_drops(rate)`, `CameraCfg.weather("tracked" \| "noise")` (sets drops, drag, veil, uneven; `vary`), `LensWater.cover(share, ids)`, `water()`; film [N, cells], left; `renew`: batch, sheet [N, cells] | Rain on the camera's glass by the rule of the spray: water lands as fast as it flies into the glass, seen from the camera (`vel` must hold what the boat's turning adds). Wind and gravity push the drops along the glass. One amount of water, two ways to draw it: `tracked` (videos) follows large drops and has small ones as a pattern; `noise` (training) uses fixed random drops per boat. A hit (0.02 mm of spray on a cell within 0.1 s, or the splat of a drop from 1.5 mm up) puts its cells under a sheet of water for about a second and leaves other drops there (`CameraCfg.renew`, on with `drops`; False: the same drops come back). Off by default; a scenario with rain or spray and a camera uses it (`BoatView`) |
| traffic.py | `Traffic` (`set_steady[_rows]`, `set_waypoints[_rows]`, `step`, `pose`, `boxes`, `objects`, `velocity`, `cpa`), `encounter`, `course_conflicts`, `quat_from_euler` | Scripted kinematic vessels, optional wave riding; encounter planner (head-on / crossing / overtaking at a CPA and time) |
| corridor.py | `CorridorCfg`, `build_corridor(cfg, objects, world_ids, origin, heading, gen)`, `corridor_ends`, `corridor_slots`, `CorridorTrafficCfg`, `place_corridor_traffic(...)`, `corridor_lanes` | Harbour channel per world, batched: quay walls (capsules), clutter (moored boxes, piles, buoys) outside the fairway and the end zones, fairway intrusions (axis buoys / piles, edge items, jetties; >= lane_keepout off the lanes), min gaps; lane traffic (starboard lanes, turn-backs past the ends), ferries crossing, overtakers swinging to the axis; fair placement (start gap, spacing, no contact with a still ego for 10 s, all slots x tries checked in one batched look-ahead) and every traffic path clear of every object; per-world counts / shares for curricula. Tests: test_corridor.py |
| safe_speed.py | `SafeSpeedCfg`, `SafeSpeeds`, `safe_speeds(cfg, ego_pos, ego_vel, ego_heading, objects=, traffic=, rows=, drift=, margin=)`, `bounds`, `vo_penalty` | Velocity-obstacle labels: per direction x speed, contact within a look-ahead (exact segment-vs-shape, shapes grown by the ego's bounding circle), reachability (accel / turn rate, curved transition path), wave drift; paper bounds [lo, hi] and Eq. 12-15 penalty. Tests: brute-force cross-checks |
| autopilot.py | `AutopilotCfg`, `Autopilot`, `cruise_command`, `yaw_of`, `SlotKeeper(Cfg)`, `TransitPilot(Cfg)` | Plain controllers (below) |

Controllers (autopilot.py):
- `Autopilot` :45: cruise feed-forward + PI on speed, P on heading - D on yaw rate. Drives the tanker.
- `SlotKeeper` :94: T1 reference. Speed = leader speed + PI on along error (max 1.5 m/s closing); heading = leader
  heading + line of sight (20 m lookahead, cross integral). Tuned in the Mac sim (tests/test_slotkeeper.py).
- `TransitPilot` :154: T2 reference. Scores 11 heading offsets x 2 speeds (3.0 / 1.2 m/s) = 22 candidates by
  closest approach to obstacles (still) and traffic (holding course) within 30 s, 4 m margin, plus costs for
  deviation, slow, port turn, switching. Velocity-obstacle style; no COLREGs beyond the starboard preference.

Tests (usv_core/tests): one file per module (autopilot, conventions, damping, fleet, hull, interference, interference_camera, lidar, lidar_objects,
model_and_adapters, propulsion, rom, seastate, slotkeeper, spectrum, splash, traffic, transitpilot, waves, world).
Some cross-check against `exts/` when it imports (test_hull, test_damping, test_propulsion, test_spectrum).
`sim6dof.py`: CPU 6-DOF sim of the env's force model, semi-implicit Euler at 120 Hz, controller at 30 Hz.

## 4. usv_lab

### 4.1 Environment

- `UsvManagerEnv(ManagerBasedRLEnv)`, usv_lab/usv_lab/tasks/usv_manager_env.py:42. Used by every task id.
  - `_init_sim` :58 wraps the first `sim.reset` to create water meshes and `_author_hull_mass` :73 (mass, inertia,
    CoM written to USD before PhysX starts; fixes the spawn kick).
  - `load_managers` -> `_init_usv` :106: HullGeometry, mass/inertia via tensor API, sea (`SineWaveField` or
    `FlatWater` if `cfg.sea is None`), force `Composite`, `Actuators`, lidar, `WorldObjects` (obstacles), `Traffic`,
    `Fleet` (ego group + optional tanker group from `_init_tanker` :165).
  - Helpers read by terms and scripts: `boat_state`, `tanker_state`, `plot_position`, `sea_offset`, `vessel_boxes`,
    `resample_sea`, `place_traffic`, `update_traffic`, `draw_traffic`, `tanker_gap`, `obstacle_gap`, `traffic_gap`,
    `place_obstacle_bodies`, `update_lidar`, `recenter`, `place_tanker`.
  - `reset` :443: with `random_episode_start`, the first reset spreads episode counters.
- Base cfg `UsvFloatManagerEnvCfg` (tasks/usv_manager_env_cfg.py:111): 16 envs, spacing 100 m, 60 s, sea Hs 0.5-2 m
  Tp 5-9 s, thruster 1 kN per screw, lidar on, `recenter_radius` 10 m, `capsize_up_z` 0.2, drawn water off.
  Sub-configs there: `TankerCfg` (60 m Wigley, 25 kN/screw, 3 m/s, offset 25 m to port), `TrafficCfg` (12 m
  workboats, 4 slots, 2-4 used, kinds, t_meet, cpa, speeds, `levels` for curriculum).
- Scenario: `cfg.scenario` (None: nothing of this exists, every number as before). `with_scenario(cfg, s, camera=True)` in
  usv_manager_env_cfg.py puts a task into a scenario: seed, length, sensors, start heading 0 (its angles count from there), no sea curriculum. The env then
  builds `env.weather` (its sea is `env.sea`), `env.windage` (a part of the force `Composite`) and `env.spray` (a `SprayCloud`, stepped once per policy
  step before the scan, seen by lidar and camera; `update_spray`) and `env.boat_view`. `resample_sea` draws new weather. `boat.raised_bow` is `USV_BOW`: set it from
  `usv_bow(s)` before importing the tasks. The push acts on the ego only; scripted traffic feels neither wind nor current.
- Boat: `cfg.boat` (None: our ASV, every number as before). `with_boat(cfg, name)` in boats.py, `--boat NAME` in smoke, view, snapshot, eval_task and
  watch_policy, or the variable `USV_BOAT` (read when a task's settings are made, so it works in every script) set hull, body, mass, inertia, drag,
  propellers, drawn model, sensor places and `cfg.rom` from a boat file. `boats/asv.yaml` gives today's boat bit for bit. `with_scenario` works
  before or after it; spray is refused for imported boats (interference.py has the side of the Wigley hull written in).
- The boat's camera in a scenario: `env.boat_view` (perception/boat_view.py `BoatView`; None without a scenario, without `boat.camera`, or when Isaac
  draws water meshes). `top_cam` only. One chain on light, not on pictures: Isaac's rgb and depth -> `FastWater.light` (sea, sky, the sun's sparks, haze,
  falling rain) -> spray in the air -> `LensWater` (drops show the sun) -> meter, stray light, `FastWater.develop`. Gives `rgb`, `clean`, `light`, `depth` (sea in it), `gain`,
  and the truths `haze`, `drops`, `lost`, `wet`; worked out when asked, once a step. The glass is stepped in `env.update_spray`, looked at or not; a look before a reset is taken back (`keep`, `put_back`), so spray, its random numbers and the scans do not depend on who looks. `prepare_scene(cfg)`,
  before the env is built, sets Isaac's floor, sun, dome and camera from the scenario: one sun for all worlds, its light moved to the dome by the share of clouds, haze and rain. `training` camera: `noise` drops and light spray,
  `video`: `tracked` and full. The camera's place comes from `boat_state()`: Isaac's `camera.data.pos_w` is still the old place in the first
  picture after a reset, while the picture itself is right.. Observation term `mdp.observations.camera_picture`
  ([N, 3, 48, 64], 0 to 1); no task uses it. Corridor walls, piles and buoys have no bodies, so no camera sees them.
- Scene `UsvSceneCfg` (tasks/usv_env_cfg.py): ego hull `HULL` (Wigley 6.10 x 2.72 m, draft 0.60, freeboard 0.40,
  columns 8x4), `TANKER`, `TRAFFIC` hulls; IMU at the deck; `top_cam` 128x96 rgb + depth; dome + sun; backdrop.
  Hull bodies have no collision shape. The ego is drawn as our standard ASV (asv.py). `USV_HULL_VISUAL=asv|asv_full|wigley|box`
  (default asv, the light mesh; asv_full in the video scripts and watch_policy) changes the picture and what stops spray, never the
  motion. `USV_BOW=low|raised` is physics: low (default) is the 0.40 m deck every policy so far was trained and tested on; raised is the bow as
  drawn, 0.97 m (changes tests of old policies: change log, 27 Dec). New trainings should say which they use.
  Drawn and simulated shape: within 3 cm up to the deck line. Above it the drawn after deck is wider than the pointed Wigley stern
  (it carries the pods, 0.40 m above the water) and **pushes no water**; nor do the pods. The bow is drawn raised with either
  setting. Spray is stopped by hull, after deck and deck as drawn (`AsvHull.outline`), not by house, arch and drive covers: what
  gets into those is hidden by the picture's depth.
  Cameras: `boat_camera(name, video)` for `top_cam` (1 m ahead of midship, 1.55 m above the water, 10 deg down; 1.40 m until 27 Dec) and the optional
  `aft_cam`; video=True: 1280x720, 90 deg wide. Level lidar beams at 1.4 m pass under the camera and beside the arch: 0 of 40 meet
  the boat; tilted, up to 3 of 40 would (35 poses to
  15 deg of roll and 10 of pitch, mean 1.6). The simulated lidar does not see its own boat, as if a driver had masked those.
  Obstacle slots: tasks/obstacles_cfg.py `SLOTS` (4 pillars, 2 pontoons, kinematic, parked at z = -100 when unused).

### 4.2 Registered task ids (tasks/__init__.py)

All use entry point `usv_manager_env:UsvManagerEnv`. Base policy obs for every task: `body_lin_vel` (3),
`body_ang_vel` (3), `gravity_in_body` (3), `actuator_state` (2); the extra term is listed. Base terminations:
`capsized`, `not_finite`, `time_out` (truncation). Trained tasks turn lidar, IMU and camera off.

| Task id | Cfg | Ep. | Extra obs | Rewards (weight) | Extra terminations | Curriculum | Agent YAML |
|---|---|---|---|---|---|---|---|
| Usv-Float-v0 (check) | usv_manager_env_cfg:UsvFloatManagerEnvCfg | 60 s | - | zero_reward (1) | - | - | - |
| Usv-Float-Tanker-v0 (check) | float_tanker_cfg:FloatTankerEnvCfg | 60 s | - | zero | touched_tanker, lost_tanker (80 m) | - | - |
| Usv-Float-Obstacles-v0 (check) | obstacles_cfg:FloatObstaclesEnvCfg | 60 s | - | zero | hit_obstacle | - | - |
| Usv-Float-Traffic-v0 (check) | traffic_cfg:FloatTrafficEnvCfg | 60 s | nearest_traffic k=2 (10) | zero | hit_traffic | - | - |
| Usv-HoldCourse-v0 | hold_course_cfg:HoldCourseEnvCfg | 30 s | course_error (3) | track_speed (1), track_heading (1), action_rate (-0.05) | - | - | skrl_hold_course_ppo |
| Usv-StationKeep-v0 | station_keep_cfg:StationKeepEnvCfg | 40 s | station_error (5) | station_progress (1), track_station (1), station_heading (0.5), action_rate (-0.05) | left_station (40 m) | - | skrl_station_keep_ppo |
| Usv-Waypoints-v0 | waypoints_cfg:WaypointsEnvCfg | 60 s | waypoint_targets (5) | waypoint_progress (10; bonus 10, radius 4 m), action_rate (-0.05) | done = all_waypoints_reached | - | skrl_waypoints_ppo |
| Usv-PathFollow-v0 | waypoints_cfg:PathFollowEnvCfg | 60 s | waypoint_targets (5) | as Waypoints + off_line (-0.1, deadband 1 m) | done | - | skrl_path_follow_ppo |
| Usv-Refuel-v0 (T1) | refuel_cfg:RefuelEnvCfg | 90 s | alongside_error (7) | slot_progress (10), slot_position (1), slot_heading (0.3), slot_speed (0.3), slot_hold (0.5), ended_badly (-50), ended_by touched_tanker (-150), action_rate (-0.05) | touched_tanker, lost_tanker (60 m) | sea_state_levels (3-6, promote 0.6, demote 0.2) | skrl_refuel_ppo |
| Usv-Refuel-Residual-v0 | refuel_cfg:RefuelResidualEnvCfg | 90 s | + base_command (2) | as Refuel + residual_size (-0.1) | as Refuel | promote 0.8 | skrl_refuel_residual_ppo |
| Usv-Transit-v0 (T2) | transit_cfg:TransitEnvCfg | 75 s | goal_error (3), nearest_obstacles k=3 (9), nearest_traffic k=2 (10) | goal_progress (10), time_spent (-0.2), near_miss (-0.5), ended_by goal_reached (300), hit_obstacle (-1200), hit_traffic (-1200), action_rate (-0.05) | hit_obstacle, hit_traffic, goal_reached | traffic_levels (TRAFFIC_LEVELS, 5 rows) | skrl_transit_ppo |
| Usv-Transit-Critic-v0 (T2 v5) | transit_cfg:TransitCriticEnvCfg | 75 s | policy as T2; critic group: own state, goal, nearest_obstacles k=6 (18), nearest_traffic k=4 (20), time_left, traffic_level_obs, sea_hs (1 each) | as T2 | as T2 | as T2 | skrl_transit_critic_ppo (separate: True, value input STATES; log folder usv_transit_critic) |
| Usv-Corridor-v0 | corridor_cfg:CorridorEnvCfg | 100 s | policy: own state (11), goal_error (3), previous_action (2), lidar_stack (5 x 40, 2D level lidar, 60 m); critic adds nearest_clutter k=6 (18), nearest_traffic k=6 (30), channel_pose (4), time_left, sea_hs | as T2 (transit_cfg.RewardsCfg) | as T2 | corridor_levels (CORRIDOR_LEVELS: clutter / traffic counts, 5 rows) | skrl_corridor_ppo (separate, STATES, [256, 128]; log folder usv_corridor) |

Task goals and set-up (from each cfg's docstring):
- HoldCourse: target speed 0.5-3 m/s and any heading per episode (`sample_course`); 1,024 envs; all seas drawn.
  StationKeep, Waypoints, PathFollow inherit HoldCourse's settings (1,024 envs, `draw_water_envs = 100_000`).
- StationKeep: station 2-10 m away with a heading (`sample_station`).
- Waypoints / PathFollow: chain of 4 waypoints, legs 15-25 m, turns up to +-1 rad (`sample_waypoints`).
- Refuel: tanker 60 m Wigley, physics-driven, 3 m/s, starts 25 m to port (+-10 m along, +-5 m across); slot
  `AlongsideCfg.slot = (0, -25)` in the tanker frame (25 m to starboard), tol 2 m / 10 deg; ego starts at
  2-3.5 m/s (`reset_alongside`); sea `sea_state(3)` then curriculum. Residual: `residual_scale = 0.5` on SlotKeeper.
- Transit: goal 60-100 m within +-20 deg of start heading, reach radius 5 m; 2-6 obstacles along the route (up to
  12 m off the line, >= 15 m from start and goal, re-drawn off traffic courses, `obstacle_tries` 8); traffic
  planned for ego 2.5 m/s, t_meet 10-30 s; env spacing 150 m; sea `sea_state(3)`. TRAFFIC_LEVELS: 0 = no boats,
  1 = one wide, 2 = two, 3 = three closer, 4 = full task (2-4 boats, CPA 0-12 m).

Curricula: `sea_state_levels` (mdp/alongside.py:157) up one level after a timed-out episode held >= promote,
down after an early end or held < demote. `traffic_levels` (mdp/transit.py:195) up after goal without contact,
down after any collision, time-out keeps. Both return the mean level as a tensor. Eval and viewer set
`cfg.curriculum = None` (eval scores the full task).

Termination names read by other code (rename = update these): `goal_reached`, `hit_obstacle`, `hit_traffic`
(transit.traffic_levels, eval_task.py:163, Transit rewards via `ended_by`); `touched_tanker` (Refuel reward
`ended_by`); `time_out` (curricula via `termination_manager.time_outs`).

Agent YAMLs (tasks/agents/): all skrl PPO, seed 42, shared policy/value (`separate: False`), [128, 128] layers,
32 rollouts, 5 epochs, 4 mini-batches, lambda 0.95, lr 3e-4 (residual: 1e-4 fixed, `initial_log_std` -1),
`discount_factor` 0.998 except HoldCourse 0.99. Timesteps: HoldCourse 9,600 (300 it); StationKeep, Waypoints,
PathFollow 19,200 (600 it); Refuel, Refuel-Residual, Transit 38,400 (1,200 it). Log dir `usv_<task>`.

### 4.3 mdp term library (usv_lab/usv_lab/mdp/)

Rule: nothing in mdp/ may import `isaaclab.envs` (settings files import mdp before Isaac starts; mdp/__init__.py).

- actions.py: `UsvThrustAction` / `UsvThrustActionCfg(residual_scale=None)`; action dim 2 (surge, turn).
- observations.py: `body_lin_vel`, `body_ang_vel`, `gravity_in_body`, `actuator_state`, `yaw`, `course`,
  `course_error`, `to_body_xy`, `station`, `station_error`, `waypoints`, `waypoint_targets`, `nearest_obstacles(k)`,
  `nearest_traffic(k)`. Distances scaled (/10 m, /20 m); no noise.
- rewards.py: `zero_reward`, `track_speed`, `track_heading`, `action_rate`, `track_station`, `station_heading`,
  `waypoint_progress` (stateful), `line_distance`, `cross_track` (do not use as positive per-step pay), `off_line`
  (cost), `station_progress`.
- terminations.py: `capsized`, `not_finite`, `time_out`, `touched_vessel`, `vessel_too_far`,
  `all_waypoints_reached`, `left_station`, `hit_obstacle`, `hit_traffic` (all distance checks, no contact physics).
- events.py: `create_water`, `reset_boats` (new sea, offset 0, ego on the wave surface, places tanker and traffic),
  `sample_course`, `sample_station`, `sample_waypoints`, `place_obstacles`.
- alongside.py (T1): `slot`, `slot_errors`, `in_slot`, `alongside_error`, `base_command`, `slot_progress`,
  `slot_position`, `slot_heading`, `slot_speed`, `slot_hold` (keeps `env.slot_time`), `residual_size`,
  `ended_badly`, `ended_by(term)`, `reset_alongside`, `sea_state_levels`.
- transit.py (T2): `goal_distance`, `nearest_gap`, `sample_goal`, `place_obstacles_on_route`, `replace_traffic`
  (exported, not used by any cfg), `time_spent`, `goal_error`, `goal_progress`, `near_miss`, `goal_reached`,
  `traffic_plan`, `traffic_levels`.

Other usv_lab modules: tasks/water_visual.py (one water mesh per env, from usv_core's sea, written into Fabric via
usdrt), tasks/water_kernel.py (Warp kernel for that on the GPU), tasks/water_look.py (`water_look(waves)`: roughness and
foam threshold from the wind a sea implies; used by water_fast.py, not by Isaac's drawn water), tasks/water_fast.py
(`FastWater(num_envs, FastWaterCfg, device, seed)`: `draw(rgb, depth, pos, quat, K, sea, t)` paints sea and sky into camera pictures
with one Warp kernel, `reset(ids)` draws new light, colours and roughness; `light_of(height, side, clouds)`; used by `BoatView`; docs/WATER.md), tasks/live_feed.py (feed for scripts/live_view.py),
tasks/timing.py, assets.py (`wigley_usd`), asv.py / asv_mesh.py (the standard boat).

### 4.4 Scripts (usv_lab/scripts/, run with `./isaaclab.sh -p <repo>/usv_lab/scripts/<x>.py`)

- eval_task.py: fixed-seed eval, one episode per boat; `--task --policy trained|zero|random|autopilot --run
  --checkpoint --sea_state --num_envs 64 --seed 11 --out`, `--scenario NAME|FILE [--no_camera]` (also in video_transit.py and watch_policy.py;
  docs/SCENARIOS.md). `Usv-Float-v0 --policy zero` reports how the boats drift. Prints `EVAL RESULT <task> <policy>: success X % ...`,
  writes JSON to `<run>/eval`. `autopilot` = SlotKeeper (Refuel) or TransitPilot (Transit). Success rules: its
  docstring (eval_task.py:6-17).
- watch_policy.py: viewer playing the newest checkpoint, reloads every `--reload_s`; keys C (free camera), N (next
  world); `--traffic_level`, `--no_marker`, `--free`; treadmill off unless `--treadmill` (`recenter_radius` 400).
- train_residual.py: Isaac Lab skrl train with the action head zeroed (residual tasks).
- video_transit.py: T2 clip of one checkpoint (--checkpoint, --label), one clip per world + a grid, goal ring,
  outcome frozen per world (queue video4).
- video_boat_view.py: `--scenario NAME|FILE [--task --seconds --circle --stills --out]`: film of the boat's camera in a scenario, with the boat from
  outside in a corner and wind, rain, sun and heading in a line.
- video_refuel.py, eval_course.py, snapshot.py, view.py, live_view.py (plain python3), smoke.py.
- check_*.py (lidar, objects, sensors, tanker, traffic, water) and bench_core*.py: ISAAC_TEST_PLAN.md sections.
- diag_*.py (line, refuel, spawn, torque): one-off investigations.
- bench.py (one benchmark row to CSV), sweep.py (grid of bench.py runs).

Tests (usv_lab/tests, no Isaac): test_alongside, test_rewards, test_transit (scripted episodes on stand-in envs:
good > lazy > wait > crash), test_assets, test_water_kernel (Warp on CPU), test_water_fast (same), test_perception_boat_view (the env's own
code on stand-ins: what the file says reaches the picture, resets, treadmill, off is off), test_water_look (foam
sampled from SineWaveField vs the whitecap fit), test_asv (drawn shape = physics = what stops spray, within 3 cm; drawn sensors = mounted
sensors in every registered task, whose settings are made with stand-ins for Isaac).

## 5. Tooling

- Run queue `tools/runs/runq.py run|check <queue.json> [--wait]` (one queue at a time per machine via runq.lock; `--wait` chains after the running one); `touch ~/runs/STOP` stops after the current job. Jobs
  may only run repo scripts or `isaaclab:train` / `isaaclab:play`. Rules (runq.py:33-40, 223-260):
  health logger must have written within 180 s (else refuse; `USV_ALLOW_NO_HEALTH=1` overrides); jobs with
  `--num_envs` > `USV_MAX_ENVS` (default 2048) are skipped; GPU >= 83 C waits for < 75 C (max 30 min); 12 s gap
  between jobs (`USV_QUEUE_GAP`); a segfault within 90 s with no results is retried once; `USV_AVOID_CPUS=10,11`
  runs jobs under `taskset` off those CPUs. Run folders: `tools/runs/runfmt.py` (`~/runs/<id>/run.json`, log.txt,
  checks.jsonl); `queue_state.json` in the root.
- Queues: `tools/runs/queues/*.json` (one per batch: refuel1-8, transit1-6, wpt4, path3/4, ...).
- Lab workflow (docs/LAB_PROTOCOL.md): pull-only clones, never push from the lab; queues run in tmux with
  `USV_AVOID_CPUS=10,11 python3 tools/runs/runq.py run <queue>`; after an outage run postmortem.py and
  `install_user.sh --at-boot`; admin hardening applied 2 Dec (CPUs 10/11 offline, panic reboot, watchdog, 350 W).
- Dashboard: `python3 tools/dashboard/server.py` on the lab (127.0.0.1:8770, read-only; launch off by default);
  tunnel from the Mac (command in LAB_PROTOCOL.md D). `doctor.py` = setup check.
- W&B: `~/.venvs/wandb/bin/python tools/wandb_sync.py --recent 12 [--watch 300]` on the Mac; copies lab logs into
  `out/runs/`, key from `WANDB_API_KEY` or Keychain service `wandb`; project astra-rl/usv-benchmark.
- Analysis (Mac): `PYTHONPATH=usv_core python3 tools/analysis/drift_vs_velocity.py [--quick]` (~19 min full,
  ~3 min quick); results in docs/CORRIDOR_SPEC.md "Wave drift".
- Viewer on the lab: `bash tools/lab/watch.sh <task> [args]` from `~/dev/mmws-next` (tmux session `watch`).
- Tests (Mac): `PYTHONPATH=usv_core python3 -m pytest usv_core/tests usv_lab/tests tools/runs/test_runs.py -q`;
  also `tools/lab/test_lab_tools.py`, `tools/dashboard/test_dashboard.py`. All five together: 229 passed, ~4 min
  (Mac, 2026-12-04). GPU checks: ISAAC_TEST_PLAN.md.

## 6. Conventions and invariants

- Batches: leading dim N, one row per env (usv_core/usv_core/conventions.py:1-7).
- Units: SI only, radians; deg/s from USD converted at the env boundary (conventions.py:9-12).
- Frames: world z up; env-local = world minus `scene.env_origins`; body FLU at the CoM: x bow, y port, z up
  (conventions.py:14-28). Fossen FRD only through `adapters.py`. Pitch bow-up is negative
  (usv_manager_env.py:426). Hull frame: origin midship on the design waterline; `HullCfg.com` measured from it
  (hull.py:65); the rigid body origin is the CoM = bounding-box centre (usv_env_cfg.py docstring).
- Quaternions: (x, y, z, w) in usv_core and Isaac Lab 3.0; (w, x, y, z) in USD and `exts/`; convert only with
  `wxyz_to_xyzw` / `xyzw_to_wxyz` (conventions.py:30-35).
- Actions: (surge, turn) in [-1, 1]; turn +1 = full helm to port (propulsion.py:13-15).
- Wrench: world frame, torque about the CoM (conventions.py:129).
- Timing: physics 120 Hz, policy 30 Hz (decimation 4), lidar 10 Hz, camera 30 Hz.
- Discount 0.998 (~17 s horizon at 30 Hz) for multi-second tasks; 0.99 is ~3 s (DECISIONS.md, 2026-12-01).
- Reward manager multiplies each term by weight x dt: a one-off bonus of B needs weight ~30 B (transit_cfg.py
  RewardsCfg comments). skrl logs only tensors from `extras["log"]` (alongside.py:161-163).
- Every reward change is checked on the Mac with scripted episodes before GPU time (DECISIONS.md; usv_lab/tests).
- A per-step payment in a task that ends on success makes waiting optimal; use progress + costs (waypoints_cfg.py).
- Collisions are distance checks on usv_core tables (`WorldObjects`, `Traffic`, footprint outline); hulls have no
  collision shapes; obstacles and traffic bodies are kinematic and drawn only.
- Treadmill: voyage position = plot position + `sea_offset`; one offset per world shared by all its vessels.
- Hull mass/inertia must be authored in USD before the sim starts (`_author_hull_mass`); else first-step spin.
- Terms that read per-episode buffers create them lazily: Isaac Lab calls every observation once while building
  the managers, before the first reset (transit.py:36-38).
- mdp/ must not import `isaaclab.envs`.
- Plain controllers are the reference result for hard tasks; a policy counts only if it beats one (DECISIONS.md).
- Lab: 2,048-world cap; jobs off CPUs 10/11; training headless, viewer separate.

## 7. Legacy and outside pieces

- `exts/mmws.wave_sim`: earlier Isaac Sim extension (spectra PM/JONSWAP/ECKV, FFT/flat/wake fields, pressure
  buoyancy, damping, twin-screw thruster, hulls, USD bridge, UI). `usv_core` and `usv_lab` packages do not import
  it (grep, 2026-12-04); usv_core damping/thruster/spectrum follow its formulas; some usv_core tests and
  tools/make_hull.py, tools/selftest.py, tools/run_isaac.sh use it. METHODS.md documents it.
- `~/gz_ws/src/asv_wave_sim` (gz-waves, Gazebo/ROS side): outside this repo; legacy for this work (per the
  architecture session; not checked).

## 8. Current results (copied from PROGRESS.md "Results", 2026-12-04)

eval_task.py, 64 boats, seed 11.

| Task | Result | Reference |
|---|---|---|
| HoldCourse | 89 % | - |
| StationKeep | 87.5 % (was 28 %) | - |
| Waypoints | 73.4 % (3.61 of 4) | - |
| PathFollow | 95.3 % (was 0 %) | - |
| T1 Refuel, PPO direct v2 | SS3 94 / SS4 81 / SS5 45 / SS6 22 % | SlotKeeper 89 / 80 / 67 / 25 % |
| T1 Refuel, residual v4/v5 | 66-69 % at SS3 (parked) | |
| T2 Transit, PPO v4-resume | SS3 52 / SS5 47 % (38-39 % collisions) | TransitPilot 77 / 75 % |

Where results live: docs/HARNESS_PLAN.md (T1/T2 tables with all versions), `~/gz_ws/bug_log.md`, W&B
astra-rl/usv-benchmark, lab `~/IsaacLab/logs/skrl/usv_<task>/<run>/` (checkpoints, `eval/*.json`), lab `~/runs/`
(dashboard), scaling sweeps in `bench/results/<sweep>/` with plots in `bench/plots/`.

## 9. Known limitations and open issues

- T2 traffic placement can make unwinnable scenes: 5.3-5.4 % of full-task scenes hold an overtaking boat no escape
  avoids (planned for an ego already at 2.5 m/s; placement never checks traffic against the ego). Fix proposed
  (overtaking t_meet floor for >= 50 m closing distance), not applied (tools/analysis/encounter_fairness.py).
- Thruster model is symmetric: full astern reaches the same 5.3 m/s as ahead.
From PROGRESS.md / PLAN.md / docs, 2026-12-04:
- T2 PPO (52 / 47 %) below TransitPilot (77 / 75 %); next: resume again or v5 asymmetric critic.
- Isaac vs Mac TransitPilot gap (77 vs 81 %) not explained; 2 Dec 12:01 lab crash cause unknown; drift realism
  unverified (ask Eric).
- Dashboard not in the lab's @reboot crontab.
- Residual RL on SlotKeeper parked (DECISIONS 2026-12-02).
- usv_core forces ~16 ms/step from many small GPU launches (torch.compile / CUDA graphs untried); lidar on waves
  77 ms/step and camera read-out 63 ms/step at 1,024 boats (PLAN.md D).
- 80 m water patch edge visible to ~0.3 % of cameras in Hs 1.5-2 m (PLAN.md C).
- Not built: plain-Fossen switch, 3D BEM model, added mass in surge / sway / roll / yaw, radar, BlueBoat mesh hull, T3 docking, sensor tiers,
  container image, Usv-Corridor-v0 (docs/CORRIDOR_SPEC.md). ROM interface blocked on Eric/Tim answers.
- Traffic never gives way; TransitPilot has no COLREGs beyond a starboard preference.
- Linear wave theory: no breaking; `check_steepness` warns on steep seas (seastate.py:103).
- No code TODO/FIXME markers found in usv_core, usv_lab or tools (grep, 2026-12-04).

## 10. Architecture notes from the ASV Wave Sim architecture session

Received 2026-12-04 and merged into sections 2, 3, 6 and 7 after checking against the code. Kept here: design
choices and rejected alternatives not stated elsewhere in this file.
- Physics in pure torch: testable without Isaac, one batched model for all worlds, a ROM swaps in as another
  `HullModel`. Cost: the ~16 ms/step of small kernel launches (future: torch.compile / CUDA graphs or a Warp
  rewrite).
- Drawn water: one mesh per world following its boat, heights from the same sea object, written straight into
  Fabric via usdrt, because Fabric is filled from USD only at sim reset (water_visual.py:19-24). Meshes must exist
  before the first `sim.reset`, hence `_init_sim` wraps it; "prestartup" events are refused with replicated scenes.
- Per-world sea queries: `sea.height(xy [W, P, 2], t)`; `VesselGroup` rows read their world's sea through `SeaView`.
- Stateful reward terms (progress) keep previous-step tensors on the env; the session flagged inference-mode vs
  in-place pitfalls there (not found in code comments; not checked).
- Rejected: direct env (manager-based chosen, D1); prestartup events; rendering training worlds (separate viewer).
- Mac 6-DOF sim (`usv_core/tests/sim6dof.py`) is the controller-tuning tool; with the old
  refuel-autopilot settings it gives 3.87 m RMS slot error, exactly Isaac's 3.87 m (~/gz_ws/bug_log.md, 1 Dec).

## 11. Change log

- 2027-01-02: **what scenarios with spray show has changed**: bow spray leaves where splash.py throws it, near the stem and moving aft as the bow goes down (`SprayCfg.plume=None`, now the default, also in `light()`). `plume=(0.22, 0.38)` is the old place, set by eye on one clip: 0.05-0.11 boat lengths further aft on our boat in 5 of 5 hits. Nothing without spray changes; numbers on spray from before this date were taken with the old place.
- 2026-12-31: a hit renews the drops on the camera's glass where it lands (`CameraCfg.renew`, on with `drops`, for `tracked` and `noise`): a sheet of water at once, other drops when it has broken up; amounts and covered share as before. Foam within some 13 m of a camera with a fine picture has holes, streaks and froth (water_fast.py, `CLOSE`); 128 x 96 pictures as before.
- 2026-12-31: Boat files and model import: hull_mesh.py, boatfile.py, usv_lab/boats.py (`with_boat`, `USV_BOAT`, `--boat`), boats/, tools/boat.py, docs/BOATS.md. `HullCfg` shape `mesh`; `TwinThruster` takes any number of screws; `HydroDamping` leaves out the gap between two hulls; `AddedMass` takes two hulls, each for itself, and a cut-off stern of a model; `Windage` takes the areas of the hull's own model. `boat_camera`'s angles are in `looking(down, left)`. Without a boat file every number is as before.
- 2026-12-31: glare, haze and falling rain in the boat's camera. The chain works on light; one last stage makes 0-255 (`FastWater.light`, `develop`, `small`, `sun`, `hazed`; `through_spray(light=, sun=)`). The sun's path is sparks with the light of the old formula on average; glow beside the sun; a meter that closes to 0.78 at most, within 1.5 s, and only for light on sea and sky that neither sky nor foam has; 0.4 % stray light in the lens; drops on the glass show the sun. `air.visibility_km` WORKS (0.05 to 50), `air.rain_mm_h` up to 50, with haze, streaks (usv_core/interference_air.py), rings and a duller sea. White water of spray is painted only where the picture shows sea (`through_spray(sea=)`), no longer on a deck house. A look at the boat's picture before a reset in the same step no longer leaves Isaac's old frame in the first picture after it. scenarios/low_sun.yaml, fog.yaml. Without the sun near the view, haze or rain the picture stays (mean difference under 1 of 255, test); without a scenario nothing changes. The lidar sees neither haze nor rain yet.
- 2026-12-29: perception/boat_view.py (`BoatView`): the boat's camera shows its scenario: fast sea and sky, spray in the air, rain and splash on the glass, with Isaac's sun where the painted one stands. `air.rain_mm_h` (0 to 10), `sky.*` WORK; scenarios/rainy_breeze.yaml; `notes`; a camera and spray of different kinds are refused; `camera_picture`; the sun's path on the painted water fades with the clouds (water_fast.py); white water of spray no longer lies on hatch and bollards; windage.py runs with one boat; scripts/video_boat_view.py; tools/perception/bench_boat_view.py. Without a scenario, or with one without a camera, nothing changes.
- 2026-12-28: tasks/water_fast.py (`FastWater`): sea and sky for camera training, painted into the boats' pictures from the physics' own waves; a light, a sky and a roughness for each boat, drawn at reset. Off: no task calls it. tests/test_water_fast.py, tools/perception/bench_water.py, docs/WATER.md (the three looks and what they cost).
- 2026-12-28: Scenarios: scenario.py, weather.py, windage.py, scenarios/, tools/scenario.py, docs/SCENARIOS.md, `with_scenario`. One file says what world a test runs in; wind, gusts, the sea they raise, current, the push on the boat, spray (lidar) and sensors read it. Off without a scenario. `SprayCloud.step(wind=)` also takes a function of place and time; the fetch law moved from water_look.py to weather.py.
- 2026-12-28: splash.py changes evenly with attitude, depth and speeds. Its fitted corrections used to switch on and off at the edge of the lessons, so that the lower side of a 0.9 m deep hit lost two thirds of its water between 3 and 4 deg of heel; now they fade. Past the hull's slanting sides (`UPRIGHT`) the water a fall alone throws stops growing, against two particle splashes run on to twice the draft. Upright hits under 0.3 m deep: water within 3 % for four in five; heeled and deep hits, and the "planing" hull, move by tens of per cent, so spray (SprayCloud, camera, lidar) is alike, not equal. Cost at 2,048 boats: `beams` x 1.2 (5.2 to 6.2 ms), a whole cloud step under x 1.05 (29 ms).
- 2026-12-28: rain, wind and heading on the camera's glass (interference_camera.py: `rain=`, `CameraCfg.weather`; off by default, old results bit for bit); tools/perception/lens_wetness.py (table by wind, motion and rain; film of a recording), spray_record.py `--turn`, `--sky`, `--width`, bench_camera_spray.py `rain`; docs/PERCEPTION_SPRAY_CAMERA.md, last section. Bow spray passes beside the ASV's camera: only rain wets it for now.
- 2026-12-27: asv.py, asv_mesh.py, tools/make_asv.py: our standard boat, an unmanned vehicle with one hull, drawn on the physics' Wigley hull (within 3 cm up to the deck line). It is the default picture of the ego (`USV_HULL_VISUAL=asv`; `asv_full` in the video scripts; "wigley" and "box" stay). Motion: 29 of 29 result numbers of a 512-boat corridor test the same with either picture (SS4 and SS5 wind seas). Sensors stand in one table, `asv.SENSORS`, and every task mounts them from it, except the lidars of 13 corridor tasks at 0.6 and 1.0 m, kept for their old policies (`asv.OLD_LIDAR_HEIGHTS`); the boat's camera went from 1.40 to 1.55 m above the water. `boat_camera(video=True)`, optional `aft_cam`. SprayCloud given this hull stops spray at the drawn shape: over three rides in SS4 none of 14 million balls lay in the drawn hull, 0.15-0.59 % did with the plain Wigley.
- 2026-12-27: `USV_BOW=raised` floats the ego on the raised bow (0.97 m); default low as before, because old policies' tests move: corridor SS4-L14, 2 seeds x 512 boats, success 37.6 -> 39.5 % in SS4 wind seas (136 boats lost, 155 won: 1.1 standard errors) and 25.7 -> 22.7 % in SS5 (130 lost, 99 won: 2.0). Nothing was trained on it yet.
- 2026-12-27: cost of the drawn ASV at 2,048 boats (RTX 4090, bench.py, water not drawn, nothing else on the card): 37.1 against 37.5 ms a step without cameras; with the 128x96 cameras 217 against 158 ms (+38 %), the full mesh 226. The camera now sees the boat, and that is what costs: with the boat out of the picture the same light boat takes 161 ms, and the old yellow shape takes 224 once the camera looks down on it (31 % of the picture; the ASV's bow is 15 %; at 67 %, 281). Ruled out: triangles (10,000: 216), parts and materials per boat (17 meshes: 223, beside another program), no material 213, one colour for all 204, fully matt 219, hull alone 199.
- 2026-12-27: SprayCloud works for `box` and `wedge` hulls again (their breadth is one number, `outline()` expected a tensor); a wedge's solid side is its V. Tests step every shape HullCfg knows through a slam, with both sources, and compare the solid boat's volume with HullGeometry's.
- 2026-12-26: SprayCloud: a deep plunge throws more and further (`plunge`), a strong wind takes new spray along little by little (`shelter`); `balls()` is worked out once for all sensors. On the boat's camera 23 of 50 ordinary slams hide the 5-12 % of the picture that was aimed for (17 m/s of wind), 23 less, 4 more (two other seeds: 24 and 18 inside). `SprayCfg.light()` hides 1.11 (47 degrees wide) and 0.97 times (90) what the full setting does, 10 of 29 and 6 of 76 pictures over 20 % off; cloud 20-24, camera 17 (47 degrees) and 28 ms (90) at 2,048 boats (docs/PERCEPTION_SPRAY_CAMERA.md).
- 2026-12-26: Spray results of 19-25 Dec (lidar false returns and misses, clip measures, agreement of the sensors) were measured while spray could fly through the boat (38-45 % of the puffs' positions inside the hull): measure again before use.
- 2026-12-26: SprayCloud: the boat is solid for spray (`SprayCfg.solid`, `outline`, `keep_out`, ledger `aboard`), both sources; the beams gather into plumes (`plume`, `gather`, `round`, `lean`, `most`, `before`, `fine`). Camera: spray as bright as the sky, not brighter; `through_spray(sky=)` where the picture's sky is not what lights the scene.
- 2026-12-26: usv_core/splash.py (the splash of a bow from its shape, attitude and speeds) is the default source of SprayCloud (`SprayCfg.source`; "wedge": the older one, whose random draws moved, so its results are alike, not equal); water, height and width by eye. 640 puffs of small even pieces; white water where spray lands (`SprayCfg.foam`); `SprayCfg.light()` for training. interference_camera.py draws specks and streaks in fixed places; `grain`, `SprayView.drawn` and the `generator` argument are gone; camera and lidar agree within about 20 % over a picture, no longer ray by ray. tests/test_splash.py; tools/perception/spray_record.py and spray_draw.py (record the boat's camera once, draw spray on it without Isaac).
- 2026-12-25: SprayCloud: lumps have a thin, torn edge (SprayCfg.ragged; interference.chord, shared by camera and lidar, copied in the Warp kernel), 16 by default; single drops darken what is behind them again, on average the picture loses what the lidar does (SprayView.lost, drawn).
- 2026-12-23: SprayCloud.balls(): every puff is seen as 8 uneven smaller balls inside it (SprayCfg.lumps; 1: as before, the lidar's results bit for bit), by the lidar and the camera alike; the camera's own ragged pattern is gone, so both lose the same light on the same ray.
- 2026-12-20: usv_core/interference_camera.py: spray and lens water in camera pictures (off: nothing calls it); tests/test_interference_camera.py; tools/perception/spray_frames.py (frames of the boat's camera in Isaac around slams), camera_clips.py (the same measures on real clips and on ours), bench_camera_spray.py; docs/PERCEPTION_SPRAY_CAMERA.md (the plan, written first, and the result: 1 of 7 measures matches, 3 say nothing, 3 miss).
- 2026-12-23: tools/team/team.py runs the long test files (sectors.json "split") test by test, side by side; nothing is left out.
- 2026-12-23: planing.py and `HullCfg(shape="planing")` (V bottom, cut-off stern): lift and buoyancy loss of a fast hull after Savitsky, `AddedMassCfg(planing=PlaningCfg())`, off by default, for calm water only; damping.py: skin friction for that hull; assets.py draws it.
- 2026-12-20: tools/team/team.py: time without a connection to the test host no longer counts towards its limit.
- 2026-12-21: SprayCloud: each side of the bow throws by its own closing speed (sway, yaw, roll, water velocity, slant of the water against the hull), truth in `sides`; checked against the exact asymmetric wedge flow (Semenov & Wu, 8 cases): holds to ~20 deg of heel; beyond, the exact flow puts ~99 % of the water on the flat side, the law 50 % (10 % of SS4 slams). Tools: tools/perception/spray_sides.py (split by course and roll, hits not seen); tools/analysis/lidar_spray.py --motion --course.
- 2026-12-19: SeaLidar.scan(..., spray=SprayCloud) (off by default; nothing passes one yet): beams lose targets to the light spray takes, spray returns as source SPRAY, the truth stays in LidarScan.clear / clear_source / light; usv_core/interference_beams.py (torch and Warp); LidarCfg.reflectance / drop_ratio / blind / pulse; tests/test_lidar_spray.py. Tools: tools/analysis/lidar_spray.py (what our bow does to a level lidar, per sea and height; rerun when the boat's motion changes), tools/perception/road_spray.py (against real scans of cars, SemanticSpray++: on held-out drives 2 of the 6 measures of the first plan match, range step between neighbouring echoes and share of spray among beams missing the car, the second matched by chance too and lost once the tool was repaired; misses: share of faint echoes, brightest echoes, clumping, spread along the beam; of two added later, cost matches as chance does and "next" misses after the repair), drop_backscatter.py (Mie lidar ratio of drops), bench_lidar_spray.py.
- 2026-12-19: docs/REALISM.md section 1: what the spray cloud covers and what is still unmeasured.
- 2026-12-19: usv_core/interference.py: SprayCloud, spray from bow slams as a pool of 96 puffs per boat (off: nothing creates one); tests/test_interference.py; tools/perception/spray_strip.py (one slam in five frames, side and front) and bench_spray.py (GPU cost per step).
- 2026-12-19: added_mass.py (`AddedMass`, off by default): the water's inertia, wave making and slams in heave and pitch; `cfg.added_mass` in UsvFloatManagerEnvCfg and TankerCfg; `WaveField.motion`; `HullCfg.a2`, `HullCfg.breadth`, shape "wedge"; tests/test_added_mass.py (tank tests, a CFD wedge drop, Lamb). With it the 6.1 m boat heaves in 1.88 s instead of 1.28 s. Existing hulls and seas are bit-identical while it is off.
- 2026-12-19: LidarCfg.water = "angle" (off by default): returns off water by angle, range and foam share, LidarScan.water keeps the true range; SeaLidar.scan foam= (0-1) / ripple= (0-0.3; numbers outside are refused, per-boat tensors clamped); lidar_warp.hit_cosine; tests/test_lidar_water.py; tools/analysis/lidar_water.py (beams lost to water per sea and lidar height). No task uses it: usv_manager_env does not pass foam yet.
- 2026-12-19: the env passes each sea's foam cover to the lidar when LidarCfg.water="angle" (tasks/water_look.foam_cover; wind held at 17 m/s, so at most 6 %); eval_task.py --lidar_water solid|angle. Default unchanged.
- 2026-12-19: tools/team/team.py sends the tests to another machine when the team folder's test_host.json names one (USV_TESTS_HERE=1 keeps them here); failing tests are named.
- 2026-12-19: hull.py `HullCfg.bow_freeboard` / `bow_rise(x)`: optional raised bow (off by default; 0.97 m for the 6.1 m ego, scaled from a 22 ft workboat's 3'-6"); assets.py draws it; tests/sim6dof.py `Boats(hull=)`.
- 2026-12-19: tasks/water_look.py (wind from Hs and Tp by JONSWAP fetch growth, then material roughness by Cox-Munk and foam threshold by the 1980 whitecap fit; nothing imports it yet) and tests/test_water_look.py.
- 2026-12-19: docs/REALISM.md (six kinds of realism: sources, real data, where we stand, gaps; how much of each source was read).
- 2026-12-19: tools/team/ (team.py orders, gate, verdict, merge; sectors.json file ownership; test_team.py) and docs/TEAM.md; ARCHITECTURE.md merges by union (.gitattributes).
- 2026-12-19: docs/FIDELITY_PLAN.md (realism plan: perception should fail as at sea; stages, finish lines); tools/analysis/water_optics.py (water roughness and whitecap cover of our wind seas vs Cox-Munk / Monahan).
- 2026-12-16: watch_policy.py --water / --stretch (default 6 km graded patch, worlds 7 km apart, as the videos): the boat camera sees sea to the horizon.
- 2026-12-16: watch_policy.py --camera: keeps each boat's camera (the corridor turns it off); V switches the viewport to the followed boat's camera and back.
- 2026-12-16: bench.py --lidar_channels / --lidar_vfov / --lidar_hres (3D lidar cost); queue lidar3d_cost (corridor, 2,048 boats, 1-32 rings); lidar_study.py --seed / --seas for round 2; chain tools/runs/chains/seeds2.sh (3D lidar cost with the viewer paused, then seed-2 trainings with the viewer following them, then tests); lh_report shows every seed per row.
- 2026-12-16: watch_policy.py: any Usv task (log folder from its agent yaml), --checkpoint (fixed policy), corridor channel drawn as markers, videos' water look by default (--plain for the old one).
- 2026-12-12: tools/analysis/lh_report.py (lidar study heatmaps: height x tested sea per seed and mean; trained x tested at the picked height; W&B lidar-height-study).
- 2026-12-12: eval_task takes the run folder's experiment from the task's agent yaml (its fixed table missed the L10/L14 tasks and every 1.0 / 1.4 m test crashed); lidar_study pick needs every height complete, evalq --skip_done, chain resumes at a stage (lidar_study.sh <stage> <T0>).
- 2026-12-11: lidar height study: corridor_cfg._lidar_at(h) and Usv-Corridor[-SS3|-SS4|-Waves]-L10/-L14-v0 (1.0 / 1.4 m; plain tasks 0.6 m; log folders usv_corridor[_<sea>]_l10/_l14); tools/runs/lidar_study.py (round-1/2 queues, runs found by seed in params/agent.yaml, smoke check of the saved lidar height, best height by mean goal rate) + test_lidar_study.py; tools/runs/chains/lidar_study.sh (smoke -> SS3 x 3 heights x 2 seeds -> tests -> pick -> calm/SS4/curriculum at the pick -> tests); video_transit --lidar_height.
- 2026-12-11: mdp/vop.py: a world reset between 2 Hz map rebuilds sees a neutral map (every speed allowed) until the next rebuild, instead of an immediate per-world rebuild (paired trainings fell to ~2 it/s); video_transit.py --task takes any registered Usv task (VOP policies need their own task's 360 inputs); tools/analysis/c3_report.py (Study C + lidar height: heat_sea, heat_elev_policy/sensor, vop, outcomes, tables; W&B c3-corridor); queues c2_pair1/2, c3_eval, c3_videos.
- 2026-12-10: render-only looks, off by default: tasks/sky.py (painted lat-long sky on the dome + aimed sun, water_material: ior 1.33, diffuse from displayColor), water_kernel foam (downward acceleration > 0.35 g, white by 0.45 g, 0.8 s fade), WaterPatches roughness/foam, cfg water_roughness / water_foam / sky; on in video_transit.py and lidar_los.py (--plain for the old look).
- 2026-12-10: corridor lidar at 0.6 m above water (LIDAR_HEIGHT; was 1.4 m: blind to buoys); Study C tasks (mdp/vop.py: safe-speed map input vop_map, penalty vop_reward, wave-aware margin; Usv-Corridor-VOP-Rew/In/Both-v0, -Waves-VOP-Both/Wave-v0, -Waves-L10-v0); SafeSpeedPilot margin=; eval --lidar_height / --vop_wave_k; tests test_vop.py, test_corridor_consistency.py (sensor/collision/map/layout audit); tools/analysis/lidar_misses.py, drift_wind.py; scripts/lidar_los.py.
- 2026-12-10: eval_task: speed-weighted success (t_ref 45 s) and per-boat outcomes/times; tools/analysis/headline_metrics.py (breaking point per factor, safe-and-fast score; W&B headline-corridor).
- 2026-12-09: wave corridor tasks (Usv-Corridor-Waves-v0: mdp.corridor_sea_levels 2->5 in wind seas; Usv-Corridor-SS3/SS4-v0) + agent yamls; traffic mutual check (CorridorTrafficCfg.mutual_*: no two traffic hulls meet within the episode); PLACE_ROWS; eval metrics (collision type and place, roll/pitch, thrust effort/jerk, lidar on water, Wilson CI), --run_index; video latest:<exp>[:k]; runq free-GPU guard; tools/analysis/reward_check_waves.py; queues waves_train, waves_eval, sweep2, vischeck.
- 2026-12-09: runq: MAX_ENVS per job (2,048), MAX_TOTAL_ENVS across running jobs (4,096; Jiadong 9 Dec).
- 2026-12-09: runq --slots N: jobs of a queue side by side (in order; all running jobs' worlds together within MAX_ENVS); queue sweep1b (rest of sweep1, 4 slots).
- 2026-12-09: eval_task.py --wind / --width / --traffic / --tag, mean speed and boats placed in results; graded water patch (water_visual stretch, cfg.water_stretch) and video defaults to the horizon (6 km, 600 x 600, worlds 7 km apart); tools/analysis/sweep_report.py (failure curves, W&B); queue sweep1.
- 2026-12-09: wind seas: SeaCfg.wind_steepness, sea_state(code, period="wind") (Tp from Hs at ECKV steepness, 48 waves to 5 x omega_p), tests vs the extension's ECKV; tools/analysis/sea_motion.py; profile_sensing.py --wind; video_transit.py --wind; queue part1_waves.
- 2026-12-09: video_transit.py --period / --band / --waves (sea shape for videos); queue corridor_video_chop.
- 2026-12-08: video_transit.py --spacing / --water / --busy, prints each world's total turning; corridor_video1 records 12 worlds (normal + busy).
- 2026-12-08: video_transit.py --task (Usv-Corridor-v0: channel shapes drawn as markers); queue corridor_video1 (videos of corridor seed 1, then seed 2).
- 2026-12-08: guard.LIMIT (|x| > 1e6 counts as bad); not_finite also ends worlds > 100 km out or > 100 m/s; corridor PPO max_lr 1e-3.
- 2026-12-08: place_corridor_traffic works PLACE_CHUNK (256) worlds at a time (a 2,048-world reset peaked at 15 GB of GPU memory; now 1.5 GB).
- 2026-12-08: place_corridor_traffic checks every (slot, try) draw in one look-ahead rollout (reset 841 -> 55 ms on the lab GPU); same placement rules.
- 2026-12-08: corridor hardening (intrusions, overtakers, path clearance, per-world shares); Usv-Corridor-v0 collision cost -100 (CorridorRewardsCfg), 8-column CORRIDOR_LEVELS; tools/analysis/plot_corridor.py.
- 2026-12-08: Usv-Corridor-v0 (tasks/corridor_cfg.py, mdp/corridor.py: place_corridor, corridor_levels, lidar_stack, previous_action, nearest_clutter, channel_pose); env: corridor object table, env.lidar_stack, corridor skips T2's encounter planner; tests/test_corridor_task.py.
- 2026-12-08: lidar 2D/2.5D mode (LidarCfg.level: heading-only rays), per-return source tags, noise/dropouts, sectors(); tests/test_lidar_2d.py.
- 2026-12-08: usv_core/corridor.py (channel builder, lane traffic, fair placement); WorldObjects.set_rows; Traffic.set_waypoints_rows; runq lock + --wait.
- 2026-12-05: lidar_warp.py (Warp wave search, LidarCfg.backend); world.ray_ranges tests only present kinds; check_lidar_warp.py.
- 2026-12-05: tools/analysis/encounter_fairness.py (+ summaries): 5.3 % of T2 full-task scenes unwinnable (overtaking).
- 2026-12-05: Usv-Transit-Critic-v0 (T2 v5, privileged critic); mdp.time_left / traffic_level_obs / sea_hs; usv_lab/scripts/profile_sensing.py (GPU timing of lidar and labels); viewer stopped on the lab.
- 2026-12-05: usv_core/safe_speed.py (safe-speed labels) + tests/test_safe_speed.py.
- 2026-12-05: usv_lab/scripts/video_transit.py (T2 videos).
- 2026-12-04: tools/analysis/drift_vs_velocity.py + drift summary; corridor spec draft (docs/CORRIDOR_SPEC.md).
- 2026-12-04: created (85532f7); merged the architecture session's notes (section 10).
