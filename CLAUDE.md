# multi_modal_wave_sim (usv-core)

Wave simulation and USV RL benchmark on Isaac Lab 3.0. Structure and functionality: ARCHITECTURE.md. Plan: PLAN.md.

## Stack
- Python, PyTorch (usv_core physics, Mac-testable), Isaac Lab 3.0 manager-based envs (usv_lab), skrl PPO.

## Commands
- Test (Mac): `PYTHONPATH=usv_core python3 -m pytest usv_core/tests usv_lab/tests tools/runs tools/lab tools/dashboard tools/team -q`
  (slow: one file alone takes ~12-22 min; `team.py gate N` runs only the sector's files, in parallel)
- Train/eval (lab only): queues in `tools/runs/queues/*.json`, run with
  `USV_AVOID_CPUS=10,11 python3 tools/runs/runq.py run <queue>` in tmux (docs/LAB_PROTOCOL.md).
- W&B mirror (Mac): `~/.venvs/wandb/bin/python tools/wandb_sync.py --recent 12 --watch 300`

## Scenarios
One short file says what world a test runs in: wind, waves, current, rain, clouds and sun, what the boat carries, spray. The boat's camera
shows that world (`env.boat_view`). Ready-made ones are in
`scenarios/`; docs/SCENARIOS.md says how to run, write and check one. `python tools/scenario.py list | show NAME |
check FILE | explain SETTING | schema` works on any computer. A setting marked PLANNED is not simulated yet, and a file that uses it is refused.
New weather setting: a row in `TABLE` (usv_core/usv_core/scenario.py), the code that reads it, `python tools/scenario.py refresh`.

## Boats
`boats/NAME.yaml` says what boat the tasks run with: 3D model, weight, propellers, sensors; docs/BOATS.md says how to import one.
`python tools/boat.py list | show NAME | check NAME`. In a task: `--boat NAME`, `USV_BOAT=NAME`, or `with_boat(cfg, NAME)` (usv_lab/usv_lab/boats.py).
New boat setting: a row in `TABLE` (usv_core/usv_core/boatfile.py), the code that reads it, `python tools/boat.py refresh`.

## Context files
- ARCHITECTURE.md: living map of structure, functionality, conventions. Read before changing code.
- PROGRESS.md: current state. Read first when resuming.
- DECISIONS.md: settled choices. Don't revisit unless asked.
- PLAN.md, docs/HARNESS_PLAN.md: ordered work and result tables. docs/FIDELITY_PLAN.md: the current focus.

## Rules
- Work goes through sectors and orders: docs/TEAM.md. One owner per file: tools/team/sectors.json.
- This repo is public: no names, addresses, account names or private plans in anything new.
- Keep ARCHITECTURE.md living: any change to structure, public classes/functions, task configs, observation or
  reward terms, run tooling or conventions updates the matching section in the same commit, plus a dated line in its
  change log.
- Check reward incentives on the Mac with scripted episodes (good > slow > wait > crash) before any GPU training.
- Lab: pull-only clones, never push from it; 2,048-world cap; sudo and persistent config are Jiadong's.
