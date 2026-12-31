# multi_modal_wave_sim

A simulator for many small boats in waves at once, on one graphics card, and tasks to train and test their drivers. The physics
(`usv_core`) is plain PyTorch; the scenes, sensors and training (`usv_lab`) run on NVIDIA Isaac Lab 3.0.

**Scenarios.** One short file says what world a test runs in: wind, waves, current, rain, clouds and sun, what the boat carries, spray. The boat's camera
shows that world (`env.boat_view`). Ready-made ones are in
`scenarios/`; [docs/SCENARIOS.md](docs/SCENARIOS.md) says how to run, write and check one. `python tools/scenario.py list | show NAME |
check FILE | explain SETTING | schema` works on any computer. A setting marked PLANNED is not simulated yet, and a file that uses it is refused.

**Boats.** One short file says what boat the tasks run with. [docs/BOATS.md](docs/BOATS.md) says how to import your own from a 3D model (OBJ, STL,
USD) in ten minutes, what can go wrong and what to trust. `python tools/boat.py list | show NAME | check NAME` works on any computer.

How it is built: [ARCHITECTURE.md](ARCHITECTURE.md). How changes are made: [docs/TEAM.md](docs/TEAM.md).
