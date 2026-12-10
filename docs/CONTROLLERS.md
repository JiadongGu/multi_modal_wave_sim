# Controllers in the corridor benchmark

Four "drivers" sail the same boat through the same harbour corridor, and we compare how often each reaches the goal,
how often it hits something and how fast it is. They differ mainly in **what they are allowed to know** and **how
they decide**. All four send the same two commands every 1/30 s: *surge* (how hard to push forward) and *turn*
(how hard to steer), which the boat's two thrusters turn into force.

| | What it knows | How it decides | What it is for |
|---|---|---|---|
| **PPO (lidar only)** | Only what a real boat could sense: its own motion, where the goal is, and its last 5 lidar sweeps (40 directions, up to 60 m, with noise and missing returns) | A neural network trained by trial and error: ~77,000 control steps in each of 2,048 corridors run at once | The thing we are testing: can a learned policy navigate from realistic sensing? |
| **SafeSpeedPilot** | Everything, exactly: every wall, obstacle and traffic boat (shape, position, speed) | Each 0.5 s, works out every (direction, speed) that hits nothing for 15 s, then picks the safe one closest to "straight at the goal at 3 m/s" | The strong reference (the paper compares against ORCA, the same family). The bar a learned policy has to reach |
| **TransitPilot** | Exact obstacle shapes and every traffic boat's position and speed | Each step, tries 22 options (11 headings around the goal x cruise or slow) and picks the one with the safest predicted passing distance, plus small penalties for detours, slowing and turning to port | A simpler classical baseline (our T2 reference): good controllers should beat it |
| **Do nothing** | Nothing | Sends zero commands; the boat just drifts | The floor: proves the task cannot be passed by luck |

Neither scripted controller knows where traffic boats *intend* to go: both assume each boat holds its current course
and speed. That is why ferries turning back cause most of their collisions.

## Each one in a little more detail

**PPO (proximal policy optimisation, lidar only).** A small neural network (two layers of 256 and 128 neurons)
maps 216 numbers to the two commands: 200 from the lidar (5 sweeps x 40 directions, as distance / 60 m), 3 for the
goal (distance and direction), and 13 for the boat's own motion, tilt, thruster state and previous command. During
training a second network (the critic) is allowed to see the exact obstacles, traffic, channel position and wave
height to judge how good each moment was; only the first network drives. Rewards: progress towards the goal, a small
cost per second, a cost for coming within 3 m of anything, +10 on arrival, -100 for a collision. Training starts
with the goal 40 m away and moves it out (80, 120, 160, 185 m) as each world succeeds. Code: `tasks/corridor_cfg.py`,
`tasks/agents/skrl_corridor_ppo.yaml`.

**SafeSpeedPilot (velocity obstacles).** The "safe speeds" are a grid of 72 directions x 13 speeds (0 to 3.6 m/s).
A cell is safe if sailing that velocity (with the boat's real acceleration limit) keeps a 1 m margin from every wall,
obstacle and traffic hull for the next 15 s. It chooses the safe cell nearest the preferred velocity, with a small
cost for turning away from its current heading; if nothing is safe it slows to a stop. An autopilot (a PI speed
loop and a heading controller) then holds that heading and speed. The same safe-speed grid is what VOP-Nav feeds its
policy. Code: `usv_core/safe_pilot.py`, `usv_core/safe_speed.py`.

**TransitPilot (candidate scoring).** For each of its 22 candidate velocities it predicts the closest approach to
every obstacle (points along the path, exact shapes) and every traffic boat (holding course) and how far inside a
4 m margin it would get within 30 s, sooner counting more. It adds costs for leaving the goal bearing, choosing the slow speed,
turning to port (ties go to starboard, as the rules of the road say) and changing its mind, then sails the cheapest.
The same autopilot holds the choice. Code: `usv_core/autopilot.py` (`TransitPilot`).

**Do nothing.** Zero commands. In the corridor it never reaches the goal (0 %), almost always timing out.

## How they are compared

`usv_lab/scripts/eval_task.py` runs one controller on 64-128 boats in fixed scenes (same random seed, so every
controller faces the same corridors, traffic and waves), one episode each, and reports: reached the goal, collided,
timed out, time to goal, mean speed, smallest clearance to obstacles, closest approach to traffic and path
efficiency (straight-line distance / distance sailed). A sweep changes one condition at a time (sea state, channel
width, number of traffic boats) to find where each controller starts to fail (`tools/analysis/sweep_report.py`).

## Results so far (full corridor task, sea state 2 as trained, 64 boats)

| Controller | Reached goal | Collided | Time to goal |
|---|---|---|---|
| SafeSpeedPilot | 80 % | 19 % | 62 s |
| PPO seed 1 | 73 % | 27 % | 45 s |
| PPO seed 2 | 69 % | 31 % | 52 s |
| TransitPilot | 61 % | 34 % | |
| Do nothing | 0 % | 5 % (95 % time-outs) | |
