# Scenarios

A scenario is one short file that says what world the boat is tested in: how much wind, which waves, what the boat carries.
The simulator reads everything about the weather from that file and from nowhere else.

## Run one

Look first (any computer, no graphics card):

    python tools/scenario.py list
    python tools/scenario.py show coastal_breeze

Then run it. This needs a computer with an NVIDIA card and Isaac Lab, the simulator this project is built on. `./isaaclab.sh` lies in
Isaac Lab's folder, `<repo>` is this one:

    ./isaaclab.sh -p <repo>/usv_lab/scripts/eval_task.py --task Usv-Float-v0 --policy zero --scenario coastal_breeze --headless

That puts 64 boats in the wind with their engines off and prints how fast and which way they drift. To test a trained driver ("policy")
instead, name its task and its training folder: `--task Usv-Corridor-SS3-v0 --policy trained --run <folder>`. A `--seed` on the command line
wins over the one in the file.

## The ready-made ones

<!-- ready: written by tools/scenario.py refresh -->
| Name | What it is for | What it adds up to |
|---|---|---|
| `calm` | Flat water, no wind, nothing in the air: to see what the boat does by itself. | Flat water. |
| `coastal_breeze` | A working day near the coast: strong breeze from ahead and to the right, short steep waves. | Wind 12.0 m/s (23 knots), from 45 degrees; 8.8 m/s at the boat's side. Waves 0.87 m high, 3.8 s apart: sea state 3. |
| `training_mix` | An example for training: each world draws its own wind, side, gusts and fetch from the pairs. | Wind 0.0 to 14.0 m/s (0 to 27 knots), from [-180, 180] degrees; 0.0 to 10.2 m/s at the boat's side. Waves 0.00 to 1.60 m high, 0.0 to 5.4 s apart: sea state 0 to 4. |
<!-- end ready -->

## Write your own

1. Copy one: `cp scenarios/calm.yaml my_scenario.yaml`.
2. Change what you care about and delete the rest. **What you leave out takes the value in the column "Left out" below.** A wind of 8 m/s and
   nothing else is a complete scenario:

       wind:
         speed_ms: 8

3. Check it: `python tools/scenario.py check my_scenario.yaml`. It says what is wrong, where, and the nearest thing that is right.
4. Run it: `--scenario my_scenario.yaml`. Put it in `scenarios/` to call it by its name.

**One value or two.** `speed_ms: 8` gives every world 8 m/s. `speed_ms: [0, 14]` lets every world draw its own, again at each new start:
that is for training.

**Angles** count like a clock around the boat as it points at the start: 0 ahead, 90 to the right, 180 behind, -90 to the left.

## What depends on what

    wind speed, fetch  ->  height and length of the waves  ->  how the boat moves, where its bow hits  ->  spray  ->  what the lidar sees
    wind speed, gusts  ->  push on the boat  ->  drift, heading
    wind speed, gusts  ->  where the spray flies

- **Wind comes first.** "Fetch" is the open water the wind has crossed. 12 m/s over 20 km makes waves of about 0.9 m; over 200 km, 2.7 m.
- **Two settings cannot contradict each other.** Waves of 3 m under a light breeze are refused, unless you say `swell: yes`: old waves that came
  from far away.
- **A gust is a place, not a moment.** It travels with the wind and reaches bow, spray and stern one after the other.
- **The wind slows down near the water.** At the boat's side it is about three quarters of the speed in the file, which counts at 10 m.
- **PLANNED means: not simulated yet.** A file that sets such a setting to anything but its default is refused. So if a run started, everything
  its file says was really there.

## Every setting

"Pair" means it also takes `[low, high]`.

<!-- settings: written by tools/scenario.py refresh -->
### wind

Wind. It comes first: the waves, the gusts and the drift of the spray follow from it.

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `speed_ms` | 0 to 25 m/s; pair | 0 | Mean wind, 10 m above the water. Times 1.94 gives knots. | waves, gusts, push on the boat, spray, wind sensor | WORKS |
| `from_deg` | -180 to 180 degrees; pair | 0 | Where it comes from: 0 ahead, 90 right, 180 behind, -90 left, as the boat points at the start. | waves, push on the boat, spray, wind sensor | WORKS |
| `gust_share` | 0 to 0.3 share of the wind; pair | 0.12 | How gusty: 0 is steady, 0.12 open sea, 0.2 rough coast. At 0.12 gusts reach about 1.3 times the mean. | push on the boat, spray, wind sensor | WORKS |

### sea

Waves. Left alone, they are the ones this wind raises.

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `fetch_km` | 2 to 1000 km; pair | 20 | Open water the wind has crossed to get here: 5 to 50 at a coast, over 100 at sea. More makes higher, longer waves. | waves | WORKS |
| `height_m` | 0 to 6 m or from_wind; pair | from_wind | Height of the larger waves, bottom to top. from_wind: worked out from wind and fetch. | waves | WORKS |
| `period_s` | 1 to 20 s or from_wind; pair | from_wind | Time between two of the larger waves. from_wind: worked out. | waves | WORKS |
| `from_deg` | -180 to 180 degrees or with_wind; pair | with_wind | Where the waves come from, counted like the wind. with_wind: from the same side. | waves | WORKS |
| `swell` | yes or no | no | yes: old waves from far away. They need not fit the wind, so give height_m and period_s. | waves | WORKS |

### water

The water as a whole.

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `current_ms` | 0 to 3 m/s; pair | 0 | Speed of a steady current that carries boat and waves along. | forces of the water, waves, spray | WORKS |
| `current_to_deg` | -180 to 180 degrees; pair | 0 | Where the current goes to (the wind says where it comes from): 0 ahead, 90 right. | forces of the water, waves, spray | WORKS |

### air

What is in the air. Not simulated yet.

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `rain_mm_h` | 0 to 100 mm/h; pair | 0 | Rain in an hour: 2 is light, 10 heavy, 50 a cloudburst. | camera, lidar, sky | PLANNED |
| `visibility_km` | 0.05 to 50 km; pair | 50 | How far one can see. Under 1 is fog. | camera, lidar, sky | PLANNED |

### sky

Light. Not simulated yet.

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `clouds_share` | 0 to 1 share of the sky; pair | 0 | Share of the sky under cloud. | light, camera | PLANNED |
| `sun_height_deg` | 0 to 90 degrees; pair | 30 | How high the sun stands: 0 at the horizon, 90 overhead. | light, camera, glare | PLANNED |
| `sun_from_deg` | -180 to 180 degrees; pair | 0 | Where the sun stands, counted like the wind. | light, camera, glare | PLANNED |

### boat

Our standard boat, 6 m long, and what it carries.

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `raised_bow` | yes or no | no | yes: the high bow, as drawn. no: the low one all policies up to December 2026 were trained with. | forces of the water, spray | WORKS |
| `camera` | off, training, video | off | training: small pictures. video: 1280 x 720 and wide. | the boat's camera | WORKS |
| `lidar` | yes or no | yes | Laser scanner that measures distances. | the boat's lidar | WORKS |
| `wind_sensor` | yes or no | no | yes: two more numbers for the policy, the wind as the boat feels it. Policies trained without them cannot run then. | what the policy sees | WORKS |

### spray

Water thrown up when the bow hits a wave.

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `detail` | off, training, video | off | training: fewer, larger puffs. video: full detail, slower. The lidar sees them; camera pictures do not yet. | lidar | WORKS |

### run

The test itself.

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `length_s` | 1 to 3600 s or task | task | How long one run lasts. task: as long as the task always takes. | end of a run | WORKS |
| `seed` | 0 to 2147483647 | 0 | Start of all random draws. The same number gives the same wind and waves again. | wind, waves, spray, task | WORKS |
| `weather_changes` | yes or no | no | yes: wind and waves change during a run. | wind, waves | PLANNED |
<!-- end settings -->

## For agents and programs

`python tools/scenario.py schema` prints this table as JSON Schema. `check` exits with 0 when a file is fine, else with 1 and one line
for each problem. In Python: `usv_core.scenario.load(name_or_file)` gives a frozen `Scenario` (`s.wind.speed_ms`), and
`usv_core.weather.Weather(s, num_worlds)` its wind and waves, without Isaac.

To add a setting: one row in `TABLE` (`usv_core/usv_core/scenario.py`), the code that reads it, `python tools/scenario.py refresh`. The
comments in the files, this page and the checks follow from the row.
