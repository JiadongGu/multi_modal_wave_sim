# Scenarios

**See one run** (computer with an NVIDIA card and Isaac Lab, from the `IsaacLab` folder, this repository beside it):

    PYTHONPATH=../multi_modal_wave_sim/usv_core:../multi_modal_wave_sim/usv_lab ./isaaclab.sh -p ../multi_modal_wave_sim/usv_lab/scripts/eval_task.py --task Usv-Float-v0 --policy zero --scenario coastal_breeze --no_camera

It puts 64 boats with their engines off into a coastal breeze and prints how fast and which way wind and waves carry them.

**Only look** (any computer, from this folder):

    python tools/scenario.py show coastal_breeze

A scenario is one short file that says what world the boat is tested in: how much wind, which waves, what the boat carries.
With a scenario, the simulator takes everything about the weather from that file and from nowhere else.

## Run

- Another scenario: `--scenario calm`, or a file of your own: `--scenario my_scenario.yaml`. All ready-made ones: `python tools/scenario.py list`.
- A trained driver ("policy") instead of engines off: name its task and its training folder, for example
  `--task Usv-Corridor-SS3-v0 --policy trained --run <folder>`.
- More boats: `--num_envs 512`. A `--seed` on the command line wins over the one in the file.
- `--no_camera` leaves the boats' cameras out. This test does not look through them, and 64 of them at video size are too much for a card.
- Isaac Lab is the simulator this project is built on, `isaaclab.sh` its starter. The folders in the command are where the two projects lie.

## The ready-made ones

<!-- ready: written by tools/scenario.py refresh -->
| Name | What it is for | What it adds up to |
|---|---|---|
| `calm` | Flat water, no wind, nothing in the air: to see what the boat does by itself. | Flat water. |
| `coastal_breeze` | A working day near the coast: strong breeze from ahead and to the right, short steep waves. | Wind 12.0 m/s (23 knots), from 45 degrees; 8.8 m/s at the boat's side. Waves 0.87 m high, 3.8 s apart: sea state 3. |
| `fog` | Thick fog in a light wind: 200 m of sight, no horizon, and boats and quays that come out of the grey. | Wind 4.0 m/s (8 knots), from 60 degrees; 2.9 m/s at the boat's side. Waves 0.29 m high, 2.6 s apart: sea state 2. One can see 0.2 km. |
| `low_sun` | A low sun ahead over a breeze: the path of light on the water blinds the camera until the boat turns away. | Wind 9.0 m/s (17 knots), from 30 degrees; 6.6 m/s at the boat's side. Waves 0.65 m high, 3.4 s apart: sea state 3. |
| `rainy_breeze` | The coastal breeze in heavy rain under cloud: for a camera with a wet lens. | Wind 12.0 m/s (23 knots), from 45 degrees; 8.8 m/s at the boat's side. Waves 0.87 m high, 3.8 s apart: sea state 3. Rain 8 mm/h, 90 % of the sky under cloud. |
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

    wind speed, fetch  ->  height and length of the waves  ->  how the boat moves, where its bow hits  ->  spray  ->  what lidar and camera see
    wind speed, gusts  ->  push on the boat  ->  drift, heading
    wind speed, gusts  ->  where the spray flies, how hard the rain hits the camera's glass
    clouds, sun  ->  light on sea, sky, boats and buoys in the camera's picture  ->  glare: the sun's path on the water, bright drops on the glass
    visibility, rain  ->  haze: what is far away turns grey, the sun and its glare fade

- **Wind comes first.** "Fetch" is the open water the wind has crossed. 12 m/s over 20 km makes waves of about 0.9 m; over 200 km, 2.7 m.
- **Two settings cannot contradict each other.** Waves of 3 m under a light breeze are refused, unless you say `swell: yes`: old waves that came
  from far away.
- **A gust is a place, not a moment.** It travels with the wind and reaches bow, spray and stern one after the other.
- **The wind slows down near the water.** At the boat's side it is about three quarters of the speed in the file, which counts at 10 m.
- **The boat's camera shows the file's world**: its sea and sky, the sun, haze, falling rain, spray, water on the glass (`env.boat_view.rgb`;
  without spray and water on the glass: `clean`; how much each took from every pixel: `haze`, `drops`, `lost`, `wet`). Rain on the glass depends on the way the boat points: wind and rain from ahead wet it, from
  behind they leave it dry. `python usv_lab/scripts/video_boat_view.py --scenario rainy_breeze --circle` makes a film of it (run it as the test at the top).
- **Glare depends on where the boat points.** A sun under about 35 degrees ahead lays a path of sparks on the water, narrow when it is calm, wide in wind,
  and turns the drops on a wet lens near it white; turned 75 degrees away, all of it is gone (`low_sun`). A wet lens needs rain, and rain needs clouds: a
  sun shower is `rain_mm_h: 3` under `clouds_share: 0.5`.
- **The lidar sees neither haze nor rain yet.** In fog it still measures as in clear air, which a real one does not.
- **Harbour walls, piles and buoys of the corridor tasks are not in the picture**: they exist for lidar and collisions only. Boats are.
- **PLANNED means: not simulated yet.** A file that sets such a setting to anything but its default is refused. So if a run started, everything
  its file says was really there, except what `check` notes.

## Every setting

"Pair" means it also takes `[low, high]`.

<!-- settings: written by tools/scenario.py refresh -->
### wind: comes first: waves, gusts and flying spray follow from it

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `speed_ms` | 0 to 35 m/s; pair | 0 | Mean wind 10 m above the water (12 = 23 knots). 8 is a fresh day, 14 rough for a small boat, 20 a gale, 27 a storm. | waves, gusts, push on the boat, spray, wind sensor | WORKS |
| `from_deg` | -180 to 180 degrees; pair | 0 | Where it comes from: 0 ahead, 90 right, 180 behind, -90 left. Counted from the way the boat points at the start. | waves, push on the boat, spray, wind sensor | WORKS |
| `gust_share` | 0 to 0.3; pair | 0.12 | How gusty: 0 steady, 0.12 open sea, 0.2 rough coast. It is the usual swing around the mean, as a share of it: at 0.12 gusts reach about 1.3 times the mean. | push on the boat, spray, wind sensor | WORKS |

### sea: the waves; left alone, the ones this wind raises

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `fetch_km` | 2 to 1000 km; pair | 20 | Open water the wind has crossed: 5-50 at a coast, 100+ at sea. More of it makes higher and longer waves. If height_m is a number, that number only has to fit it. | waves | WORKS |
| `height_m` | 0 to 6 m or from_wind; pair | from_wind | Height of the larger waves; from_wind: worked out. From the bottom to the top, the mean of the highest third ("significant height"). A number has to fit the wind within a factor of 1.5. | waves | WORKS |
| `period_s` | 1 to 20 s or from_wind; pair | from_wind | Time between two larger waves; from_wind: worked out. A number needs a number for height_m too. | waves | WORKS |
| `from_deg` | -180 to 180 degrees or with_wind; pair | with_wind | Where the waves come from; with_wind: as the wind. Counted like the wind. | waves | WORKS |
| `swell` | yes or no | no | Yes: old waves from far away, whatever the wind. They need numbers for height_m and period_s. | waves | WORKS |

### water: the water as a whole

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `current_ms` | 0 to 3 m/s; pair | 0 | Steady current that carries boat and waves along. Scripted traffic boats ignore it. | forces of the water, waves, spray | WORKS |
| `current_to_deg` | -180 to 180 degrees; pair | 0 | Where the current goes TO: 0 ahead, 90 right. The wind says where it comes from, a current where it goes: that is how sailors say it. | forces of the water, waves, spray | WORKS |

### air: what is in the air

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `rain_mm_h` | 0 to 50 mm/h; pair | 0 | Rain: 2 light, 10 heavy, 50 a cloudburst. Drops on the glass, streaks in the air, a dull sea, and haze: one sees about 7 km at 5, 4 km at 10, 1.3 km at 50. The lidar does not know of it yet. | the boat's camera | WORKS |
| `visibility_km` | 0.05 to 50 km; pair | 50 | How far one can see; under 1 is fog. A thing at this distance has 2 % of its contrast left. Rain takes its own share on top. The lidar does not know of it yet. | the boat's camera | WORKS |

### sky: the light

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `clouds_share` | 0 to 1; pair | 0 | Share of the sky under cloud, 0 to 1. With a pair, each world has its own sky; boats, buoys and quays are lit as under the middle of the pair. | the boat's camera | WORKS |
| `sun_height_deg` | 0 to 90 degrees; pair | 30 | Height of the sun, one for all worlds: 0 horizon, 90 overhead. A pair is one draw for the whole run. | the boat's camera | WORKS |
| `sun_from_deg` | -180 to 180 degrees; pair | 0 | Where the sun stands, one for all worlds, counted like the wind. A pair is one draw for the whole run. | the boat's camera | WORKS |

### boat: our standard boat, 6 m long, and what it carries

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `raised_bow` | yes or no | no | Yes: high bow, as drawn; no: the old low one. Every policy up to December 2026 was trained with the low one. | forces of the water, spray | WORKS |
| `camera` | off, training, video | off | Off, training (small pictures) or video (1280 x 720). It shows this scenario's sea, sky, sun, haze, rain and spray. video is for at most 16 boats. | the boat's camera | WORKS |
| `lidar` | yes or no | yes | Laser scanner that measures distances. | the boat's lidar | WORKS |
| `wind_sensor` | yes or no | no | Yes: the policy also gets the wind the boat feels. Two more numbers in what it sees, so a policy trained without them cannot run with it. | what the policy sees | WORKS |

### spray: what flies when the bow hits a wave

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `detail` | off, training, video | off | Water thrown up by the bow: off, training or video. training has fewer, larger puffs, video the full detail. Beside a camera it is off or the same word as boat.camera. | lidar, camera | WORKS |

### run: the test itself

| Setting | Allowed | Left out | What it means | What reads it | State |
|---|---|---|---|---|---|
| `length_s` | 1 to 3600 s or task | task | Length of one run; task: as long as the task takes. | end of a run | WORKS |
| `seed` | 0 to 2147483647 | 0 | Same number, same wind and waves again. | wind, waves, spray, task | WORKS |
| `weather_changes` | yes or no | no | Yes: wind and waves change during a run. | wind, waves | PLANNED |
<!-- end settings -->

## For agents and programs

`python tools/scenario.py schema` prints this table as JSON Schema. `check` exits with 0 when a file is fine, else with 1 and one line
for each problem. In Python: `usv_core.scenario.load(name_or_file)` gives a frozen `Scenario` (`s.wind.speed_ms`), and
`usv_core.weather.Weather(s, num_worlds)` its wind and waves, without Isaac.

To add a setting: one row in `TABLE` (`usv_core/usv_core/scenario.py`), the code that reads it, `python tools/scenario.py refresh`. The
comments in the files, this page and the checks follow from the row.
