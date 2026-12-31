# Boats

The tasks run with our standard boat, a 6 m unmanned surface vehicle, unless a boat file names another. A boat file is short: the
3D model, the weight, where the propellers push and where the sensors sit. How the boat floats is worked out from the model.

## Import a boat in ten minutes

1. **Save the model** as OBJ or STL (USD works too, where Isaac's Python is) and put it into `boats/`. It has to be the whole hull, with its bottom.
   Small holes, separate parts and an open cockpit are fine. A house, mast or railings may be on it.
2. **Write `boats/my_boat.yaml`.** This is enough to start:

   ```yaml
   about: "My boat"
   model:
     file: my_boat.obj
     unit: mm            # m, cm, mm, inch or foot
     ahead: x            # which axis of the model points ahead
     up: z               # and which points up
   weight:
     mass_kg: 900        # ready to go
     centre: [-0.3, 0, 0.5]
   propellers:
     at: [[-2.4, 0.5, 0.1], [-2.4, -0.5, 0.1]]
     push_n: 400
   sensors:
     camera: [1.0, 0, 1.6]
     lidar: [0, 0, 1.9]
     imu: [0, 0, 0.8]
   ```

   Every place is `[ahead, left, up]` in metres: ahead of the middle of the hull's length, left of its middle line, over its lowest point. One can
   measure that on the boat with a tape.
3. **Check it.** `python tools/boat.py check my_boat` needs neither Isaac nor a graphics card. It says whether the boat floats, how deep and how level,
   whether it comes back from 10 and 30 degrees, how fast it swings and drives, and how far to trust each number. Exit code 0: fine, 1: not.
   `python tools/boat.py show my_boat` prints the file with everything you left out and what it means.
4. **Run it** in any task:

   ```
   ./isaaclab.sh -p usv_lab/scripts/smoke.py --task Usv-Float-v0 --boat my_boat
   USV_BOAT=my_boat ./isaaclab.sh -p <any script, training too>
   ```

   `--boat` is in smoke.py, view.py, snapshot.py, watch_policy.py and eval_task.py. In code: `cfg = with_boat(cfg, "my_boat")` from `usv_lab.boats`.

A scenario (docs/SCENARIOS.md) works with any boat, as long as it has `spray: detail: off`. Its `raised_bow` is about our ASV only.

`boats/asv.yaml` is our standard boat, to compare with. `boats/catamaran.yaml` is an imported one: 5 m, two hulls, made by `boats/make_catamaran.py`.

## What can go wrong

| It says | What to do |
|---|---|
| "in this unit the boat is 6100 m long" | Another `unit`; it names those that fit |
| "wider than long", "lies on its side" | Another axis for `ahead` or `up` |
| "the bottom is not closed" | Close the hole (Blender: 3D-Print Toolbox, Make Manifold). Or model a simple closed hull and name it in `model.floats_on`: it floats, the other is drawn |
| "it sinks", "hardly touches the water" | The mass, or the unit |
| "does not lie level", "falls over" | `weight.centre`. If you left it at `from_model`, it is the middle of the volume, which is mostly too high |
| "propellers are over the water" | Their third number: it counts from the lowest point of the hull, not from the water |

Nobody can see from a model which end is the bow or whether it is upside down. Look at the numbers and at a picture (`snapshot.py --boat my_boat`).

## What to trust

- **Good:** draft, trim, how it rights itself up to about 30 degrees. They come from the shape and the weight. Our ASV, imported from its own
  mesh, has the draft, volume and stiffness of its formula within 1 %, and its motion over 60 s in sea state 3 within about 3 % (up to 3.2 % with other seeds).
  Imported as it is drawn, with its higher deck, it differs more: it
  rights itself 21 % more strongly at 30 degrees, of which about 12 % is real (its higher sides) and the rest comes from cutting the hull into columns; it is 7 % stiffer in
  pitch and moves up to 7 % less in pitch and 6 % slower in waves; and its top speed is 7 % lower, which is a weakness of the
  drag rule: it counts the whole height of the sides as if it were in the water. `check` warns of that for boats with high sides. For a model with much above the
  deck, give a simple model of the hull as `model.floats_on`.
- **Fair:** the times it takes to swing up and down, roll and pitch. They also need the radii of gyration, a rule of thumb unless you give them.
- **Weak:** top speed and drag. The drag ahead is a stand-in, not a measurement. If you know the top speed, give `motion.top_speed_ms`.
- **Not checked for your boat:** the water that moves with the hull, the waves it makes, slams (`motion.realistic`). They were compared with tank tests
  of slender single hulls, 5 to 10 times as long as wide with rounded sections, up to Froude 0.4 (Journee 1992, TU Delft report 909). Wider boats
  are outside of that, our own ASV too (2.2). Two hulls are taken each for itself; nothing was ever compared with a test of two hulls.
- **Not in it:** planing and squatting at speed, slams on flat bottoms, the bridge of a catamaran hitting a wave (it lifts when it is under
  water, but does not slam), water that comes aboard an open boat, rudders, sails, jets. Splashes are made for the bow of our ASV and are
  refused for other boats.
- **Policies** trained on one boat are not promised to work on another. `eval_task.py` and `watch_policy.py` say so when they load one.
- Collisions with other boats and objects use an ellipse as long and wide as the hull at the water line, as for our ASV. The corners of a catamaran
  stick out of it.

## A force model of its own

A trained model of the forces on this boat (docs/ROM_INTERFACE.md) goes into its file: `motion.force_model: my_boat.pt`, its `.json` beside it, and
`motion.force_mode: add` (on top of our forces) or `replace` (instead of our buoyancy, drag and realistic motion; push and wind stay ours).

## How the hull is cut

Lines go up through the model at 131,072 places. On each, the first surface from below is the bottom, and the end of the solid that reaches into the
water is the deck. A closed house or case that stands on the deck counts as watertight, a roof on posts does not. A hollow counts as full up to the height where water would run in. The lines are gathered into 8 x 4 columns (8 x 8 for two
hulls, more along long ones), so weight, draft and water plane are those of the model. The breadth inside a column is lost: about 8 % of what rights
our ASV in roll, the same as in its formula. `check` says how much it is if it is over 10 %.

## Every setting

<!-- settings: written by tools/boat.py refresh -->
| Setting | Left out | What it means | What reads it |
|---|---|---|---|
| `model.file` | has to be given | OBJ, STL or USD, beside this file; built_in: our standard ASV. | hull, picture, wind |
| `model.unit` | m | M, cm, mm, inch or foot. | hull, picture, wind |
| `model.ahead` | x | Axis of the model that points ahead: x, -x, y, -y, z or -z. | hull, picture, wind |
| `model.up` | z | Axis of the model that points up. | hull, picture, wind |
| `model.floats_on` | same | Another, simple model of the hull alone; same: the one above. For a drawn model with holes, or with parts that hang deep under the hull. Same unit, axes and zero as the first. | hull |
| `weight.mass_kg` | has to be given | Ready to go, everything aboard. How deep the boat floats is worked out from it. [kg] | draft, motion |
| `weight.centre` | from_model | Its middle [ahead, left, up]; from_model: that of the volume. A guess that is often too high: engines and batteries lie low. [m] | trim, motion |
| `weight.turning` | rule | Radii of gyration [roll, pitch, yaw]; rule: 0.35 beam, 0.25 length. Weight far from the middle makes them larger and the boat slower to roll and turn. [m] | motion |
| `propellers.at` | rule | A place for each; rule: two, as our ASV has them. The rule: 0.42 of the length behind the middle, 0.22 of the beam to each side, 0.55 of the draft deep. [m] | push |
| `propellers.push_n` | 1000 | Most that one of them can push. [N] | push |
| `propellers.swivel_deg` | 35 | How far they turn to steer; 0: fixed, it steers by unequal push. [degrees] | push |
| `propellers.rudder` | no | PLANNED, refused. A rudder behind them. Steer with propellers that swivel, or with two fixed ones. | push |
| `sensors.camera` | none | Place of the camera. [m] | the boat's camera |
| `sensors.camera_down_deg` | 10 | How far it looks down. [degrees] | the boat's camera |
| `sensors.camera_left_deg` | 0 | How far it looks left of ahead; 180: astern. [degrees] | the boat's camera |
| `sensors.lidar` | none | Place of the laser scanner; its level beams start there. [m] | the boat's lidar |
| `sensors.imu` | none | Place of the motion sensor. [m] | the boat's IMU |
| `motion.realistic` | no | Yes: the water moves with the hull, slams, waves it makes. Better for every new training. No: the motion every policy up to December 2026 was trained with. | forces of the water |
| `motion.raised_bow` | no | Yes: high bow, as drawn. Only for built_in. | forces of the water |
| `motion.top_speed_ms` | rule | With full push, if you know it: sets the drag; rule: drag of 0.05. The rule is a stand-in, not a measurement: 0.05 on the front of the box round the hull. [m/s] | drag |
| `motion.force_model` | none | A trained force model for this boat, a .pt file with its .json. docs/ROM_INTERFACE.md says how to make one. | forces of the water |
| `motion.force_mode` | add | Add: on top of our forces; replace: instead of them. Replace switches off our buoyancy, drag and motion.realistic; push and wind stay ours. | forces of the water |
<!-- end settings -->
