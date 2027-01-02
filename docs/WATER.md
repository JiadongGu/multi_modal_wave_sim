# Drawn water: three looks

The waves are the same in all three: the sea the physics uses. Only the picture differs, and none of them changes how a boat moves.

| Look | What it is | For what |
|---|---|---|
| none | default: a flat floor 3 m under the boat, grey sky | training without a camera |
| fast | `usv_lab/tasks/water_fast.py`: sea and sky painted into the camera's picture, no mesh | training with a camera |
| film | an offline renderer, not in this repo: about 0.9 s for one full-HD picture | videos, final tests |

Beside them stands the older drawn water (`water_visual.py`), one mesh for each boat, drawn by Isaac: for the viewer and quick videos of a few boats.

## What it costs

RTX 4090, 128 x 96 pictures from the boat's camera, waves of 0.87 m and 3.8 s, nothing else on the card (`tools/perception/bench_water.py`, 28 Dec 2026).

| Whole step | without water | with fast water | with one mesh a boat |
|---|---|---|---|
| 2,048 boats, 47 deg wide | 224 ms, 15.2 GB | 240 ms | does not work: 376 ms, 21.0 GB, but hundreds of out-of-memory errors and torn water in 1 of 16 pictures |
| 2,048 boats, 90 deg | 248 ms | 261 ms | not run |
| 1,792 boats, 47 deg | not run | not run | 336 ms, 19.6 GB: the largest number tried that runs cleanly |
| 1,536 boats, 47 deg | 189 ms, 12.5 GB | 203 ms | 301 ms, 17.2 GB |
| 512 boats, 47 deg | 100 ms, 7.6 GB | 107 ms | not run |
| 512 boats, 90 deg | 102 ms | 109 ms | not run |

The painting alone, on empty pictures (no boat in view, the dearest case): 13.6 ms for 2,048 boats, 11.3 at 90 deg, 5.5 for 512 boats, 10.0 with 16 waves instead
of 32, 17 with 48. Half of the 13.6 ms is the search for the place where each ray meets the first crest; about 3.4 is what even a picture of sky alone costs.

**The whole chain of a scenario** (`tools/perception/bench_boat_view.py`, 29 Dec 2026, same card and picture, 47 deg, 12 m/s of wind, 8 mm/h of rain, the ASV with
its raised bow, no lidar; whole step, 3 blocks each, 18.1 GB):

| 2,048 boats | ms a step | more |
|---|---|---|
| nobody asks for the picture (spray and glass off) | 47 | |
| Isaac's own picture | 239 | 192 |
| + sea and sky | 261 | 22 |
| + spray in the air (8 % of the boats had a puff in view) | 310 | 49: 29 for the cloud, the rest the glass, dry, and drawing |
| + rain on the glass | 327 | 17 |

**With the sun 14 deg ahead, half cloud, 3 km of haze and falling rain** (31 Dec 2026, glare, haze and rain drawn; 2 blocks each, within 1 %), against the code before
them in the same weather: Isaac's picture 239 (241), + sea and sky 267 (262), + spray 319 (311), + rain on the glass 340 ms (327): 12.6 ms more a step, 14.4 if
counted from the step nobody looks at. The chain alone, without Isaac: 50 ms (43): falling rain 3, sea and sky 3 more, meter and film 3. 18.5 GB (18.1).

In 18 m/s of wind (2 blocks; 12 % with a puff in view, 20.6 GB): 48, 242, 268, 322 and 338 ms.
Three fifths of it is Isaac drawing the boat. The cheapest savings, both estimates: ask for a picture every second step (about 120 ms less a step), and
step the spray only for boats whose bow comes near the water (up to 29 ms).

## How to use it

A scenario with a camera has it already (docs/SCENARIOS.md): `env.boat_view.rgb` is this sea and sky with the file's sun, haze, clouds, spray and rain
(usv_lab/perception/boat_view.py). Without a scenario no task calls it; by hand, in an env with a camera:

```python
from usv_lab.tasks.water_fast import FastWater, dark_floor

dark_floor(cfg.scene)                                    # before the env is made: Isaac's blue floor leaves a rim round the hull
water = FastWater(env.num_envs, device=env.device, seed=0)
data = env.camera.data                                   # ask again every step: asking is what draws the pictures
rgb, depth = water.draw(data.output["rgb"].torch, data.output["distance_to_image_plane"].torch,
                        data.pos_w.torch - env.scene.env_origins + env.sea_offset, data.quat_w_world.torch, K, env.sea, env.sim_time)
                                                         # in the picture right after a reset pos_w is still the old place: up to 11 m off
water.reset(env_ids)                                     # at reset: another day for these boats
```

`FastWaterCfg` holds the ranges a day is drawn from: height and side of the sun, clouds, exposure, warmth, colour of the water, roughness, foam.
Close to the camera (from 13 m on in a picture 1280 wide, wholly from 3 m) foam gets streaks along the wind, froth and holes, and its white grows with its thickness; pictures under some 430 pixels wide (47 degrees), so the 128 x 96 of training, are drawn as before. By eye.
It flickers more where much of it is near: at 960 x 540, 0.8 m over sea state 6, pixels within 5 m change by 20 of 255 from one picture to the next (1/30 s) in place of 15; in sea states 3 and 5 as before (19 and 27).

**Light first.** `water.light(...)` gives the light itself (half floats, 1 about white, the sun in the ten thousands) and `water.develop(light)` the picture;
`draw` is both. `BoatView` puts spray and drops between them. The sun's path is made of sparks: a pixel looks one facet of its water up in the finest
ripples, so a few pixels are bright and the rest dark, with the light of the smooth formula on average (test). One spark lasts less than a picture at 30 a second
(likeness of single pixels from one to the next 0.2; patches of 10 pixels are steady): look at this before a policy is shown the path picture by picture. Set by eye against 14 photos and 9 clips, then
measured beside one photo (sun 14 deg, choppy water), share of the path's core at 240 or more of 255:

| | under the horizon | middle | at the boat | pure white, of all water |
|---|---|---|---|---|
| photo | 28 % | 19 | 13 | 0.6 % |
| before (a smooth band) | 88 | 77 | 20 | 5.4 |
| now, 6 moments, 8 and 12 m/s of wind | 18 to 20 | 9 to 15 | 6 to 12 | 0.9 to 1.2 |

So ours is a little less full than that one photo; its pure white is inside what 14 photos show (0 to 1.3 %).

Pictures 128 wide show the path nearly solid, as the fine one does when it is averaged to that size. How bright, against that average: -6, -3, +9, +11 % in the four
cases it was set by, -3 to +10 % in six others (sun 6 to 40 deg, wind 3 to 16 m/s).
`water.sight` (km) and `water.rain` (mm/h), one number for each boat, set the haze: usv_core/interference_air.py has the laws.

## How far to trust it

- The water stands where the physics has it: share of the pixels nearer than 30 m that are within 2 cm of the sea's true height (160 boats a sea state):

  | Lens | sea state 2 | 3 | 4 | 5 |
  |---|---|---|---|---|
  | 47 deg | 100.00 % | 99.99 | 99.94 | 99.88 |
  | 90 deg | 99.48 | 99.49 | 99.44 | 99.23 |

  The misses gather in a few pictures: at 90 deg in sea state 5, 3 of the 160 boats had over 3 % of these pixels off, the worst 20.5 %; where the two worst
  are off, the water is drawn 0.4 to 0.5 m away from the true surface (median). 48 or 96 search steps in place of 24 do not help; the cause is not known. Find it before using this lens in rough seas. At 47 deg the worst boat has 3.6 %.
- It does not flicker more than it should: from frame to frame a small picture changes 0.91 to 1.07 times as much as the same one drawn 4 times finer and averaged, with
  a still camera (4 seas) and on a drive (3 stretches). The worst single boat reads 1.27, in a low swell. On the drive the small pictures are about 5 of 255 darker than the fine ones.
  **As much change is not the same change:** pixel by pixel, about 7 of the 15 to 18 grey levels by which a small picture changes from frame to frame on a drive are not what the fine picture does, and dotted patterns show.
- Missing: the hull's mirror image and shadow on the water, the wake, looking into the water. Isaac lights the boat with its own sun, which is not
  the sun in the painted sky (in a scenario it is: `prepare_scene`). Lines along crests can still look dotted here and there at 640 x 480.
- Colours were set by eye.
