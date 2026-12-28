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

## How to use it

No task calls it yet. In an env with a camera:

```python
from usv_lab.tasks.water_fast import FastWater, dark_floor

dark_floor(cfg.scene)                                    # before the env is made: Isaac's blue floor leaves a rim round the hull
water = FastWater(env.num_envs, device=env.device, seed=0)
data = env.camera.data                                   # ask again every step: asking is what draws the pictures
rgb, depth = water.draw(data.output["rgb"].torch, data.output["distance_to_image_plane"].torch,
                        data.pos_w.torch - env.scene.env_origins + env.sea_offset, data.quat_w_world.torch, K, env.sea, env.sim_time)
water.reset(env_ids)                                     # at reset: another day for these boats
```

`FastWaterCfg` holds the ranges a day is drawn from: height and side of the sun, clouds, exposure, warmth, colour of the water, roughness, foam.

## How far to trust it

- The water stands where the physics has it: within 2 cm inside 30 m for at least 99.7 % of the pixels with the 47 degree lens, 99.4 % at 90 degrees (sea states 2 to 5; the rest are rays that brush a crest).
- It does not flicker more than it should: from frame to frame a small picture changes 0.91 to 1.07 times as much as the same one drawn 4 times finer and averaged, with
  a still camera (4 seas) and on a drive (3 stretches). The worst single boat reads 1.27, in a low swell. On the drive the small pictures are about 5 of 255 darker than the fine ones.
  **As much change is not the same change:** pixel by pixel, about 7 of the 15 to 18 grey levels by which a small picture changes from frame to frame on a drive are not what the fine picture does, and dotted patterns show.
- Missing: the hull's mirror image and shadow on the water, the wake, spray, haze, looking into the water. Isaac lights the boat with its own sun, which is not
  the sun in the painted sky. Lines along crests can still look dotted here and there at 640 x 480.
- Colours were set by eye.
