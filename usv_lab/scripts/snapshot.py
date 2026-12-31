"""A third-person picture of world 0: one extra wide camera, placed in the world's own frame, after a few seconds.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/snapshot.py --task Usv-Float-Tanker-v0 --eye -35 -30 14 --lookat 0 12 0 \\
        --seconds 4 --out ~/shots/tanker.png

The camera is added to the scene before it is built (so it renders only its own world, like the boats' cameras);
the water is drawn for the shown worlds. Boats get zero commands; the tanker keeps its autopilot.
"""

import argparse
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--task", default="Usv-Float-Tanker-v0")
ours.add_argument("--eye", type=float, nargs=3, default=[-35.0, -30.0, 14.0], help="camera position in world 0's frame")
ours.add_argument("--lookat", type=float, nargs=3, default=[0.0, 12.0, 0.0])
ours.add_argument("--seconds", type=float, default=4.0)
ours.add_argument("--res", type=int, nargs=2, default=[1280, 720])
ours.add_argument("--flat", action="store_true")
ours.add_argument("--out", default=os.path.expanduser("~/shots/shot.png"))
ours.add_argument("--boat", default=None, help="a boat of boats/ or a boat file (docs/BOATS.md); default: our ASV")
mine, rest = ours.parse_known_args()
parser = argparse.ArgumentParser(parents=[ours])
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = [sys.argv[0], *rest]
for k, v in vars(mine).items():
    setattr(args, k, v)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import usv_lab.tasks  # noqa: E402,F401
from isaaclab.sensors import CameraCfg, save_images_to_file  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from usv_lab.boats import with_boat  # noqa: E402

launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, _ = resolve_task_config(args.task, "")
sys.argv = launcher_argv
cfg = with_boat(cfg, args.boat)
cfg.scene.num_envs = 2
cfg.reset_yaw = (0.0, 0.0)
cfg.draw_water_envs = 2
if args.flat:
    cfg.sea.hs = (1e-6, 1e-6)
dx, dy, dz = (args.lookat[i] - args.eye[i] for i in range(3))
yaw, pitch = math.atan2(dy, dx), math.atan2(-dz, math.hypot(dx, dy))     # pitch > 0 tilts the view down
cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
rot = (-sy * sp, cy * sp, sy * cp, cy * cp)                                # (x, y, z, w): yaw about z, then pitch about y
cfg.scene.shot = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Shot", update_period=0.0, width=args.res[0], height=args.res[1], data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.1, 2000.0)),
    offset=CameraCfg.OffsetCfg(pos=tuple(args.eye), rot=rot, convention="world"),
)

with launch_simulation(cfg, args):
    env = gym.make(args.task, cfg=cfg)
    env.reset()
    u = env.unwrapped
    zero = torch.zeros(u.num_envs, 2, device=u.device)
    for _ in range(max(1, int(args.seconds / u.step_dt))):
        with torch.inference_mode():
            env.step(zero)
    shot = u.scene["shot"]
    for _ in range(4):
        u.sim.render()
    shot.update(u.step_dt, force_recompute=True)
    rgb = shot.data.output["rgb"]
    rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[0:1].float() / 255.0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_images_to_file(rgb, args.out)
    print(f"SHOT saved {args.out} ({args.res[0]}x{args.res[1]}), world 0 after {args.seconds:.1f} s", flush=True)
    env.close()
