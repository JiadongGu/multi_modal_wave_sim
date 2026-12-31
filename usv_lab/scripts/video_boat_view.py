"""Film of what the boat's camera sees in a scenario (perception/boat_view.py), with the boat from outside in a corner and the weather in a line.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/video_boat_view.py --scenario rainy_breeze [--seconds 30] [--circle | --swing 75] [--out ~/videos/boat_view.mp4]
        [--task Usv-Float-Obstacles-v0] [--speed 3] [--heading 0] [--warm 5] [--stills 0 4.5] [--seed 11]

One boat on an autopilot: --heading (counted like the wind: 90 is a turn to the right), with --circle a full turn to the right over the film,
with --swing 75 from 75 degrees left of it to 75 right.
--warm: seconds under way before the film starts. --stills: also save these seconds of it as <out>_<second>.png, the camera's picture alone, and _clean.png, without spray and drops.
The scenario's camera has to be `video` or `training`; small pictures are enlarged without smoothing. Both views get the same painted sea; the
outside view has spray in the air, but no water on its lens.
"""

import argparse
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--scenario", required=True, help="a ready-made scenario or a file (docs/SCENARIOS.md)")
ours.add_argument("--task", default="Usv-Float-v0", help="Usv-Float-Obstacles-v0 and Usv-Float-Traffic-v0 have something to look at")
ours.add_argument("--seconds", type=float, default=30.0)
ours.add_argument("--warm", type=float, default=5.0)
ours.add_argument("--speed", type=float, default=3.0)
ours.add_argument("--heading", type=float, default=0.0)
ours.add_argument("--circle", action="store_true")
ours.add_argument("--swing", type=float, default=0.0)
ours.add_argument("--seed", type=int, default=None, help="default: the scenario's")
ours.add_argument("--stills", type=float, nargs="*", default=[])
ours.add_argument("--out", default=os.path.expanduser("~/videos/boat_view.mp4"))
mine, rest = ours.parse_known_args()
parser = argparse.ArgumentParser(parents=[ours])
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
sys.argv = sys.argv[:1]

from usv_core import scenario  # noqa: E402

try:
    world = scenario.load(args.scenario)
except scenario.ScenarioError as e:
    sys.exit(str(e))
if world.boat.camera == "off":
    sys.exit(f"{args.scenario}: this boat has no camera. Set boat.camera to video")
os.environ["USV_BOW"] = scenario.usv_bow(world)                  # read when the tasks are imported, just below
os.environ.setdefault("USV_HULL_VISUAL", "asv_full")             # the detailed boat: only one is drawn here

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import usv_lab.tasks  # noqa: E402,F401
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from usv_core import Autopilot, AutopilotCfg, cruise_command  # noqa: E402
from usv_core.interference_camera import through_spray  # noqa: E402
from usv_lab.tasks.usv_manager_env_cfg import with_scenario  # noqa: E402

BIG, SMALL = (1280, 720), (400, 226)
cfg, _ = resolve_task_config(args.task, "")
cfg.scene.num_envs = 1
cfg = with_scenario(cfg, world)
cfg.episode_length_s = args.warm + args.seconds + 10.0           # one episode, whatever is touched
for name in ("hit_obstacle", "hit_traffic"):
    if hasattr(cfg.terminations, name):
        setattr(cfg.terminations, name, None)
if args.seed is not None:
    cfg.seed = cfg.sea_seed = args.seed
cfg.scene.shot = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Shot", update_period=0.0, width=2 * SMALL[0], height=2 * SMALL[1], data_types=["rgb", "distance_to_image_plane"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=20.0, clipping_range=(0.1, 1000.0)),
    offset=CameraCfg.OffsetCfg(pos=(-10.0, -6.0, 5.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"))
EYE, AIM = torch.tensor([-9.0, -7.0, 4.5]), torch.tensor([2.0, 0.5, 0.0])      # [m] ahead, left, up of the boat

with launch_simulation(cfg, args):
    import imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    env = gym.make(args.task, cfg=cfg)
    env.reset()
    u = env.unwrapped
    dev, dt, view, shot = u.device, u.step_dt, u.boat_view, u.scene["shot"]
    pilot = Autopilot(1, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), device=dev)
    pilot.speed[:] = args.speed
    pilot.feedforward[:] = cruise_command(u.geo, cfg.damping, cfg.thruster, args.speed)
    font = ImageFont.load_default(22)
    os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(args.out))), exist_ok=True)
    out = os.path.expanduser(args.out)
    film = imageio.get_writer(out, fps=round(1 / dt), codec="libx264", quality=8, macro_block_size=4)
    stills = {round(t / dt): t for t in args.stills}
    focus = psi = None
    turned = lambda a, v: torch.stack([a.cos() * v[0] - a.sin() * v[1], a.sin() * v[0] + a.cos() * v[1], torch.full_like(a, float(v[2]))], -1)
    side = lambda a: f"{abs(a):.0f}° {'right' if a > 0 else 'left'}"               # of ahead
    around = lambda a: (a + 180.0) % 360.0 - 180.0
    first, total = round(args.warm / dt), round((args.warm + args.seconds) / dt)
    for i in range(total):
        gone = min(max(i - first, 0) / max(0.85 * (total - first), 1), 1.0)            # done a little early: the boat lags behind its autopilot
        pilot.heading[:] = -math.radians(args.heading + 360.0 * gone * args.circle + args.swing * (2 * gone - 1))
        with torch.inference_mode():
            env.step(pilot(u.boat_state(), dt))
            s = u.boat_state()
            x, y, z, w = s.quat.unbind(-1)
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            level = s.pos * torch.tensor([1.0, 1.0, 0.0], device=dev)
            focus = level if focus is None else focus + 0.2 * (level - focus)      # the outside camera follows softly
            psi = yaw if psi is None else psi + 0.04 * torch.atan2(torch.sin(yaw - psi), torch.cos(yaw - psi))
            base = u.scene.env_origins + focus - u.sea_offset
            shot.set_world_poses_from_view(base + turned(psi, EYE), base + turned(psi, AIM))
            if i < first:
                continue
            u.sim.render()
            shot.update(dt, force_recompute=True)
            seen = view.rgb[0].cpu().numpy()
            d = shot.data
            pos, K = d.pos_w.torch - u.scene.env_origins + u.sea_offset, d.intrinsic_matrices.torch[0].cpu()
            quat = d.quat_w_world.torch
            things = d.output["distance_to_image_plane"].torch
            rgb, far = view.water.draw(d.output["rgb"].torch, things, pos, quat, K, u.sea, u.sim_time)
            if u.spray is not None:
                rgb = through_spray(rgb, far, pos, quat, K, u.spray, sea=(far < things).reshape(rgb.shape[:3])).rgb
            wind = None if u.weather.wind is None else u.weather.wind.at(pos[:, None], u.sim_time, 10.0)[0, 0]
        ahead = -math.degrees(float(yaw))                                          # like the wind: to the right of where it started
        words = [f"rain {float(view.rain[0]):.0f} mm/h" if view.rain is not None else "no rain",
                 f"sun {float(view.water.look[0, 0]):.0f}° up, {side(around(-float(view.water.look[0, 1]) - ahead))}",
                 f"clouds {100 * float(view.water.look[0, 2]):.0f} %", f"heading {ahead % 360:.0f}°", f"glass {100 * float(view.wet[0].mean()):.0f} % wet"]
        if float(view.sight[0]) < 50:
            words.insert(1, f"sight {float(view.sight[0]):g} km")
        words.insert(0, "no wind" if wind is None else
                     f"wind {float(wind.norm()):.0f} m/s from {side(around(-math.degrees(math.atan2(-float(wind[1]), -float(wind[0]))) - ahead))}")
        sheet = Image.fromarray(seen).resize(BIG, Image.NEAREST if seen.shape[1] < BIG[0] else Image.BICUBIC)
        if i - first in stills:
            name = f"{os.path.splitext(out)[0]}_{stills[i - first]:g}"
            sheet.save(f"{name}.png")
            Image.fromarray(view.clean[0].cpu().numpy()).save(f"{name}_clean.png")
        sheet.paste(Image.fromarray(rgb[0].cpu().numpy()).resize(SMALL, Image.BICUBIC), (BIG[0] - SMALL[0] - 8, 8))
        draw = ImageDraw.Draw(sheet)
        draw.rectangle([0, BIG[1] - 34, *BIG], fill=(0, 0, 0))
        draw.text((12, BIG[1] - 30), "    ".join(words), fill=(255, 255, 255), font=font)
        film.append_data(np.asarray(sheet))
        if (i - first) % 150 == 0:
            print(f"VIDEO {(i - first) * dt:.0f} s: {', '.join(words)}", flush=True)
    film.close()
    print(f"VIDEO saved {out}", flush=True)
    env.close()
