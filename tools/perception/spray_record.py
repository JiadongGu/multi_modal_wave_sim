"""Record the boat's own camera in Isaac Sim, without spray, so that spray can be drawn on it again and again without Isaac (needs a GPU).

    ./isaaclab.sh -p tools/perception/spray_record.py [--boats 8] [--sea 4] [--seconds 42] [--out ~/spray_run]
        [--turn 28] [--sky 0.8] [--width 720]
    python tools/perception/spray_draw.py ~/spray_run 1 burst.mp4 16.1-17.4

Boats sail into a wind sea at 3 m/s; --turn: from --start on they sail a full circle in so many seconds. --sky: a painted sky with that share of
clouds. Writes <out>/<boat>/<step>.jpg and .png (distance in cm, 16 bit; 655 m: sky) from --start on, and
<out>/run.pt: states [boats, steps, 18] (time, place, quaternion, velocity, turning, camera quaternion), waves, wind, lens. Saved every second.
"""

import argparse
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--boats", type=int, default=8)
ours.add_argument("--sea", type=int, default=4)
ours.add_argument("--seed", type=int, default=3)
ours.add_argument("--start", type=float, default=12.0)
ours.add_argument("--seconds", type=float, default=42.0)
ours.add_argument("--speed", type=float, default=3.0)
ours.add_argument("--turn", type=float, default=0.0)
ours.add_argument("--sky", type=float, default=None)
ours.add_argument("--width", type=int, default=720)
ours.add_argument("--out", default=os.path.expanduser("~/spray_run"))
mine, rest = ours.parse_known_args()
parser = argparse.ArgumentParser(parents=[ours])
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = sys.argv[:1]

from dataclasses import replace  # noqa: E402

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import usv_lab.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from usv_core import Autopilot, AutopilotCfg, body_to_world, cruise_command, sea_state  # noqa: E402
from usv_lab.tasks.usv_env_cfg import HULL, HULL_MASS, hull_body  # noqa: E402
from usv_lab.tasks.sky import SkyCfg  # noqa: E402
from usv_lab.tasks.water_look import wind_speed  # noqa: E402

cfg, _ = resolve_task_config("Usv-Float-v0", "")
hull = replace(HULL, bow_freeboard=0.97)
cfg.hull, cfg.scene.boat = hull, hull_body("{ENV_REGEX_NS}/Boat", hull, HULL_MASS, (0.85, 0.35, 0.1), (0.0, 0.0, hull.com[2]))
cfg.scene.num_envs = cfg.draw_water_envs = args.boats
cfg.scene.env_spacing, cfg.water_patch_size, cfg.water_stretch, cfg.water_resolution = 900.0, 800.0, 3.0, 500
cfg.water_foam = dict(accel=0.45, span=0.2, alpha=0.55)
cfg.sea, cfg.seed, cfg.sea_seed, cfg.episode_length_s, cfg.lidar = sea_state(args.sea, period="wind"), args.seed, args.seed, 1e4, None
cam = cfg.scene.top_cam
cam.width, cam.height = args.width, args.width * 7 // 12
if args.sky is not None:
    cfg.sky, cfg.water_roughness = SkyCfg(clouds=args.sky, sun_elev=50.0), 0.1
cam.spawn = sim_utils.PinholeCameraCfg(focal_length=20.955 / 2, clipping_range=(0.1, 2000.0))      # 90 degrees wide
os.makedirs(args.out, exist_ok=True)

with launch_simulation(cfg, args):
    env = gym.make("Usv-Float-v0", cfg=cfg)
    env.reset()
    u = env.unwrapped
    n, dev, dt = u.num_envs, u.device, u.step_dt
    psi = u.sea.waves.heading.float() + math.pi
    ahead = torch.stack([psi.cos(), psi.sin()], -1)
    wind = -0.8 * wind_speed(u.sea.waves.hs, u.sea.waves.tp)[:, None].float() * ahead
    pilot = Autopilot(n, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), device=dev)
    pilot.speed[:], pilot.heading[:] = args.speed, psi
    pilot.feedforward[:] = cruise_command(u.geo, cfg.damping, cfg.thruster, args.speed)
    K = u.camera.data.intrinsic_matrices
    K = (K.torch if hasattr(K, "torch") else K)[0].cpu()
    mount = torch.tensor(cam.offset.pos, device=dev).expand(n, 3)
    rows = []
    for b in range(n):
        os.makedirs(f"{args.out}/{b:02d}", exist_ok=True)
    def save():
        w = u.sea.waves
        torch.save(dict(state=torch.stack(rows, 1), waves={k: getattr(w, k).cpu() for k in ("amp", "omega", "k", "direction", "cos_dir", "sin_dir", "phase", "hs", "tp", "heading", "spread_s")},
                        wind=wind.cpu(), K=K, dt=dt, hull=hull, mount=mount[0].cpu()), f"{args.out}/run.pt")

    for i in range(int(args.seconds / dt)):
        if args.turn > 0:
            pilot.heading[:] = psi + 2 * math.pi * min(max(i * dt - args.start, 0.0) / args.turn, 1.0)
        with torch.inference_mode():
            env.step(pilot(u.boat_state(), dt))
        s = u.boat_state()
        rows.append(torch.cat([torch.full((n, 1), u.sim_time, device=dev), s.pos, s.quat, s.lin_vel, s.ang_vel, u.camera.data.quat_w_world.torch], -1).cpu())
        if i % 30 == 29:
            save()
        if i * dt < args.start:
            continue
        out = u.camera.data.output
        rgb, far = out["rgb"].torch[..., :3].cpu().numpy(), out["distance_to_image_plane"].torch[..., 0]
        far = (torch.where(torch.isfinite(far), far, 655.0).clamp(0, 655) * 100).round().int().cpu().numpy().astype(np.uint16)
        for b in range(n):
            cv2.imwrite(f"{args.out}/{b:02d}/{i:05d}.jpg", rgb[b][..., ::-1], [1, 96])
            cv2.imwrite(f"{args.out}/{b:02d}/{i:05d}.png", far[b], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if i % 150 == 0:
            print(f"FRAMES {i * dt:.0f} s", flush=True)
    save()
    print("FRAMES saved", flush=True)
    env.close()
