"""Frames of the boat's own camera in Isaac Sim, with the spray its slams throw: pictures to look at and to measure (needs the lab's GPU).

    ./isaaclab.sh -p tools/perception/spray_frames.py [--boats 16] [--sea 4] [--bursts 12] [--out ~/spray_frames]

Boats sail into a wind sea at 3 m/s. For each slam of at least --closing m/s with no other in the 2 s before it, writes burst_<k>.npz:
  dry, air, flat, full    pictures from 0.1 s before to 1.3 s after it, 30 a second: as rendered; with spray; with spray as even, unlit
                          balls (the control of docs/PERCEPTION_SPRAY_CAMERA.md); with spray and the wet lens
  lost, wet               the truth of `full`, in 1/255
  far, camera, puffs      what it was made from: depth [m]; place, quaternion, velocity; place, velocity, radius, mass, drop, kind of the puffs
and one line of facts. `camera_clips.py ours FOLDER` measures them.
"""

import argparse
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--boats", type=int, default=16)
ours.add_argument("--sea", type=int, default=4)
ours.add_argument("--seed", type=int, default=3)
ours.add_argument("--bursts", type=int, default=12)
ours.add_argument("--closing", type=float, default=1.5)
ours.add_argument("--seconds", type=float, default=90.0)
ours.add_argument("--speed", type=float, default=3.0)
ours.add_argument("--lumps", type=int)                              # default: the cloud's own
ours.add_argument("--out", default=os.path.expanduser("~/spray_frames"))
mine, rest = ours.parse_known_args()
parser = argparse.ArgumentParser(parents=[ours])
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = sys.argv[:1]

from dataclasses import replace  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import usv_lab.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from usv_core import Autopilot, AutopilotCfg, body_to_world, cruise_command, interference_camera, sea_state  # noqa: E402
from usv_core.interference import SprayCfg, SprayCloud  # noqa: E402
from usv_core.interference_camera import CameraCfg, LensWater, through_spray  # noqa: E402
from usv_lab.tasks.usv_env_cfg import HULL, HULL_MASS, hull_body  # noqa: E402
from usv_lab.tasks.water_look import wind_speed  # noqa: E402

KEPT = ("dry", "air", "flat", "full", "lost", "wet", "far", "camera", "puffs")
BEFORE, AFTER = 3, 39                                                       # pictures around a slam
cfg, _ = resolve_task_config("Usv-Float-v0", "")
hull = replace(HULL, bow_freeboard=0.97)
cfg.hull, cfg.scene.boat = hull, hull_body("{ENV_REGEX_NS}/Boat", hull, HULL_MASS, (0.85, 0.35, 0.1), (0.0, 0.0, hull.com[2]))
cfg.scene.num_envs = cfg.draw_water_envs = args.boats
cfg.scene.env_spacing, cfg.water_patch_size, cfg.water_stretch, cfg.water_resolution = 900.0, 800.0, 3.0, 500
cfg.water_foam = dict(accel=0.45, span=0.2, alpha=0.55)
cfg.sea, cfg.seed, cfg.sea_seed, cfg.episode_length_s, cfg.lidar = sea_state(args.sea, period="wind"), args.seed, args.seed, 1e4, None
cam = cfg.scene.top_cam
cam.width, cam.height = 720, 420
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
    cloud, glass = SprayCloud(hull, n, SprayCfg(lumps=args.lumps or SprayCfg.lumps), device=dev, seed=args.seed), LensWater(n, K, (720, 420), device=dev, seed=args.seed)
    mount = torch.tensor(cam.offset.pos, device=dev).expand(n, 3)
    print(f"FRAMES {n} boats, Hs {float(u.sea.waves.hs.mean()):.2f} m, wind {float(wind.norm(dim=-1).mean()) / 0.8:.1f} m/s, K {K.tolist()}", flush=True)
    past, last, open_, made = [], torch.full((n,), -1e9), {}, 0
    for i in range(int(args.seconds / dt)):
        with torch.inference_mode():
            env.step(pilot(u.boat_state(), dt))
        s = u.boat_state()
        cloud.step(s, u.sea, u.sim_time, dt, wind)
        pos, quat = s.pos + body_to_world(s.quat, mount), u.camera.data.quat_w_world.torch
        vel = s.lin_vel + torch.cross(s.ang_vel, body_to_world(s.quat, mount), dim=-1)
        glass.step(cloud, pos, quat, vel, dt, wind)
        if i < 12 / dt:                                                     # turning into the waves
            glass.reset()
            continue
        out = u.camera.data.output
        rgb, depth = out["rgb"].torch[..., :3], out["distance_to_image_plane"].torch
        if i % 300 == 0:
            print(f"FRAMES {i * dt:.0f} s: camera pose off by {float((u.camera.data.pos_w.torch - u.scene.env_origins + u.sea_offset - pos).norm(dim=-1).max()):.3f} m, "
                  f"speed {float((s.lin_vel[:, :2] * ahead).sum(-1).mean()):.1f} m/s, {int((cloud.mass > 0).any(-1).sum())} boats in spray, "
                  f"{int(glass.wet().sum())} wet lenses", flush=True)
        kw = dict(vel=vel)
        full = through_spray(rgb, depth, pos, quat, K, cloud, glass=glass, **kw)
        air = through_spray(rgb, depth, pos, quat, K, cloud, **kw)
        was, interference_camera.G = interference_camera.G, 1.0
        even = SimpleNamespace(pos=cloud.pos, vel=cloud.vel, radius=cloud.radius, drop=cloud.drop, depth=cloud.depth)
        flat = through_spray(rgb, depth, pos, quat, K, even, cfg=CameraCfg(grain=False), **kw)
        interference_camera.G = was
        byte = lambda v: (v * 255).round().to(torch.uint8)
        past.append([v.cpu().numpy() for v in (rgb, air.rgb, flat.rgb, full.rgb, byte(full.lost), byte(full.wet), depth[..., 0].half(),
                                                  torch.cat([pos, quat, vel], -1), torch.cat([cloud.pos, cloud.vel, torch.stack([cloud.radius, cloud.mass, cloud.drop, cloud.kind.float()], -1)], -1))])
        past = past[-BEFORE - 1:]
        for b in cloud.slam.nonzero()[:, 0].tolist():
            quiet = i - last[b] > 2 / dt
            last[b] = i
            if quiet and float(cloud.closing[b]) >= args.closing and b not in open_ and made + len(open_) < args.bursts and len(past) > BEFORE:
                open_[b] = ([[v[b].copy() for v in p] for p in past[:-1]], float(cloud.closing[b]), i,
                            float((cloud.draw["water"][b] * 1025 * hull.length ** 2 / 9.81 * cloud.closing[b] ** 2)))
        for b in list(open_):
            frames, closing, start, kg = open_[b]
            frames.append([v[b].copy() for v in past[-1]])
            if len(frames) == BEFORE + AFTER + 1:
                name = os.path.join(args.out, f"burst_{made:02d}.npz")
                np.savez(name, **{k: np.stack([f[j] for f in frames]) for j, k in enumerate(KEPT)})
                lost, wet = np.stack([f[4] for f in frames]), np.stack([f[5] for f in frames])
                print(f"FRAMES {name}: boat {b} at {start * dt:.1f} s, {closing:.1f} m/s, {kg:.0f} kg; most light lost {lost.mean((1, 2)).max() / 2.55:.0f} % "
                      f"of the picture, wet {wet.mean((1, 2))[0] / 2.55:.0f} -> {wet.mean((1, 2)).max() / 2.55:.0f} %, "
                      f"drops landed so far {int(glass.arrivals[b])}", flush=True)
                made += 1
                del open_[b]
        if made >= args.bursts:
            break
    env.close()
