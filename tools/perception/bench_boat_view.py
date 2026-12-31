"""What the picture chain of the boat's camera (usv_lab/perception/boat_view.py) costs in a step, stage by stage, on the GPU.

    ./isaaclab.sh -p tools/perception/bench_boat_view.py [--boats 2048] [--blocks 3] [--wind 12] [--see 50] [--clouds 0.9] [--sun 30] [--picture FILE.png]

One run of Usv-Float-v0 with the ASV and its training camera, 12 m/s of wind from 45 degrees, heavy rain, no lidar; an autopilot drives the boats at
3 m/s, within 60 degrees of the wind (--wind: more of it, more spray; --see: visibility in km, --sun: its height, ahead). Blocks of 60 steps in turn: nobody looks; Isaac's own picture; + sea and sky; + spray in the air (and a dry glass); + rain on the glass.
Before each block the boats sail on for 4 s, so that spray and glass are as they would be. Then the parts of the full chain, with the GPU waited
for after each. Run it alone on the card.
"""

import argparse
import math
import os
import subprocess
import sys
import time

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--boats", type=int, default=2048)
ours.add_argument("--wind", type=float, default=12.0)
ours.add_argument("--see", type=float, default=50.0)
ours.add_argument("--clouds", type=float, default=0.9)
ours.add_argument("--sun", type=float, default=30.0)
ours.add_argument("--blocks", type=int, default=3)
ours.add_argument("--picture", default="", help="save what the first 16 boats see at the end")
mine, _ = ours.parse_known_args()
parser = argparse.ArgumentParser(parents=[ours])
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
sys.argv = sys.argv[:1]

from usv_core import scenario  # noqa: E402

world = scenario.parse(f"wind: {{speed_ms: {args.wind}, from_deg: 45, gust_share: 0.15}}\nair: {{rain_mm_h: 8, visibility_km: {args.see}}}\n"
                       f"sky: {{clouds_share: {args.clouds}, sun_height_deg: {args.sun}}}\n"
                       "boat: {raised_bow: yes, camera: training, lidar: no}\nspray: {detail: training}\nrun: {length_s: 3600}")
os.environ["USV_BOW"] = scenario.usv_bow(world)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import usv_lab.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from usv_core import Autopilot, AutopilotCfg, cruise_command  # noqa: E402
from usv_core.interference_camera import _in_view  # noqa: E402
from usv_lab.tasks.usv_manager_env_cfg import with_scenario  # noqa: E402

cfg, _ = resolve_task_config("Usv-Float-v0", "")
cfg.scene.num_envs = args.boats
cfg = with_scenario(cfg, world)
cfg.scene.imu = None

with launch_simulation(cfg, args):
    env = gym.make("Usv-Float-v0", cfg=cfg)
    env.reset()
    u = env.unwrapped
    n, view, cloud, glass, rain = u.num_envs, u.boat_view, u.spray, u.boat_view.glass, u.boat_view.rain
    pilot = Autopilot(n, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), device=u.device)
    pilot.speed[:], pilot.heading[:] = 3.0, -math.radians(45) + torch.linspace(-1, 1, n, device=u.device) * math.radians(60)
    pilot.feedforward[:] = cruise_command(u.geo, cfg.damping, cfg.thruster, 3.0)
    WAYS = {"nobody looks": (None, None, None), "Isaac's own picture": (None, None, None), "+ sea and sky": (None, None, None),
            "+ spray in the air": (cloud, glass, None), "+ rain on the glass": (cloud, glass, rain)}

    def steps(count, way):
        for _ in range(count):
            with torch.inference_mode():
                env.step(pilot(u.boat_state(), u.step_dt))
                if way == "Isaac's own picture":
                    u.camera.data.output["rgb"]
                elif way != "nobody looks":
                    view.rgb

    def clock(way):
        if u.spray is None and WAYS[way][0] is not None:
            with torch.inference_mode():
                cloud.reset()
        if WAYS[way][2] is None:
            with torch.inference_mode():
                glass.wipe()
        u.spray, view.glass, view.rain = WAYS[way]
        steps(120, way)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        steps(60, way)
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t0) / 60

    steps(60, "+ rain on the glass")
    took = {way: [] for way in WAYS}
    for _ in range(args.blocks):
        for way in WAYS:
            took[way].append(clock(way))
    used = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    mine = [int(line.split(",")[1]) for line in used.splitlines() if line.split(",")[0].strip() == str(os.getpid())]
    last = None
    print(f"VIEW {n} boats, {view.glass.size[0]} x {view.glass.size[1]}; {mine[0] / 1024 if mine else 0:.1f} GB on the card, of it torch at most "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f}; load {os.getloadavg()[0]:.0f}", flush=True)
    for way, ms in took.items():
        mean = sum(ms) / len(ms)
        more = "" if last is None else f"  {mean - last:+6.1f}"
        print(f"VIEW   {way:22s} {mean:6.1f} ms a step{more}   (blocks {', '.join(f'{x:.1f}' for x in ms)})", flush=True)
        last = mean
    u.timer.enabled = True
    u.timer.clear()
    for _ in range(60):
        steps(1, "+ rain on the glass")
        u.timer.end_step()
    u.timer.enabled = False
    print("VIEW   parts of a full step, ms (95 % under): " + "; ".join(f"{k} {a:.1f} ({b:.1f})" for k, (a, b) in sorted(u.timer.summary().items(), key=lambda v: -v[1][0])), flush=True)
    with torch.inference_mode():
        view.rgb
        airy = _in_view(cloud.pos - view.eye()[0][:, None], cloud.radius, cloud.depth(), view.eye()[1], glass.lens, view.lost.shape[1], view.lost.shape[2])
        print(f"VIEW   {100 * float(airy.float().mean()):.0f} % of the pictures have a puff in view and take the dear way; more than 1 % of the light anywhere is lost in "
              f"{100 * float((view.lost.amax((1, 2)) > 0.01).float().mean()):.0f} %", flush=True)
        print(f"VIEW   spray hides {100 * float(view.lost.mean()):.2f} % of the light on average, over 1 % in {100 * float((view.lost.mean((1, 2)) > 0.01).float().mean()):.0f} % of the "
              f"pictures; the glass is {100 * float(view.wet.mean()):.0f} % wet, dry for {100 * float((view.wet.amax((1, 2)) == 0).float().mean()):.0f} % of the boats", flush=True)
        if args.picture:
            from PIL import Image

            rgb = view.rgb[torch.linspace(0, n - 1, 16).long()]
            h, w = rgb.shape[1:3]
            Image.fromarray(rgb.reshape(4, 4, h, w, 3).permute(0, 2, 1, 3, 4).reshape(4 * h, 4 * w, 3).cpu().numpy()).save(args.picture)
    env.close()
