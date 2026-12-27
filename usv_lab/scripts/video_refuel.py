"""Video of the trained refuelling policy: the boat closes on its slot 25 m off the tanker and holds it, in waves.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/video_refuel.py [--run <skrl run>] [--sea_state 3] [--worlds 4]
        [--seconds 90] [--res 960 540] [--out ~/videos/refuel.mp4]
        [--start_offset 10 30] [--start_speed 2.0] [--speedup 2] [--eye -20 -13 6] [--aim 8 9 0]

--start_offset puts the tanker at (ahead, to port) of the boat at the start (the slot is (0, -25) from the tanker,
so (10, 30) starts the boat 10 m behind and 5 m outside its slot) instead of the task's random start;
--speedup N keeps every Nth frame (N x speed). --eye / --aim are in the tanker's frame, relative to the boat
(--follow boat) or to the slot (--follow slot: the camera moves with the tanker and the boat drives into frame).

One third-person camera per world, behind and above the pair, following them in the voyage frame (smoothed), so
the treadmill's jumps do not show. Each world is written to its own clip; at the end the one that spent the most
time in the slot is copied to --out. A caption shows the time, the distance to the slot and the heading error.
Policy: the newest Usv-Refuel-v0 skrl run (deterministic mean actions), as eval_task.py.
"""

import argparse
import glob
import math
import os
import shutil
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--run", default=None)
ours.add_argument("--sea_state", type=int, default=3)
ours.add_argument("--worlds", type=int, default=4)
ours.add_argument("--seconds", type=float, default=90.0)
ours.add_argument("--res", type=int, nargs=2, default=[960, 540])
ours.add_argument("--seed", type=int, default=11)
ours.add_argument("--out", default=os.path.expanduser("~/videos/refuel.mp4"))
ours.add_argument("--start_offset", type=float, nargs=2, default=None)
ours.add_argument("--start_speed", type=float, default=None)
ours.add_argument("--speedup", type=int, default=1)
ours.add_argument("--follow", choices=["boat", "slot"], default="boat",
                  help="camera framed on the boat, or held fixed beside the slot so the approach shows")
ours.add_argument("--eye", type=float, nargs=3, default=[-38.0, -24.0, 15.0])
ours.add_argument("--aim", type=float, nargs=3, default=[4.0, 11.0, 0.0])
mine, rest = ours.parse_known_args()
parser = argparse.ArgumentParser(parents=[ours])
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = [sys.argv[0], *rest]
for k, v in vars(mine).items():
    setattr(args, k, v)

os.environ.setdefault("USV_HULL_VISUAL", "asv_full")             # the detailed boat: few are drawn here
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import usv_lab.tasks  # noqa: E402,F401
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

TASK = "Usv-Refuel-v0"
launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, agent_cfg = resolve_task_config(TASK, "skrl_cfg_entry_point")
sys.argv = launcher_argv
cfg.scene.num_envs = args.worlds
cfg.draw_water_envs = args.worlds
cfg.seed = cfg.sea_seed = args.seed
cfg.random_episode_start = False
cfg.curriculum = None
cfg.reset_yaw = (0.0, 0.0)
cfg.episode_length_s = args.seconds + 5.0                    # no reset inside the clip
from usv_core import sea_state  # noqa: E402
cfg.sea = sea_state(args.sea_state)
if args.start_offset is not None:
    cfg.tanker.offset, cfg.tanker.offset_jitter = tuple(args.start_offset), (1.5, 1.0)   # a little variety per world
if args.start_speed is not None:
    cfg.events.alongside.params["start_speed"] = (args.start_speed, args.start_speed + 0.3)
cfg.scene.shot = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Shot", update_period=0.0, width=args.res[0], height=args.res[1], data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=16.0, clipping_range=(0.1, 2000.0)),
    offset=CameraCfg.OffsetCfg(pos=(-40.0, -22.0, 16.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
)
EYE = torch.tensor(args.eye)                                 # tanker frame, relative to the boat
AIM = torch.tensor(args.aim)

with launch_simulation(cfg, args):
    import imageio
    import numpy as np
    from PIL import Image, ImageDraw

    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from skrl.utils.runner.torch import Runner

    from usv_lab import mdp

    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    run = (os.path.expanduser(args.run) if args.run
           else sorted(glob.glob(os.path.expanduser("~/IsaacLab/logs/skrl/usv_refuel/*/")))[-1]).rstrip("/")
    wrapped = SkrlVecEnvWrapper(env, ml_framework="torch")
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0, directory=os.path.join(run, "video"))
    runner = Runner(wrapped, agent_cfg)
    ckpts = glob.glob(os.path.join(run, "checkpoints", "agent_*.pt"))
    ckpt = max(ckpts, key=lambda p: int(os.path.basename(p)[6:-3]))
    runner.agent.load(ckpt)
    runner.agent.enable_training_mode(False, apply_to_models=True)
    print(f"VIDEO policy {ckpt}", flush=True)
    obs, _ = wrapped.reset()
    shot = u.scene["shot"]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    stem = os.path.splitext(args.out)[0]
    writers = [imageio.get_writer(f"{stem}_world{i}.mp4", fps=round(1 / u.step_dt), codec="libx264", quality=8,
                                  macro_block_size=4) for i in range(n)]
    held = torch.zeros(n, device=dev)
    focus = None                                             # smoothed voyage-frame point the camera frames
    steps = int(args.seconds / u.step_dt)
    for k in range(steps):
        with torch.inference_mode():
            out = runner.agent.act(obs, wrapped.state(), timestep=0, timesteps=0)
            obs, _, term, _, _ = wrapped.step(out[-1].get("mean_actions", out[0]))
            ego, tk = u.boat_state(), u.tanker_state()
            d, e, _ = mdp.slot_errors(u)
            held += mdp.in_slot(u).float()
            if args.follow == "slot":
                mid = torch.cat([mdp.slot(u)[:, :2], torch.zeros(n, 1, device=dev)], -1)
            else:
                mid = ego.pos.clone()
                mid[:, 2] = 0.0
            focus = mid if focus is None else focus + 0.05 * (mid - focus)       # ~0.7 s smoothing at 30 Hz
            psi = mdp.slot(u)[:, 2]                          # the tanker's heading: frame the shot along it
            c, s = torch.cos(psi), torch.sin(psi)
            rot = lambda v: torch.stack([c * v[0] - s * v[1], s * v[0] + c * v[1], torch.full_like(c, float(v[2]))], -1)
            plot = focus - u.sea_offset                      # voyage -> this world's plot frame (follows the treadmill)
            origin = u.scene.env_origins
            shot.set_world_poses_from_view(origin + plot + rot(EYE.to(dev)), origin + plot + rot(AIM.to(dev)))
        if k % args.speedup:
            continue
        u.sim.render()
        shot.update(u.step_dt, force_recompute=True)
        rgb = shot.data.output["rgb"]
        rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].to(torch.uint8).cpu().numpy()
        for i in range(n):
            img = Image.fromarray(rgb[i])
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, img.width, 34], fill=(0, 0, 0))
            ok = "IN SLOT" if (d[i] < cfg.alongside.tolerance and e[i].abs() < cfg.alongside.heading_tolerance) else ""
            draw.text((12, 10), f"t = {k * u.step_dt:5.1f} s   distance to slot {d[i]:5.2f} m   heading error "
                                f"{math.degrees(float(e[i])):+5.1f} deg   sea state {args.sea_state}{f'   {args.speedup}x speed' if args.speedup > 1 else ''}   {ok}", fill=(255, 255, 255))
            writers[i].append_data(np.asarray(img))
    for w in writers:
        w.close()
    best = int(held.argmax())
    shutil.copyfile(f"{stem}_world{best}.mp4", args.out)
    frac = (held / steps).tolist()
    print(f"VIDEO saved {args.out} (world {best}, in the slot {frac[best] * 100:.0f} % of {args.seconds:.0f} s); "
          f"all worlds {[round(f * 100) for f in frac]} %", flush=True)
    env.close()
