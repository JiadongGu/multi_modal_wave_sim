"""Why do zero-command boats read ~5 m from the path-following line? Replay the evaluation and print it over time.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/diag_line.py [--resets 1]

Same settings as eval_task.py (64 boats, seed 11, no random episode start, the success ending off), zero commands.
Every 2 s for boats 0-3: voyage position, speed, the line's start point, the current waypoint, the line distance.
--resets 2 resets once more before recording, to tell a first-step effect from a steady one.
"""

import argparse
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--resets", type=int, default=1)
ours.add_argument("--seconds", type=float, default=30.0)
mine, rest = ours.parse_known_args()
parser = argparse.ArgumentParser(parents=[ours])
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = [sys.argv[0], *rest]
for k, v in vars(mine).items():
    setattr(args, k, v)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import usv_lab.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

TASK = "Usv-PathFollow-v0"
launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, _ = resolve_task_config(TASK, "")
sys.argv = launcher_argv
cfg.scene.num_envs = 64
cfg.draw_water_envs = 0
cfg.seed = cfg.sea_seed = 11
cfg.random_episode_start = False
cfg.terminations.done = None

with launch_simulation(cfg, args):
    from usv_lab import mdp

    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    for _ in range(args.resets):
        env.reset()
    zero = torch.zeros(u.num_envs, 2, device=u.device)
    every = int(2.0 / u.step_dt)
    dist_sum = torch.zeros(u.num_envs, device=u.device)
    steps = int(args.seconds / u.step_dt)
    for k in range(steps):
        with torch.inference_mode():
            env.step(zero)
            d = mdp.line_distance(u)
            dist_sum += d
        if k % every == 0 or k == steps - 1:
            s = u.boat_state()
            rows = []
            for i in range(4):
                rows.append(f"b{i}: pos ({s.pos[i, 0]:+6.2f},{s.pos[i, 1]:+6.2f}) speed {s.lin_vel[i, :2].norm():4.2f} "
                            f"start ({u.waypoint_start[i, 0]:+.1f},{u.waypoint_start[i, 1]:+.1f}) wp{int(u.waypoint_index[i])} "
                            f"line {d[i]:5.2f}")
            print(f"LINE t={k * u.step_dt:5.1f}s " + " | ".join(rows), flush=True)
    mean = dist_sum / steps
    print(f"LINE SUMMARY resets={args.resets}: mean line distance over {args.seconds:.0f} s, all {u.num_envs} boats: "
          f"{mean.mean():.2f} m (median {mean.median():.2f}, max {mean.max():.2f})", flush=True)
    env.close()
