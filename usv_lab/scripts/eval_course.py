"""Replay a trained hold-course policy and draw what the boats did: paths from above, speed and heading vs target.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/eval_course.py [--run <skrl run folder>] [--num_envs 16] [--zero]

Loads the run's best checkpoint (default: the newest run of usv_hold_course), runs one 30 s episode with the
policy's mean action (no exploration noise), and writes <run>/eval/course.png plus a one-line summary.
--zero replays with zero commands instead (the boat drifts): the baseline the policy should beat.
"""

import argparse
import glob
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--task", default="Usv-HoldCourse-v0")
ours.add_argument("--run", default=None, help="skrl run folder (default: newest under logs/skrl/usv_hold_course)")
ours.add_argument("--num_envs", type=int, default=16)
ours.add_argument("--zero", action="store_true", help="zero commands instead of the policy (baseline)")
ours.add_argument("--ckpt", default=None, help="file in <run>/checkpoints (default: the last; best_agent.pt is picked on a noisy reward)")
ours.add_argument("--sample", action="store_true", help="sampled actions (as in training) instead of the mean")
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

run = args.run or sorted(glob.glob(os.path.expanduser("~/IsaacLab/logs/skrl/usv_hold_course/*/")))[-1]
run = run.rstrip("/")
launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, agent_cfg = resolve_task_config(args.task, "skrl_cfg_entry_point")
sys.argv = launcher_argv
cfg.scene.num_envs = args.num_envs
cfg.draw_water_envs = 0
cfg.seed = 7
cfg.random_episode_start = False          # every boat plays one whole episode

with launch_simulation(cfg, args):
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from skrl.utils.runner.torch import Runner

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from usv_lab import mdp

    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    wrapped = SkrlVecEnvWrapper(env, ml_framework="torch")
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"]["write_interval"] = 0
    agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    agent_cfg["agent"]["experiment"]["directory"] = os.path.join(run, "eval")
    runner = Runner(wrapped, agent_cfg)
    if args.ckpt is None:
        args.ckpt = max((os.path.basename(p) for p in glob.glob(os.path.join(run, "checkpoints", "agent_*.pt"))),
                        key=lambda n: int(n[6:-3]))
    ckpt = os.path.join(run, "checkpoints", args.ckpt)
    print(f"EVAL checkpoint {ckpt}", flush=True)
    runner.agent.load(ckpt)
    runner.agent.enable_training_mode(False, apply_to_models=True)

    obs, _ = wrapped.reset()
    states = wrapped.state()
    steps = int(cfg.episode_length_s / u.step_dt) - 2              # one episode, stop before the time-out reset
    pos, yaw, speed = [], [], []
    target = mdp.course(u).clone()
    for k in range(steps):
        with torch.inference_mode():
            if args.zero:
                actions = torch.zeros(u.num_envs, 2, device=u.device)
            else:
                out = runner.agent.act(obs, states, timestep=0, timesteps=0)
                actions = out[0] if args.sample else out[-1].get("mean_actions", out[0])
            if k % 150 == 0:
                o = obs if isinstance(obs, torch.Tensor) else obs.get("policy", obs)
                print(f"EVAL t={k * u.step_dt:5.1f}s boat0 command {[round(v, 2) for v in actions[0].tolist()]} "
                      f"speed err obs {o[0, 11].item():+.2f} (true "
                      f"{u.boat_state().lin_vel_body[0, 0].item() - mdp.course(u)[0, 0].item():+.2f})  "
                      f"mean surge cmd {actions[:, 0].mean().item():+.2f}", flush=True)
            obs, _, term, trunc, _ = wrapped.step(actions)
            states = wrapped.state()
        s = u.boat_state()
        pos.append(s.pos[:, :2].cpu())
        yaw.append(mdp.yaw(u).cpu())
        speed.append(s.lin_vel_body[:, 0].cpu())
    pos, yaw, speed = torch.stack(pos), torch.stack(yaw), torch.stack(speed)    # [T, N, ...]
    t = torch.arange(steps) * u.step_dt
    tgt = target.cpu()
    herr = torch.rad2deg(torch.atan2(torch.sin(tgt[:, 1] - yaw), torch.cos(tgt[:, 1] - yaw)))   # [T, N]
    serr = speed - tgt[:, 0]
    last = t > t[-1] - 10.0
    summary = (f"EVAL {'zero commands' if args.zero else 'policy'} {os.path.basename(run)}: last 10 s mean |speed error| "
               f"{serr[last].abs().mean():.2f} m/s, mean |heading error| {herr[last].abs().mean():.1f} deg, "
               f"within 0.3 m/s and 10 deg: {((serr[last].abs() < 0.3) & (herr[last].abs() < 10)).float().mean() * 100:.0f} %")
    print(summary, flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    colors = plt.cm.tab20(range(u.num_envs))
    ax = axes[0]
    for i in range(u.num_envs):
        p = pos[:, i] - pos[0, i]
        ax.plot(p[:, 0], p[:, 1], color=colors[i], lw=1.5)
        ax.plot(0, 0, "o", color=colors[i], ms=3)
        L = max(8.0, float(tgt[i, 0]) * 10)                                  # target arrow: 10 s at target speed
        ax.annotate("", xy=(L * torch.cos(tgt[i, 1]), L * torch.sin(tgt[i, 1])), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=colors[i], lw=0.8, ls="--", alpha=0.6))
    ax.set_aspect("equal")
    ax.set_title("Paths from above (dashed: target heading, 10 s at target speed)")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.grid(alpha=0.3)
    for i in range(min(6, u.num_envs)):
        axes[1].plot(t, speed[:, i], color=colors[i], lw=1.2)
        axes[1].axhline(float(tgt[i, 0]), color=colors[i], ls="--", lw=0.8)
        axes[2].plot(t, herr[:, i], color=colors[i], lw=1.2)
    axes[1].set_title("Forward speed (dashed: target), 6 boats"); axes[1].set_xlabel("time [s]"); axes[1].set_ylabel("m/s")
    axes[2].set_title("Heading error, 6 boats"); axes[2].set_xlabel("time [s]"); axes[2].set_ylabel("deg")
    axes[2].axhline(0, color="k", lw=0.6)
    for a in axes[1:]:
        a.grid(alpha=0.3)
    fig.suptitle(summary.replace("EVAL ", ""), fontsize=10)
    fig.tight_layout()
    out = os.path.join(run, "eval")
    os.makedirs(out, exist_ok=True)
    png = os.path.join(out, "course_zero.png" if args.zero else f"course_{args.ckpt[:-3]}{'_sampled' if args.sample else ''}.png")
    fig.savefig(png, dpi=110)
    print(f"EVAL picture: {png}", flush=True)
    env.close()
