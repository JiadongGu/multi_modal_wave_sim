"""Why do trained refuel episodes end as 'lost the tanker'? Run the newest policy and trace the first early ending.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/diag_refuel.py [--sea_state 3] [--policy trained|autopilot]

For each boat: when its first episode ends early and which ending fired; for the first 4 such boats, the slot errors
(along / across the tanker, metres), the ego-tanker centre distance and both speeds every second before it ended.
"""

import argparse
import glob
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--sea_state", type=int, default=3)
ours.add_argument("--policy", choices=["trained", "autopilot"], default="trained")
ours.add_argument("--task", default="Usv-Refuel-v0", choices=["Usv-Refuel-v0", "Usv-Refuel-Residual-v0"])
ours.add_argument("--run", default=None, help="skrl run folder (default: newest for the task)")
ours.add_argument("--checkpoint", default=None, help="file in <run>/checkpoints (default: newest)")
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

TASK = args.task
EXPERIMENT = {"Usv-Refuel-v0": "usv_refuel", "Usv-Refuel-Residual-v0": "usv_refuel_residual"}[TASK]
launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, agent_cfg = resolve_task_config(TASK, "skrl_cfg_entry_point")
sys.argv = launcher_argv
cfg.scene.num_envs = 64
cfg.draw_water_envs = 0
cfg.seed = cfg.sea_seed = 11
cfg.random_episode_start = False
cfg.curriculum = None
from usv_core import sea_state  # noqa: E402
cfg.sea = sea_state(args.sea_state)

with launch_simulation(cfg, args):
    from usv_lab import mdp
    from usv_core import SlotKeeper, yaw_of

    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    if args.policy == "trained":
        from isaaclab_rl.skrl import SkrlVecEnvWrapper
        from skrl.utils.runner.torch import Runner
        run = (os.path.expanduser(args.run) if args.run
               else sorted(glob.glob(os.path.expanduser(f"~/IsaacLab/logs/skrl/{EXPERIMENT}/*/")))[-1]).rstrip("/")
        wrapped = SkrlVecEnvWrapper(env, ml_framework="torch")
        agent_cfg["trainer"]["close_environment_at_exit"] = False
        agent_cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0, directory=os.path.join(run, "eval"))
        runner = Runner(wrapped, agent_cfg)
        ckpts = glob.glob(os.path.join(run, "checkpoints", "agent_*.pt"))
        ckpt = (os.path.join(run, "checkpoints", args.checkpoint) if args.checkpoint
                else max(ckpts, key=lambda p: int(os.path.basename(p)[6:-3])))
        print(f"DIAG checkpoint {ckpt}", flush=True)
        runner.agent.load(ckpt)
        runner.agent.enable_training_mode(False, apply_to_models=True)
        obs, _ = wrapped.reset()
    else:
        if TASK != "Usv-Refuel-v0":
            sys.exit("--policy autopilot is for Usv-Refuel-v0")
        env.reset()
        keeper = SlotKeeper(n, u.geo, cfg.damping, cfg.thruster, device=dev)
    first = torch.full((n,), -1.0, device=dev)
    reason = [""] * n
    hist = []                                                  # per second: along, cross, distance, ego u, tanker u
    every = int(1.0 / u.step_dt)
    for k in range(int(cfg.episode_length_s / u.step_dt) - 2):
        with torch.inference_mode():
            if k % every == 0:
                s, tk, sl = u.boat_state(), u.tanker_state(), mdp.slot(u)
                d = sl[:, :2] - s.pos[:, :2]
                c, sn = torch.cos(sl[:, 2]), torch.sin(sl[:, 2])
                base = u.base_command if getattr(u, "base_command", None) is not None else torch.zeros(n, 2, device=dev)
                hist.append(torch.cat([torch.stack([c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1],
                                                    (tk.pos[:, :2] - s.pos[:, :2]).norm(dim=-1), s.lin_vel_body[:, 0],
                                                    tk.lin_vel_body[:, 0]], -1), base, u.requested], -1).cpu())
            if args.policy == "trained":
                out = runner.agent.act(obs, wrapped.state(), timestep=0, timesteps=0)
                obs, _, term, _, _ = wrapped.step(out[-1].get("mean_actions", out[0]))
                term = term.reshape(-1).bool()
            else:
                s, tk, sl = u.boat_state(), u.tanker_state(), mdp.slot(u)
                _, _, term, _, _ = env.step(keeper(s, sl[:, :2], sl[:, 2], tk.lin_vel_body[:, 0], u.step_dt))
            new = term & (first < 0)
            for i in new.nonzero(as_tuple=False).flatten().tolist():
                first[i] = k * u.step_dt
                reason[i] = ",".join(name for name in u.termination_manager.active_terms
                                     if bool(u.termination_manager.get_term(name)[i]))
    ended = (first >= 0).nonzero(as_tuple=False).flatten().tolist()
    print(f"DIAG {args.policy} sea state {args.sea_state}: {len(ended)}/{n} boats ended early; first-ending times (s) "
          f"{sorted(round(float(first[i]), 1) for i in ended)}; reasons {sorted(set(reason[i] for i in ended))}", flush=True)
    H = torch.stack(hist)                                      # [T, n, 5]
    for i in ended[:4]:
        t_end = int(first[i])
        rows = [f"t={t:2d} along {H[t, i, 0]:+6.1f} across {H[t, i, 1]:+6.1f} dist {H[t, i, 2]:5.1f} u {H[t, i, 3]:4.2f} "
                f"tanker u {H[t, i, 4]:4.2f} base cmd ({H[t, i, 5]:+.2f},{H[t, i, 6]:+.2f}) sent ({H[t, i, 7]:+.2f},{H[t, i, 8]:+.2f})"
                for t in range(0, min(t_end + 1, H.shape[0]), max(1, t_end // 12))]
        print(f"DIAG boat {i} ended at {first[i]:.1f} s ({reason[i]}):\n  " + "\n  ".join(rows), flush=True)
    env.close()
