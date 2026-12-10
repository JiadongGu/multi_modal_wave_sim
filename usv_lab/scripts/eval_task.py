"""Evaluate a task the USVBench way: fixed seeds, one full episode per boat, a success rate, and baselines.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/eval_task.py --task Usv-StationKeep-v0 [--policy trained|zero|random]
        [--run <skrl run folder>] [--sea_state 5] [--num_envs 64] [--seed 11]

Success per boat:
  Usv-HoldCourse-v0     within 0.3 m/s and 10 deg of the target for >= 80 % of the last 10 s
  Usv-StationKeep-v0    within 2 m of the station for >= 90 % of the last 10 s
  Usv-Waypoints-v0      all 4 waypoints reached in order before the time-out (metric: waypoints reached)
  Usv-PathFollow-v0     the same, plus the mean distance from the straight line between waypoints
  Usv-Refuel-v0         (and Usv-Refuel-Residual-v0, where --policy zero is the SlotKeeper baseline itself)
                        within 2 m of the slot and 10 deg of the tanker's heading for >= 90 % of the last 60 s,
                        and the episode not ended early (touched or lost the tanker, capsized); also RMS slot error
  Usv-Transit-v0        the goal reached in the first episode without touching an obstacle or a boat; also the
                        smallest clearance, closest distance to a traffic boat, path efficiency, time to the goal
--policy autopilot (Usv-Transit-v0): usv_core.TransitPilot, scoring candidate headings and speeds by closest approach
                     (on Usv-Corridor-v0 with exact obstacle shapes, TransitPilotCfg.exact_obstacles).
--policy vo (Usv-Corridor-v0): usv_core.SafeSpeedPilot, the velocity-obstacle controller on the safe-speed labels.
--policy autopilot (Usv-Refuel-v0): a plain controller baseline, usv_core.SlotKeeper: speed = tanker speed + PI
  on the along error, heading = tanker heading + line of sight to the slot's track (20 m lookahead, small integral).
The sea-state curriculum is switched off; the sea is the task's (Usv-Refuel-v0: state 3) or --sea_state.
Prints one "EVAL RESULT <task> <policy>: success X % ..." line (the run format reads it) and writes a JSON summary.
--sea_state N overrides the task's sea with WMO sea state N (usv_core.sea_state) for robustness sweeps.
"""

import argparse
import glob
import json
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--task", default="Usv-StationKeep-v0")
ours.add_argument("--policy", choices=["trained", "zero", "random", "autopilot", "vo"], default="trained")
ours.add_argument("--run", default=None, help="skrl run folder (default: newest for the task)")
ours.add_argument("--checkpoint", default=None, help="file in <run>/checkpoints, e.g. agent_7680.pt (default: newest)")
ours.add_argument("--sea_state", type=int, default=None)
ours.add_argument("--num_envs", type=int, default=64)
ours.add_argument("--seed", type=int, default=11)
ours.add_argument("--out", default=None, help="folder for the JSON summary (default: <run>/eval)")
ours.add_argument("--wind", action="store_true", help="with --sea_state: a wind sea (sea_state(code, period='wind'))")
ours.add_argument("--width", type=float, default=None, help="corridor: channel width [m] (fairway, lanes and keep-outs "
                  "scale with it; boats and ferry turning room do not)")
ours.add_argument("--traffic", type=int, default=None, help="corridor: exactly this many traffic boats per world")
ours.add_argument("--tag", default="", help="added to the result name and line (sweeps)")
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

EXPERIMENT = {"Usv-HoldCourse-v0": "usv_hold_course", "Usv-StationKeep-v0": "usv_station_keep",
              "Usv-Waypoints-v0": "usv_waypoints", "Usv-PathFollow-v0": "usv_path_follow", "Usv-Refuel-v0": "usv_refuel",
              "Usv-Refuel-Residual-v0": "usv_refuel_residual", "Usv-Transit-v0": "usv_transit",
              "Usv-Transit-Critic-v0": "usv_transit_critic", "Usv-Corridor-v0": "usv_corridor"}
launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, agent_cfg = resolve_task_config(args.task, "skrl_cfg_entry_point")
sys.argv = launcher_argv
cfg.scene.num_envs = args.num_envs
cfg.draw_water_envs = 0
cfg.seed = args.seed
cfg.sea_seed = args.seed
cfg.random_episode_start = False
if getattr(cfg, "curriculum", None) is not None:
    cfg.curriculum = None                                  # a fixed sea for every boat
for name in ("done", "left_station"):                      # keep every boat in its one episode to the end
    if hasattr(cfg.terminations, name):
        setattr(cfg.terminations, name, None)
if args.sea_state is not None:
    from usv_core import sea_state
    cfg.sea = sea_state(args.sea_state, period="wind") if args.wind else sea_state(args.sea_state)
if args.width is not None or args.traffic is not None:
    import dataclasses
    c = cfg.corridor
    if args.width is not None:                             # a narrower channel: everything across it scales
        f = args.width / c.channel.width
        c.channel = dataclasses.replace(c.channel, width=args.width, fairway=c.channel.fairway * f,
                                        lane_offset=c.channel.lane_offset * f, lane_keepout=c.channel.lane_keepout * f)
    # sweeps: up to 48 draws per boat slot (default 6), and with --traffic 25 m spacing (default 40), so the boats asked
    # for are actually placed (6 asked: 3.3 placed with the defaults, 5.6 with these; fairness checks unchanged)
    c.traffic = dataclasses.replace(c.traffic, tries=48)
    if args.traffic is not None:
        c.traffic = dataclasses.replace(c.traffic, count=(args.traffic, args.traffic), spacing=25.0)

run = None
if args.policy == "trained":
    runs = sorted(glob.glob(os.path.expanduser(f"~/IsaacLab/logs/skrl/{EXPERIMENT[args.task]}/*/")))
    run = (args.run or (runs[-1] if runs else "")).rstrip("/")
    if not run:
        sys.exit(f"no trained run for {args.task}")

with launch_simulation(cfg, args):
    from usv_lab import mdp

    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    if run:
        from isaaclab_rl.skrl import SkrlVecEnvWrapper
        from skrl.utils.runner.torch import Runner

        wrapped = SkrlVecEnvWrapper(env, ml_framework="torch")
        agent_cfg["trainer"]["close_environment_at_exit"] = False
        agent_cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0, directory=os.path.join(run, "eval"))
        runner = Runner(wrapped, agent_cfg)
        ckpts = glob.glob(os.path.join(run, "checkpoints", "agent_*.pt"))
        ckpt = (os.path.join(run, "checkpoints", args.checkpoint) if args.checkpoint
                else max(ckpts, key=lambda p: int(os.path.basename(p)[6:-3])))
        print(f"EVAL checkpoint {ckpt}", flush=True)
        runner.agent.load(ckpt)
        runner.agent.enable_training_mode(False, apply_to_models=True)
        obs, _ = wrapped.reset()
        states = wrapped.state()
    else:
        env.reset()
        gen = torch.Generator(device=dev).manual_seed(args.seed)
    refuel = args.task.startswith("Usv-Refuel")
    transit = args.task in ("Usv-Transit-v0", "Usv-Transit-Critic-v0", "Usv-Corridor-v0")
    if transit and getattr(u, "traffic", None) is not None:
        u._traffic_at_start = u.traffic.active.sum(-1).float().mean().item()       # boats actually placed per world
    if transit:
        live = torch.ones(n, dtype=torch.bool, device=dev)          # still in its first episode
        outcome = torch.zeros(n, dtype=torch.long, device=dev)      # 0 time out, 1 reached the goal, 2 collision
        min_gap = torch.full((n,), float("inf"), device=dev)
        min_traffic = torch.full((n,), float("inf"), device=dev)
        sailed = torch.zeros(n, device=dev)
        straight = mdp.goal_distance(u).clone()
        t_goal = torch.full((n,), float("nan"), device=dev)
    if args.policy == "vo":
        if not transit:
            sys.exit("--policy vo is for the transit / corridor tasks")
        from usv_core.safe_pilot import SafeSpeedPilot
        pilot = SafeSpeedPilot(n, u.geo, cfg.damping, cfg.thruster, device=dev)
    elif args.policy == "autopilot" and transit:
        from usv_core import TransitPilot, TransitPilotCfg
        exact = args.task == "Usv-Corridor-v0"                 # walls and jetties need their real shapes
        pilot = TransitPilot(n, u.geo, cfg.damping, cfg.thruster, TransitPilotCfg(exact_obstacles=exact), device=dev)
    elif args.policy == "autopilot":
        if args.task != "Usv-Refuel-v0":
            sys.exit("--policy autopilot is for Usv-Refuel-v0 (on Usv-Refuel-Residual-v0, --policy zero is the baseline)")
        from usv_core import SlotKeeper
        keeper = SlotKeeper(n, u.geo, cfg.damping, cfg.thruster, device=dev)
    steps = int(cfg.episode_length_s / u.step_dt) - 2
    last = int((cfg.alongside.hold_s if refuel else 10.0) / u.step_dt)
    failed = torch.zeros(n, dtype=torch.bool, device=dev)     # episode ended early (refuel)
    sq_err = torch.zeros(n, device=dev)
    good = torch.zeros(n, device=dev)                         # steps in tolerance during the last 10 s
    xtrack, reached_max = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    for k in range(steps):
        with torch.inference_mode():
            if transit:
                min_gap = torch.where(live, torch.minimum(min_gap, mdp.nearest_gap(u)), min_gap)
                min_traffic = torch.where(live, torch.minimum(min_traffic, u.traffic_gap()), min_traffic)
                sailed += live.float() * u.boat_state().lin_vel[:, :2].norm(dim=-1) * u.step_dt
            if run:
                out = runner.agent.act(obs, states, timestep=0, timesteps=0)
                actions = out[-1].get("mean_actions", out[0])
                obs, _, term, _, _ = wrapped.step(actions)
                failed |= term.reshape(-1).bool()
                states = wrapped.state()
            elif args.policy in ("autopilot", "vo") and transit:
                _, _, term, _, _ = env.step(pilot(u.boat_state(), u.goal_xy, u.objects, u.traffic, u.step_dt))
                if bool(term.any()):
                    pilot.reset(term.nonzero(as_tuple=False).squeeze(-1))
            elif args.policy == "autopilot":
                s0, tk, sl = u.boat_state(), u.tanker_state(), mdp.slot(u)
                _, _, term, _, _ = env.step(keeper(s0, sl[:, :2], sl[:, 2], tk.lin_vel_body[:, 0], u.step_dt))
                failed |= term
                if bool(term.any()):
                    keeper.reset(term.nonzero(as_tuple=False).squeeze(-1))
            else:
                actions = (torch.zeros(n, 2, device=dev) if args.policy == "zero"
                           else torch.rand(n, 2, device=dev, generator=gen) * 2 - 1)
                _, _, term, _, _ = env.step(actions)
                failed |= term
            s = u.boat_state()
            if transit:
                ended = live & term.reshape(-1).bool()
                tm = u.termination_manager
                hit = tm.get_term("hit_obstacle") | tm.get_term("hit_traffic")
                outcome = torch.where(ended & tm.get_term("goal_reached") & ~hit, torch.ones_like(outcome), outcome)
                outcome = torch.where(ended & hit, torch.full_like(outcome, 2), outcome)
                t_goal = torch.where(ended & (outcome == 1), torch.full_like(t_goal, (k + 1) * u.step_dt), t_goal)
                live &= ~ended
                ok = torch.zeros(n, dtype=torch.bool, device=dev)
            elif args.task == "Usv-HoldCourse-v0":
                t = mdp.course(u)
                e = torch.atan2(torch.sin(t[:, 1] - mdp.yaw(u)), torch.cos(t[:, 1] - mdp.yaw(u)))
                ok = ((s.lin_vel_body[:, 0] - t[:, 0]).abs() < 0.3) & (e.abs() < math.radians(10))
            elif refuel:
                ok = mdp.in_slot(u)
                if k >= steps - last:
                    sq_err += mdp.slot_errors(u)[0] ** 2
            elif args.task == "Usv-StationKeep-v0":
                ok = (mdp.station(u)[:, :2] - s.pos[:, :2]).norm(dim=-1) < 2.0
            else:
                ok = torch.zeros(n, dtype=torch.bool, device=dev)
                reached_max = torch.maximum(reached_max, u.waypoints_reached)
                if args.task == "Usv-PathFollow-v0":
                    xtrack += mdp.line_distance(u)                     # metres from the line (was nan: -log(x).sqrt())
            if k >= steps - last:
                good += ok.float()
    frac = good / last
    result = {"task": args.task, "policy": args.policy, "run": run, "sea_state": args.sea_state, "boats": n, "seed": args.seed}
    if args.task in ("Usv-Waypoints-v0", "Usv-PathFollow-v0"):
        k_total = u.waypoint_xy.shape[1]
        success = (reached_max >= k_total).float().mean().item() * 100
        result.update(success_pct=success, waypoints_reached_mean=reached_max.mean().item(), waypoints_total=k_total)
        extra = f"waypoints reached {reached_max.mean():.2f} of {k_total}"
        if args.task == "Usv-PathFollow-v0":
            result["cross_track_mean_m"] = (xtrack / steps).mean().item()
            extra += f", mean distance from the line {result['cross_track_mean_m']:.2f} m"
    elif transit:
        reached, crashed = outcome == 1, outcome == 2
        success = reached.float().mean().item() * 100
        eff = (straight / sailed.clamp_min(1e-6))[reached]
        fin = lambda x: x[torch.isfinite(x)]
        speed = (sailed / t_goal.clamp_min(1e-6))[reached]
        result.update(success_pct=success, collision_pct=crashed.float().mean().item() * 100,
                      mean_speed_ms=speed.mean().item() if reached.any() else float("nan"),
                      traffic_placed_mean=float(getattr(u, "_traffic_at_start", float("nan"))),
                      timeout_pct=(outcome == 0).float().mean().item() * 100,
                      min_clearance_m=fin(min_gap).mean().item(), min_traffic_gap_m=fin(min_traffic).mean().item(),
                      path_efficiency=eff.mean().item() if reached.any() else float("nan"),
                      time_to_goal_s=t_goal[reached].mean().item() if reached.any() else float("nan"))
        extra = (f"collisions {result['collision_pct']:.0f} %, timeouts {result['timeout_pct']:.0f} %, smallest clearance "
                 f"{result['min_clearance_m']:.2f} m, closest to traffic {result['min_traffic_gap_m']:.2f} m, path efficiency "
                 f"{result['path_efficiency']:.2f}, time to goal {result['time_to_goal_s']:.1f} s, mean speed "
                 f"{result['mean_speed_ms']:.2f} m/s, traffic boats {result['traffic_placed_mean']:.1f}")
    elif refuel:
        ok_boat = (frac >= 0.9) & ~failed
        success = ok_boat.float().mean().item() * 100
        rms = (sq_err / last).sqrt()
        result.update(success_pct=success, in_tolerance_pct=frac.mean().item() * 100, ended_early_pct=failed.float().mean().item() * 100,
                      rms_slot_error_m=rms.mean().item())
        extra = (f"time in tolerance (last {cfg.alongside.hold_s:.0f} s) {frac.mean() * 100:.0f} %, RMS slot error "
                 f"{rms.mean():.2f} m, ended early {failed.float().mean() * 100:.0f} %")
    else:
        need = 0.8 if args.task == "Usv-HoldCourse-v0" else 0.9
        success = (frac >= need).float().mean().item() * 100
        result.update(success_pct=success, in_tolerance_pct=frac.mean().item() * 100)
        extra = f"time in tolerance (last 10 s) {frac.mean() * 100:.0f} %"
        if args.task == "Usv-StationKeep-v0":
            result["final_distance_m"] = (mdp.station(u)[:, :2] - u.boat_state().pos[:, :2]).norm(dim=-1).mean().item()
            extra += f", final distance {result['final_distance_m']:.2f} m"
    sea = f" sea state {args.sea_state}" if args.sea_state is not None else ""
    ck = f" {args.checkpoint[:-3]}" if args.checkpoint else ""
    sea += (" wind" if args.wind else "") + (f" {args.tag}" if args.tag else "")
    result.update(sea_state=args.sea_state, wind=args.wind, width=args.width, traffic=args.traffic, tag=args.tag,
                  policy=args.policy, run=run, checkpoint=args.checkpoint)
    print(f"EVAL RESULT {args.task} {args.policy}{ck}{sea}: success {success:.1f} % of {n} boats; {extra}", flush=True)
    outdir = os.path.expanduser(args.out) if args.out else (os.path.join(run, "eval") if run else os.path.expanduser(f"~/eval/{args.task}"))
    os.makedirs(outdir, exist_ok=True)
    name = (f"result_{args.policy}{'_ss' + str(args.sea_state) if args.sea_state is not None else ''}"
            f"{'_' + args.checkpoint[:-3] if args.checkpoint else ''}{'_' + args.tag if args.tag else ''}.json")
    with open(os.path.join(outdir, name), "w") as f:
        json.dump(result, f, indent=1)
    env.close()
