"""Watch a policy learn: an Isaac window playing the newest checkpoint of a task, reloading as training writes more.

    DISPLAY=:0 ./isaaclab.sh -p <repo>/usv_lab/scripts/watch_policy.py --task Usv-Refuel-v0 --visualizer kit [--num_envs 4]
        [--sea_state 3] [--reload_s 60]

Runs beside training (its own small process, a few worlds), so training stays headless and full speed. Every
--reload_s seconds it looks for a newer checkpoint in the newest skrl run of the task and loads it; the window title
line in the terminal says which. The camera follows world 0's boat from behind and above, smoothed in the voyage
frame so the treadmill's jumps do not show. Episodes reset by themselves. Stop it with Ctrl+C (or close the window).

Keys (with the Isaac window focused): C switches between following the boat and a free camera (then the usual
viewport controls: right-drag to look, right-drag + W/A/S/D/Q/E to fly, middle-drag to pan, wheel to zoom, F to
frame the selection); N follows the next world's boat. --free starts with the free camera.
tools/lab/watch.sh starts it on the lab's own screen.
"""

import argparse
import glob
import math
import os
import sys
import time

from isaaclab.app import add_launcher_args, launch_simulation

EXPERIMENT = {"Usv-HoldCourse-v0": "usv_hold_course", "Usv-StationKeep-v0": "usv_station_keep",
              "Usv-Waypoints-v0": "usv_waypoints", "Usv-PathFollow-v0": "usv_path_follow", "Usv-Refuel-v0": "usv_refuel",
              "Usv-Refuel-Residual-v0": "usv_refuel_residual", "Usv-Transit-v0": "usv_transit"}

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--task", default="Usv-Refuel-v0", choices=sorted(EXPERIMENT))
ours.add_argument("--num_envs", type=int, default=4)
ours.add_argument("--sea_state", type=int, default=None)
ours.add_argument("--reload_s", type=float, default=60.0)
ours.add_argument("--eye", type=float, nargs=3, default=[-26.0, -16.0, 11.0], help="camera, boat heading frame [m]")
ours.add_argument("--aim", type=float, nargs=3, default=[8.0, 8.0, 0.0])
ours.add_argument("--free", action="store_true", help="start with the free camera (C toggles)")
ours.add_argument("--panels", action="store_true", help="keep Isaac's side panels (hidden by default: picture only)")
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

launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, agent_cfg = resolve_task_config(args.task, "skrl_cfg_entry_point")
sys.argv = launcher_argv
cfg.scene.num_envs = args.num_envs
cfg.draw_water_envs = args.num_envs
cfg.random_episode_start = False
if getattr(cfg, "curriculum", None) is not None:
    cfg.curriculum = None
if args.sea_state is not None:
    from usv_core import sea_state
    cfg.sea = sea_state(args.sea_state)


def newest_checkpoint():
    runs = sorted(glob.glob(os.path.expanduser(f"~/IsaacLab/logs/skrl/{EXPERIMENT[args.task]}/*/")))
    for run in reversed(runs):
        ckpts = glob.glob(os.path.join(run, "checkpoints", "agent_*.pt"))
        if ckpts:
            return max(ckpts, key=lambda p: (os.path.getmtime(p), int(os.path.basename(p)[6:-3])))
    return None


with launch_simulation(cfg, args):
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from skrl.utils.runner.torch import Runner

    from usv_core import yaw_of

    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    wrapped = SkrlVecEnvWrapper(env, ml_framework="torch")
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0,
                                            directory=os.path.expanduser("~/IsaacLab/logs/skrl/watch"))
    runner = Runner(wrapped, agent_cfg)
    runner.agent.enable_training_mode(False, apply_to_models=True)
    loaded, last_check = None, 0.0
    obs, _ = wrapped.reset()
    eye_b, aim_b = torch.tensor(args.eye, device=u.device), torch.tensor(args.aim, device=u.device)
    focus, heading = None, None
    view = {"follow": not args.free, "world": 0}

    import carb.input
    import omni.appwindow

    def on_key(event, *_):
        changed = False
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input.name == "C":
                view["follow"] = not view["follow"]
                changed = True
                print(f"WATCH camera: {'following world ' + str(view['world']) if view['follow'] else 'free'}", flush=True)
            elif event.input.name == "N":
                view["world"] = (view["world"] + 1) % u.num_envs
                changed = True
                print(f"WATCH camera: following world {view['world']}", flush=True)
        if changed:
            view["reset"] = True
        return True

    if not args.panels:                                    # a tiled window: just the picture
        try:
            import omni.ui as ui
            for name in ("Stage", "Layer", "Property", "Content", "Console", "Render Settings", "IsaacLab"):
                ui.Workspace.show_window(name, False)
        except Exception as err:                           # panels are cosmetics: never stop the viewer for them
            print(f"WATCH could not hide the panels: {err}", flush=True)
    keyboard_in = carb.input.acquire_input_interface()
    keyboard = omni.appwindow.get_default_app_window().get_keyboard()
    keyboard_sub = keyboard_in.subscribe_to_keyboard_events(keyboard, on_key)
    print("WATCH keys: C = follow / free camera, N = next world", flush=True)
    while True:
        now = time.time()
        if now - last_check > args.reload_s:
            last_check = now
            ckpt = newest_checkpoint()
            if ckpt and ckpt != loaded:
                runner.agent.load(ckpt)
                runner.agent.enable_training_mode(False, apply_to_models=True)
                loaded = ckpt
                print(f"WATCH {args.task}: playing {ckpt}", flush=True)
            elif not ckpt:
                print(f"WATCH {args.task}: no checkpoint yet, actions are zero", flush=True)
        with torch.inference_mode():
            if loaded:
                out = runner.agent.act(obs, wrapped.state(), timestep=0, timesteps=0)
                actions = out[-1].get("mean_actions", out[0])
            else:
                actions = torch.zeros(u.num_envs, 2, device=u.device)
            obs, _, _, _, _ = wrapped.step(actions)
            if view.pop("reset", False):
                focus, heading = None, None                                 # re-centre on the chosen boat
            if not view["follow"]:
                continue
            w = view["world"]
            s = u.boat_state()
            p = s.pos[w].clone()
            p[2] = 0.0
            focus = p if focus is None else focus + 0.05 * (p - focus)            # voyage frame, ~0.7 s smoothing
            psi = float(yaw_of(s.quat[w:w + 1])[0])
            h = torch.tensor([math.cos(psi), math.sin(psi)])
            heading = h if heading is None else heading + 0.02 * (h - heading)    # ~1.7 s: no swing with each wave
            c, sn = (heading / heading.norm()).tolist()
            rot = lambda v: torch.stack([c * v[0] - sn * v[1], sn * v[0] + c * v[1], v[2]])
            base = u.scene.env_origins[w] + focus - u.sea_offset[w]                 # back to that world's plot frame
            u.sim.set_camera_view(eye=(base + rot(eye_b)).tolist(), target=(base + rot(aim_b)).tolist())
    env.close()
