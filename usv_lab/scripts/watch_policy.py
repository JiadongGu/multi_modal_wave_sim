"""Watch a policy learn: an Isaac window playing the newest checkpoint of a task, reloading as training writes more.

    DISPLAY=:0 ./isaaclab.sh -p <repo>/usv_lab/scripts/watch_policy.py --task Usv-Refuel-v0 --visualizer kit [--num_envs 4]
        [--sea_state 3] [--reload_s 60]
    ... --task Usv-Corridor-SS3-L14-v0 --checkpoint <run>/checkpoints/agent_57600.pt   # a fixed policy; channel drawn
    ... --camera                                                     # keep the boats' cameras; V looks through one

Runs beside training (its own small process, a few worlds), so training stays headless and full speed. Every
--reload_s seconds it looks for a newer checkpoint in the newest skrl run of the task and loads it; the window title
line in the terminal says which. The camera follows world 0's boat from behind and above, smoothed in the voyage
frame so the treadmill's jumps do not show. Episodes reset by themselves. Stop it with Ctrl+C (or close the window).

Keys (with the Isaac window focused): C switches between following the boat and a free camera (then the usual
viewport controls: right-drag to look, right-drag + W/A/S/D/Q/E to fly, middle-drag to pan, wheel to zoom, F to
frame the selection); N follows the next world's boat. --free starts with the free camera.

The task's target is drawn as an orange ring of beads at its "reached" radius, 1 m above the water, with a pole at
its centre: T2's goal, T1's slot (it moves with the tanker), the station-keeping spot, the current waypoint. Only
this viewer draws it: the training environment never has it, and the policy's observations are unchanged.
--no_marker leaves it out.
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
ours.add_argument("--task", default="Usv-Refuel-v0", help="any registered Usv task (its log folder comes from its agent yaml)")
ours.add_argument("--checkpoint", default=None, help="play this agent_*.pt and never reload (default: newest of the task)")
ours.add_argument("--camera", action="store_true", help="keep each boat's own camera (128 x 96, on the hull; the corridor "
                  "turns it off): V switches the view to the followed boat's camera and back")
ours.add_argument("--cam_res", type=int, nargs=2, default=None, help="with --camera: sensor width height (default 128 96)")
ours.add_argument("--cam_fov", type=float, default=0.0, help="with --camera: horizontal field of view [deg] (default ~47); "
                  "the vertical one follows from the image's aspect")
ours.add_argument("--cam_dump", type=float, default=0.0, help="with --camera: every this many seconds, save the followed "
                  "boat's camera image (what a policy would get) to ~/runs/cam/boat<k>.png")
ours.add_argument("--water", type=float, default=6000.0, help="drawn water patch [m] per boat (0: the task's 80 m); "
                  "graded like the videos, so the cameras see sea to the horizon, not the patch edge")
ours.add_argument("--stretch", type=float, default=5.5, help="graded water grid (water_visual.py): fine at the boat")
ours.add_argument("--plain", action="store_true", help="the old water look (default: plain + subtle foam, as the videos)")
ours.add_argument("--num_envs", type=int, default=4)
ours.add_argument("--sea_state", type=int, default=None)
ours.add_argument("--scenario", default=None, help="a ready-made scenario or a file (docs/SCENARIOS.md) in place of --sea_state")
ours.add_argument("--reload_s", type=float, default=60.0)
ours.add_argument("--eye", type=float, nargs=3, default=[-26.0, -16.0, 11.0], help="camera, boat heading frame [m]")
ours.add_argument("--aim", type=float, nargs=3, default=[8.0, 8.0, 0.0])
ours.add_argument("--free", action="store_true", help="start with the free camera (C toggles)")
ours.add_argument("--picture_only", action="store_true", help="hide Isaac's side panels (shown by default)")
ours.add_argument("--no_marker", action="store_true", help="do not draw the task's target")
ours.add_argument("--traffic_level", type=int, default=None,
                  help="T2: play at this traffic curriculum level (0 = no boats ... 4 = the full task, the default)")
ours.add_argument("--treadmill", action="store_true",
                  help="keep the treadmill (off in the viewer: it shifts each world back ~10 m every few seconds, which a "
                       "free camera shows as everything jumping)")
ours.add_argument("--boat", default=None, help="a boat of boats/ or a boat file (docs/BOATS.md); default: our ASV")
mine, rest = ours.parse_known_args()
parser = argparse.ArgumentParser(parents=[ours])
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = [sys.argv[0], *rest]
for k, v in vars(mine).items():
    setattr(args, k, v)

world = None
if args.scenario:
    from usv_core import scenario
    world = scenario.load(args.scenario)
    os.environ["USV_BOW"] = scenario.usv_bow(world)              # read when the tasks are imported, just below
os.environ.setdefault("USV_HULL_VISUAL", "asv_full")             # the detailed boat: few are drawn here
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import usv_lab.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from usv_lab.boats import policy_note, with_boat  # noqa: E402

launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, agent_cfg = resolve_task_config(args.task, "skrl_cfg_entry_point")
sys.argv = launcher_argv
# the task's training log folder, read now: the runner below points the agent's own folder at logs/skrl/watch
EXP = agent_cfg["agent"]["experiment"].get("directory") or EXPERIMENT.get(args.task, "")
cfg.scene.num_envs = args.num_envs
cfg.draw_water_envs = args.num_envs
cfg.random_episode_start = False
if args.camera and getattr(cfg.scene, "top_cam", "absent") is None:
    import copy
    from usv_lab.tasks.usv_env_cfg import UsvSceneCfg
    f = UsvSceneCfg.__dataclass_fields__["top_cam"]                  # the boat camera every scene declares by default
    cfg.scene.top_cam = f.default_factory() if callable(f.default_factory) else copy.deepcopy(f.default)
    if hasattr(args, "enable_cameras"):
        args.enable_cameras = True
    if args.cam_res:
        cfg.scene.top_cam.width, cfg.scene.top_cam.height = args.cam_res
    if args.cam_fov:                                                 # pinhole: f = aperture / (2 tan(fov / 2))
        sp = cfg.scene.top_cam.spawn
        sp.focal_length = sp.horizontal_aperture / (2 * math.tan(math.radians(args.cam_fov) / 2))
        print(f"WATCH camera {cfg.scene.top_cam.width} x {cfg.scene.top_cam.height}, {args.cam_fov:.0f} deg wide "
              f"(focal {sp.focal_length:.2f} mm)", flush=True)
if not args.plain:
    cfg.water_foam = dict(accel=0.45, span=0.2, alpha=0.55)            # the videos' look (render only)
if not args.treadmill:
    # The treadmill keeps training's numbers small; 4 worlds over one episode (< ~150 m) do not need it. Worlds 1 km
    # apart so a boat never sails into a neighbour's tile; the drawn water follows its boat either way.
    cfg.recenter_radius = 400.0
    cfg.scene.env_spacing = 1000.0
if args.water:                                                      # as video_transit.py: visual only
    cfg.water_patch_size = args.water
    cfg.water_stretch = args.stretch
    cfg.water_resolution = 600 if args.stretch > 0 else max(cfg.water_resolution, int(args.water))
    cfg.scene.env_spacing = max(cfg.scene.env_spacing, args.water + 1000.0)   # neighbours' patches never overlap
if getattr(cfg, "curriculum", None) is not None:
    cfg.curriculum = None
if args.sea_state is not None:
    from usv_core import sea_state
    cfg.sea = sea_state(args.sea_state)
cfg = with_boat(cfg, args.boat)
if world is not None:
    from usv_lab.tasks.usv_manager_env_cfg import with_scenario
    own = cfg.scene.top_cam
    cfg = with_scenario(cfg, world, camera=not args.camera)
    if args.camera:                                                  # --camera chose one already
        cfg.scene.top_cam = own
    elif world.boat.camera != "off":
        args.enable_cameras = True
if args.traffic_level is not None and getattr(cfg, "traffic", None) is not None and cfg.traffic.levels:
    lo, hi, cpa_lo, cpa_hi = cfg.traffic.levels[max(0, min(args.traffic_level, len(cfg.traffic.levels) - 1))]
    cfg.traffic.count, cfg.traffic.cpa = (int(lo), int(hi)), (cpa_lo, cpa_hi)    # every world at that level


def newest_checkpoint():
    if args.checkpoint:
        return os.path.expanduser(args.checkpoint)
    runs = sorted(glob.glob(os.path.expanduser(f"~/IsaacLab/logs/skrl/{EXP}/*/")))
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
    view = {"follow": not args.free, "world": 0, "boat_cam": False}

    def set_view_camera():                                  # the viewport looks through the boat camera, or the chase one
        try:
            from omni.kit.viewport.utility import get_active_viewport
            vp = get_active_viewport()
            if "screen_res" not in view:
                view["screen_res"] = tuple(vp.resolution)               # the viewport's own render size, to restore
            vp.camera_path = (f"/World/envs/env_{view['world']}/Boat/top_cam" if view["boat_cam"]
                              else "/OmniverseKit_Persp")
            # through the boat camera the viewport renders at the sensor's own size, so what shows is what a policy
            # gets (enlarged); otherwise Kit would render that camera at full screen resolution
            cam = cfg.scene.top_cam
            vp.resolution = (cam.width, cam.height) if view["boat_cam"] else view["screen_res"]
        except Exception as err:                            # cosmetics: never stop the viewer for them
            print(f"WATCH could not switch the view camera: {err}", flush=True)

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
                if view["boat_cam"]:
                    set_view_camera()
            elif event.input.name == "V" and args.camera:
                view["boat_cam"] = not view["boat_cam"]
                set_view_camera()
                print(f"WATCH view: {'boat ' + str(view['world']) + ' camera' if view['boat_cam'] else 'chase camera'}",
                      flush=True)
        if changed:
            view["reset"] = True
        return True

    if args.picture_only:                                  # just the picture
        try:
            import omni.ui as ui
            for name in ("Stage", "Layer", "Property", "Content", "Console", "Render Settings", "IsaacLab"):
                ui.Workspace.show_window(name, False)
        except Exception as err:                           # panels are cosmetics: never stop the viewer for them
            print(f"WATCH could not hide the panels: {err}", flush=True)
    # the target marker: (xy [N, 2] voyage frame, ring radius [m]) per task, or None
    def target(env):
        from usv_lab import mdp
        if args.task.startswith("Usv-Transit") or getattr(env.cfg, "corridor", None) is not None:
            mdp.goal_distance(env)                                     # creates the goal buffers if needed
            return env.goal_xy, env.cfg.transit.reach_radius
        if args.task.startswith("Usv-Refuel"):
            return mdp.slot(env)[:, :2], env.cfg.alongside.tolerance
        if args.task == "Usv-StationKeep-v0":
            return mdp.station(env)[:, :2], 2.0
        if args.task in ("Usv-Waypoints-v0", "Usv-PathFollow-v0"):
            pts, idx = mdp.waypoints(env)
            rows = torch.arange(env.num_envs, device=env.device)
            return pts[rows, idx.clamp(max=pts.shape[1] - 1)], 4.0
        return None

    marker = None
    if not args.no_marker and target(u) is not None:
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        orange = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.45, 0.0), emissive_color=(0.6, 0.25, 0.0))
        marker = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/task_target", markers={
            "bead": sim_utils.SphereCfg(radius=0.35, visual_material=orange),
            "pole": sim_utils.CylinderCfg(radius=0.12, height=6.0, axis="Z", visual_material=orange)}))
        BEADS = 16
        ring = torch.stack([torch.cos(torch.arange(BEADS) * 2 * math.pi / BEADS),
                            torch.sin(torch.arange(BEADS) * 2 * math.pi / BEADS)], -1).to(u.device)       # [B, 2]
        kinds = torch.tensor([0] * BEADS + [1], device=u.device).repeat(u.num_envs)

    def draw_target():
        xy, radius = target(u)
        plot = u.scene.env_origins[:, :2] + xy - u.sea_offset[:, :2]                    # [N, 2] world
        z0 = u.scene.env_origins[:, 2:3]
        beads = torch.cat([plot[:, None] + radius * ring[None], (z0 + 1.0)[:, None].expand(-1, BEADS, 1)], -1)
        pole = torch.cat([plot, z0 + 3.0], -1)[:, None]                                  # centre 3 m up: 0-6 m
        marker.visualize(translations=torch.cat([beads, pole], 1).reshape(-1, 3), marker_indices=kinds)

    shapes = None
    if getattr(cfg, "corridor", None) is not None:           # the channel: drawn from the physics' own shape table
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
        from usv_core.world import BOX, CAPSULE
        grey = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3))
        brown = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.28, 0.15))
        yellow = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.8, 0.1))
        shapes = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/corridor", markers={
            "wall": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=grey),
            "box": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=brown),
            "post": sim_utils.CylinderCfg(radius=1.0, height=1.0, axis="Z", visual_material=yellow)}))

    def draw_shapes():                                     # same as video_transit.py
        o = u.objects
        a, b, r, top = o.a, o.b, o.radius, o.top
        seg = b - a
        cap, box = o.kind == CAPSULE, o.kind == BOX
        centre = torch.where(cap[..., None], a + seg / 2, a)
        yaw = torch.where(cap, torch.atan2(seg[..., 1], seg[..., 0]), torch.where(box, o.yaw, torch.zeros_like(o.yaw)))
        h = top.clamp_min(0.3) + 1.0
        sx = torch.where(cap, seg.norm(dim=-1) + 2 * r, torch.where(box, 2 * b[..., 0], r))
        sy = torch.where(cap, 2 * r, torch.where(box, 2 * b[..., 1], r))
        z0 = u.scene.env_origins[:, None, 2]
        z = torch.where(o.active, z0 + h / 2 - 1.0, z0 - 100.0)
        xy = u.scene.env_origins[:, None, :2] + centre - u.sea_offset[:, None, :2]
        zero = torch.zeros_like(yaw)
        quat = torch.stack([zero, zero, torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)
        idx = torch.where(cap, 0, torch.where(box, 1, 2))
        shapes.visualize(translations=torch.cat([xy, z[..., None]], -1).reshape(-1, 3), orientations=quat.reshape(-1, 4),
                         scales=torch.stack([sx, sy, h], -1).reshape(-1, 3), marker_indices=idx.reshape(-1))

    keyboard_in = carb.input.acquire_input_interface()
    keyboard = omni.appwindow.get_default_app_window().get_keyboard()
    keyboard_sub = keyboard_in.subscribe_to_keyboard_events(keyboard, on_key)
    print("WATCH keys: C = follow / free camera, N = next world" + (", V = boat camera / chase" if args.camera else ""),
          flush=True)
    while True:
        now = time.time()
        if now - last_check > args.reload_s:
            last_check = now
            ckpt = newest_checkpoint()
            if ckpt and ckpt != loaded:
                runner.agent.load(ckpt)
                if policy_note(cfg, os.path.dirname(os.path.dirname(ckpt))):
                    print(policy_note(cfg, os.path.dirname(os.path.dirname(ckpt))), flush=True)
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
            if marker is not None:
                draw_target()
            if shapes is not None:
                draw_shapes()
            if args.camera and args.cam_dump and now - view.get("dumped", 0.0) > args.cam_dump:
                view["dumped"] = now
                try:
                    import imageio.v2 as imageio
                    rgb = u.scene["top_cam"].data.output["rgb"][view["world"], ..., :3].cpu().numpy()
                    os.makedirs(os.path.expanduser("~/runs/cam"), exist_ok=True)
                    imageio.imwrite(os.path.expanduser(f"~/runs/cam/boat{view['world']}.png"), rgb)
                except Exception as err:                    # a viewer extra: report, never stop
                    print(f"WATCH camera dump failed: {err}", flush=True)
            if view.pop("reset", False):
                focus, heading = None, None                                 # re-centre on the chosen boat
            if not view["follow"] or view["boat_cam"]:
                # set_camera_view moves whatever camera the viewport looks through: with V on that is the boat's own
                # camera (a child of the hull), which it would drag away and leave broken (16 Dec: flat grey images)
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
