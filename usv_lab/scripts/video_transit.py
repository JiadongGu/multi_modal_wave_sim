"""Video of a trained Usv-Transit-v0 (T2) or Usv-Corridor-v0 policy: the boat crosses to its goal past obstacles and
traffic, in waves. On the corridor the channel's shapes (quay walls, moored boats, piles, buoys; physics and lidar only,
no bodies) are drawn as markers: grey walls, brown boxes, yellow posts.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/video_transit.py --checkpoint <skrl run>/checkpoints/agent_N.pt
        [--label "PPO v4"] [--sea_state 3] [--worlds 6] [--seconds 75] [--res 640 360] [--seed 11]
        [--out ~/videos/transit.mp4] [--eye -30 -18 28] [--aim 20 0 0] [--speedup 1] [--task Usv-Corridor-v0]

Full task, as eval_task.py scores it: curriculum off, same seed, deterministic mean actions. One camera per world,
behind and above the boat, framed along that world's start-to-goal direction (--eye / --aim in that frame,
relative to the boat; smoothed in the voyage frame so the treadmill's jumps do not show). The goal is drawn as an
orange ring at its reach radius. When a world's first episode ends (goal, collision or time-out) its picture
freezes with the outcome; the clip ends when every world has ended or after --seconds.
Writes one clip per world (<out stem>_world<i>.mp4) and a grid of all worlds (--out), and prints each outcome.
"""

import argparse
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--checkpoint", required=True, help="skrl checkpoint file (agent_N.pt)")
ours.add_argument("--label", default="")
ours.add_argument("--sea_state", type=int, default=3)
ours.add_argument("--scenario", default=None, help="a ready-made scenario or a file (docs/SCENARIOS.md) in place of --sea_state, "
                  "--period, --wind and --seed; its camera is left out (this script has its own)")
ours.add_argument("--worlds", type=int, default=6)
ours.add_argument("--seconds", type=float, default=75.0)
ours.add_argument("--res", type=int, nargs=2, default=[640, 360])
ours.add_argument("--seed", type=int, default=11)
ours.add_argument("--out", default=os.path.expanduser("~/videos/transit.mp4"))
ours.add_argument("--eye", type=float, nargs=3, default=[-30.0, -18.0, 28.0])
ours.add_argument("--aim", type=float, nargs=3, default=[20.0, 0.0, 0.0])
ours.add_argument("--speedup", type=int, default=1)
ours.add_argument("--spacing", type=float, default=7000.0, help="world spacing [m] (0: the task's); neighbours out of "
                  "shot, and more than --water so the patches never overlap")
ours.add_argument("--water", type=float, default=6000.0, help="drawn water patch [m] (0: the task's); with --stretch it "
                  "reaches the horizon")
ours.add_argument("--plain", action="store_true", help="the old look (same as --look plain)")
ours.add_argument("--look", default="plain_foam", choices=["plain", "plain_foam", "sky", "sky_mat", "sky_foam", "full"],
                  help="render-only look: sky picture, water material, foam (see LOOKS)")
ours.add_argument("--stretch", type=float, default=5.5, help="graded water grid (water_visual.py): ~0.7 m cells at the "
                  "boat, ~55 m at a 6 km patch's edge (600 x 600); 0: even cells")
ours.add_argument("--period", type=float, nargs=2, default=None, help="peak period range [s] (default: the sea state's "
                  "open-ocean table); e.g. 4 6 for a fetch-limited harbour chop")
ours.add_argument("--wind", action="store_true", help="a wind sea (sea_state(code, period='wind')): ECKV-consistent chop")
ours.add_argument("--band", type=float, default=0.0, help="highest wave frequency as a multiple of the peak (default 3)")
ours.add_argument("--waves", type=int, default=0, help="wave components (default 32)")
ours.add_argument("--busy", action="store_true", help="corridor: the top of the task's ranges (6 traffic boats, 4-5 "
                  "fairway intrusions): more to dodge")
ours.add_argument("--lidar_height", type=float, default=None, help="corridor lidar height above the calm waterline "
                  "[m]; use the height the policy trained with (1.4 before 10 Dec, 0.6 after)")
ours.add_argument("--task", default="Usv-Transit-v0", help="any registered Usv-Transit*/Usv-Corridor* task; must match the checkpoint's observations (e.g. Usv-Corridor-VOP-Both-v0 for a safe-speed-map policy)")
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
    args.seed = world.run.seed
os.environ.setdefault("USV_HULL_VISUAL", "asv_full")             # the detailed boat: few are drawn here
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import usv_lab.tasks  # noqa: E402,F401
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

TASK = args.task
launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, agent_cfg = resolve_task_config(TASK, "skrl_cfg_entry_point")
sys.argv = launcher_argv
cfg.scene.num_envs = args.worlds
cfg.draw_water_envs = args.worlds
cfg.seed = cfg.sea_seed = args.seed
cfg.random_episode_start = False
cfg.curriculum = None                                        # the full task, as the evaluation
LOOKS = {   # render-only looks to compare (10 Dec): sky picture, water material, foam
    "plain": dict(sky=False, mat=None, foam=False),
    "sky": dict(sky=True, mat=None, foam=False),
    "sky_mat": dict(sky=True, mat=0.06, foam=False),
    "sky_foam": dict(sky=True, mat=None, foam=dict(accel=0.45, span=0.2, alpha=0.55)),
    "plain_foam": dict(sky=False, mat=None, foam=dict(accel=0.45, span=0.2, alpha=0.55)),   # Jiadong's pick, 10 Dec
    "full": dict(sky=True, mat=0.06, foam=True),
}
look = LOOKS["plain" if args.plain else args.look]          # render-only (sky.py, water_visual.py)
if look["sky"]:
    from usv_lab.tasks.sky import SkyCfg
    cfg.sky = SkyCfg(seed=args.seed % 97)
cfg.water_roughness, cfg.water_foam = look["mat"], look["foam"]
if args.lidar_height is not None and getattr(cfg, "lidar", None) is not None:
    m = cfg.lidar.mount
    cfg.lidar.mount = (m[0], m[1], args.lidar_height + 0.1)            # COM_BELOW_WATER (corridor_cfg.py)
if args.busy and getattr(cfg, "corridor", None) is not None:
    cfg.corridor.traffic.count = (cfg.corridor.traffic.count[1],) * 2
    cfg.corridor.channel.intrusions = (max(cfg.corridor.channel.intrusions[1] - 1, 0), cfg.corridor.channel.intrusions[1])
if args.spacing:                                             # visual only: physics runs in each world's voyage frame
    cfg.scene.env_spacing = args.spacing
if args.water:
    cfg.water_patch_size = args.water
    cfg.water_stretch = args.stretch
    cfg.water_resolution = 600 if args.stretch > 0 else max(cfg.water_resolution, int(args.water))
from usv_core import sea_state  # noqa: E402
cfg.sea = (sea_state(args.sea_state, period="wind") if args.wind else
           sea_state(args.sea_state, period=tuple(args.period)) if args.period else sea_state(args.sea_state))
import dataclasses  # noqa: E402
if args.band:
    cfg.sea = dataclasses.replace(cfg.sea, band_hi=args.band)
if args.waves:
    cfg.sea = dataclasses.replace(cfg.sea, num_waves=args.waves)
if world is not None:
    from usv_lab.tasks.usv_manager_env_cfg import with_scenario
    cfg = with_scenario(cfg, world, camera=False)
cfg.scene.shot = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Shot", update_period=0.0, width=args.res[0], height=args.res[1], data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=16.0, clipping_range=(0.1, 8000.0)),
    offset=CameraCfg.OffsetCfg(pos=(-30.0, -18.0, 28.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
)
EYE = torch.tensor(args.eye)                                 # start-to-goal frame, relative to the boat
AIM = torch.tensor(args.aim)
OUTCOME = {1: ("GOAL REACHED", (90, 220, 90)), 2: ("COLLISION", (240, 80, 70)), 3: ("TIME OUT", (240, 200, 60))}

with launch_simulation(cfg, args):
    import imageio
    import numpy as np
    from PIL import Image, ImageDraw

    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from skrl.utils.runner.torch import Runner

    from usv_lab import mdp

    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    ckpt = os.path.expanduser(args.checkpoint)
    if ckpt.startswith("latest:"):                           # latest:<experiment>[:k]: the k-th newest run's newest checkpoint
        import glob as _glob
        _, exp, *k = ckpt.split(":")
        runs = sorted(_glob.glob(os.path.expanduser(f"~/IsaacLab/logs/skrl/{exp}/*/")))
        run_dir = runs[-1 - (int(k[0]) if k else 0)]
        cks = _glob.glob(os.path.join(run_dir, "checkpoints", "agent_*.pt"))
        ckpt = max(cks, key=lambda p: int(os.path.basename(p)[6:-3]))
    run = os.path.dirname(os.path.dirname(ckpt))
    wrapped = SkrlVecEnvWrapper(env, ml_framework="torch")
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0, directory=os.path.join(run, "video"))
    runner = Runner(wrapped, agent_cfg)
    runner.agent.load(ckpt)
    runner.agent.enable_training_mode(False, apply_to_models=True)
    print(f"VIDEO policy {ckpt}", flush=True)
    obs, _ = wrapped.reset()
    shot = u.scene["shot"]

    orange = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.45, 0.0), emissive_color=(0.6, 0.25, 0.0))
    marker = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/task_target", markers={
        "bead": sim_utils.SphereCfg(radius=0.35, visual_material=orange),
        "pole": sim_utils.CylinderCfg(radius=0.12, height=6.0, axis="Z", visual_material=orange)}))
    BEADS = 16
    ring = torch.stack([torch.cos(torch.arange(BEADS) * 2 * math.pi / BEADS),
                        torch.sin(torch.arange(BEADS) * 2 * math.pi / BEADS)], -1).to(dev)
    kinds = torch.tensor([0] * BEADS + [1], device=dev).repeat(n)
    radius = cfg.transit.reach_radius

    def draw_goal():
        plot = u.scene.env_origins[:, :2] + u.goal_xy - u.sea_offset[:, :2]
        z0 = u.scene.env_origins[:, 2:3]
        beads = torch.cat([plot[:, None] + radius * ring[None], (z0 + 1.0)[:, None].expand(-1, BEADS, 1)], -1)
        pole = torch.cat([plot, z0 + 3.0], -1)[:, None]
        marker.visualize(translations=torch.cat([beads, pole], 1).reshape(-1, 3), marker_indices=kinds)

    shapes = None
    if getattr(cfg, "corridor", None) is not None:           # the channel: drawn from the physics' own shape table
        from usv_core.world import BOX, CAPSULE, CIRCLE
        grey = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3))
        brown = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.28, 0.15))
        yellow = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.8, 0.1))
        shapes = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/corridor", markers={
            "wall": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=grey),
            "box": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=brown),
            "post": sim_utils.CylinderCfg(radius=1.0, height=1.0, axis="Z", visual_material=yellow)}))

    def draw_shapes():
        o = u.objects
        a, b, r, top = o.a, o.b, o.radius, o.top                              # [N, S, ...] voyage frame
        seg = b - a
        cap = o.kind == CAPSULE
        box = o.kind == BOX
        centre = torch.where(cap[..., None], a + seg / 2, a)
        yaw = torch.where(cap, torch.atan2(seg[..., 1], seg[..., 0]), torch.where(box, o.yaw, torch.zeros_like(o.yaw)))
        h = top.clamp_min(0.3) + 1.0                                        # 1 m below the waterline
        sx = torch.where(cap, seg.norm(dim=-1) + 2 * r, torch.where(box, 2 * b[..., 0], r))
        sy = torch.where(cap, 2 * r, torch.where(box, 2 * b[..., 1], r))
        z0 = u.scene.env_origins[:, None, 2]
        z = torch.where(o.active, z0 + h / 2 - 1.0, z0 - 100.0)
        xy = u.scene.env_origins[:, None, :2] + centre - u.sea_offset[:, None, :2]
        zero = torch.zeros_like(yaw)
        quat = torch.stack([zero, zero, torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)                 # (x, y, z, w)
        idx = torch.where(cap, 0, torch.where(box, 1, 2))
        shapes.visualize(translations=torch.cat([xy, z[..., None]], -1).reshape(-1, 3), orientations=quat.reshape(-1, 4),
                         scales=torch.stack([sx, sy, h], -1).reshape(-1, 3), marker_indices=idx.reshape(-1))

    mdp.goal_distance(u)                                     # goal buffers exist
    d0 = u.goal_xy - u.boat_state().pos[:, :2]
    psi = torch.atan2(d0[:, 1], d0[:, 0])                    # start-to-goal heading per world: the shot's frame
    c, s = torch.cos(psi), torch.sin(psi)
    rot = lambda v: torch.stack([c * v[0] - s * v[1], s * v[0] + c * v[1], torch.full_like(c, float(v[2]))], -1)

    os.makedirs(os.path.dirname(os.path.expanduser(args.out)), exist_ok=True)
    out = os.path.expanduser(args.out)
    stem = os.path.splitext(out)[0]
    fps = round(1 / u.step_dt)
    writers = [imageio.get_writer(f"{stem}_world{i}.mp4", fps=fps, codec="libx264", quality=8, macro_block_size=4)
               for i in range(n)]
    grid_w = imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=4)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    live = torch.ones(n, dtype=torch.bool, device=dev)
    outcome = [0] * n
    frozen = [None] * n                                      # last picture before the episode ended
    last = [None] * n
    held = [0] * n
    gap =torch.full((n,), float("inf"), device=dev)
    focus = None
    turned = torch.zeros(n, device=dev)                      # [rad] heading change while live: how much it swerved
    steps = int(args.seconds / u.step_dt)
    for k in range(steps):
        with torch.inference_mode():
            pre_goal = mdp.goal_distance(u).clone()
            pre_gap = mdp.nearest_gap(u).clone()
            act = runner.agent.act(obs, wrapped.state(), timestep=0, timesteps=0)
            obs, _, term, trunc, _ = wrapped.step(act[-1].get("mean_actions", act[0]))
            ended = live & (term.reshape(-1).bool() | trunc.reshape(-1).bool())
            if bool(ended.any()):
                tm = u.termination_manager
                hit = tm.get_term("hit_obstacle") | tm.get_term("hit_traffic")
                for i in ended.nonzero().flatten().tolist():
                    outcome[i] = 2 if bool(hit[i]) else (1 if bool(tm.get_term("goal_reached")[i]) else 3)
                    frozen[i] = last[i]
                live &= ~ended
            gap = torch.where(live, pre_gap, gap)
            turned += live.float() * u.boat_state().ang_vel[:, 2].abs() * u.step_dt
            draw_goal()
            if shapes is not None:
                draw_shapes()
            ego = u.boat_state()
            mid = ego.pos.clone()
            mid[:, 2] = 0.0
            focus = mid if focus is None else torch.where(live[:, None], focus + 0.05 * (mid - focus), focus)
            plot = focus - u.sea_offset
            origin = u.scene.env_origins
            shot.set_world_poses_from_view(origin + plot + rot(EYE.to(dev)), origin + plot + rot(AIM.to(dev)))
        if k % args.speedup and bool(live.any()):
            continue
        u.sim.render()
        shot.update(u.step_dt, force_recompute=True)
        rgb = shot.data.output["rgb"]
        rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].to(torch.uint8).cpu().numpy()
        tiles = []
        for i in range(n):
            if outcome[i] and frozen[i] is not None:
                img = frozen[i].copy()
                text, colour = OUTCOME[outcome[i]]
                draw = ImageDraw.Draw(img)
                draw.rectangle([0, img.height - 40, img.width, img.height], fill=(0, 0, 0))
                draw.text((12, img.height - 28), text, fill=colour)
            else:
                img = Image.fromarray(rgb[i])
                draw = ImageDraw.Draw(img)
                draw.rectangle([0, 0, img.width, 34], fill=(0, 0, 0))
                draw.text((10, 4), f"{args.label}   world {i}   {args.scenario or f'sea state {args.sea_state}'}"
                                   f"{' (wind sea)' if args.wind else f' (Tp {args.period[0]:g}-{args.period[1]:g} s)' if args.period else ''}"
                                   f"{f'   {args.speedup}x' if args.speedup > 1 else ''}", fill=(255, 255, 255))
                draw.text((10, 19), f"t = {k * u.step_dt:5.1f} s   to goal {float(pre_goal[i]):5.1f} m   "
                                    f"nearest {float(gap[i]):5.1f} m", fill=(255, 255, 255))
                last[i] = img
            if live[i] or held[i] < fps * 2:                 # each world's clip ends 2 s after its outcome
                writers[i].append_data(np.asarray(img))
                held[i] += 0 if live[i] else 1
            tiles.append(img)
        sheet = Image.new("RGB", (cols * args.res[0], rows * args.res[1]))
        for i, img in enumerate(tiles):
            sheet.paste(img, ((i % cols) * args.res[0], (i // cols) * args.res[1]))
        grid_w.append_data(np.asarray(sheet))
        if not bool(live.any()):
            for _ in range(fps * 2):                         # hold the final sheet for 2 s
                grid_w.append_data(np.asarray(sheet))
            break
    for w in writers:
        w.close()
    grid_w.close()
    names = {0: "still running", 1: "goal", 2: "collision", 3: "time-out"}
    print(f"VIDEO saved {out} ({args.label}, {args.scenario or f'sea state {args.sea_state}'}, seed {args.seed}); outcomes "
          f"{[names[o] for o in outcome]}; turned (deg) {[round(math.degrees(t)) for t in turned.tolist()]}", flush=True)
    env.close()
