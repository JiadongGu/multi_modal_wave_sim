"""Top-down pictures of the corridor lidar's line of sight: every beam drawn in the Isaac scene from the lidar to where
it stopped, then photographed from straight above.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/lidar_los.py [--sea_state 4] [--wind] [--worlds 4] [--seconds 20]
        [--checkpoint <agent_N.pt>] [--lidar_height 0.6] [--height 110] [--out ~/videos/lidar_los_ss4.png]

Beams (the corridor lidar: 40 level beams, 60 m) as thin bars, drawn just above the tallest shape so none hides behind
one (the beams themselves run at the lidar's height), coloured by what stopped them:
red an obstacle, orange a traffic boat, blue the water (a wave crest), grey nothing within range; a dot at each end.
The boat sails `--seconds` first (the trained policy if --checkpoint, else straight at 2.5 m/s with zero turn), so the
picture shows it mid-channel among traffic. Writes one PNG per world (<out stem>_world<i>.png) and a grid (--out).
"""

import argparse
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--checkpoint", default=None)
ours.add_argument("--sea_state", type=int, default=0)
ours.add_argument("--wind", action="store_true")
ours.add_argument("--worlds", type=int, default=4)
ours.add_argument("--seconds", type=float, default=20.0)
ours.add_argument("--seed", type=int, default=11)
ours.add_argument("--lidar_height", type=float, default=None, help="above the calm waterline [m] (default: the task's)")
ours.add_argument("--height", type=float, default=110.0, help="camera height above the boat [m]")
ours.add_argument("--plain", action="store_true", help="the old look (same as --look plain)")
ours.add_argument("--look", default="plain_foam", choices=["plain", "plain_foam", "sky", "sky_mat", "sky_foam", "full"],
                  help="render-only look: sky picture, water material, foam (see LOOKS)")
ours.add_argument("--res", type=int, default=1100)
ours.add_argument("--out", default=os.path.expanduser("~/videos/lidar_los.png"))
mine, rest = ours.parse_known_args()
parser = argparse.ArgumentParser(parents=[ours])
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = [sys.argv[0], *rest]
for k, v in vars(mine).items():
    setattr(args, k, v)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import usv_lab.tasks  # noqa: E402,F401
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

TASK = "Usv-Corridor-v0"
launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, agent_cfg = resolve_task_config(TASK, "skrl_cfg_entry_point")
sys.argv = launcher_argv
cfg.scene.num_envs = args.worlds
cfg.draw_water_envs = args.worlds
cfg.seed = cfg.sea_seed = args.seed
cfg.random_episode_start = False
cfg.curriculum = None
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
cfg.scene.env_spacing = 7000.0
cfg.water_patch_size, cfg.water_stretch, cfg.water_resolution = 6000.0, 5.5, 600
from usv_core import sea_state  # noqa: E402
cfg.sea = sea_state(args.sea_state, period="wind") if args.wind and args.sea_state > 0 else sea_state(args.sea_state)
if args.lidar_height is not None:
    m = cfg.lidar.mount
    cfg.lidar.mount = (m[0], m[1], args.lidar_height + 0.1)
cfg.lidar.noise_std, cfg.lidar.dropout = 0.0, 0.0                # draw the true line of sight
cfg.scene.shot = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Shot", update_period=0.0, width=args.res, height=args.res, data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=16.0, clipping_range=(0.1, 8000.0)),
    offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 100.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
)

with launch_simulation(cfg, args):
    import numpy as np
    from PIL import Image, ImageDraw

    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    from usv_core.lidar import NONE, OBJECT, VESSEL, WATER

    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    runner = wrapped = None
    if args.checkpoint:
        from isaaclab_rl.skrl import SkrlVecEnvWrapper
        from skrl.utils.runner.torch import Runner
        wrapped = SkrlVecEnvWrapper(env, ml_framework="torch")
        agent_cfg["trainer"]["close_environment_at_exit"] = False
        run = os.path.dirname(os.path.dirname(os.path.expanduser(args.checkpoint)))
        agent_cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0, directory=os.path.join(run, "los"))
        runner = Runner(wrapped, agent_cfg)
        runner.agent.load(os.path.expanduser(args.checkpoint))
        runner.agent.enable_training_mode(False, apply_to_models=True)
        obs, _ = wrapped.reset()
    else:
        env.reset()
    for _ in range(int(args.seconds / u.step_dt)):
        with torch.inference_mode():
            if runner:
                act = runner.agent.act(obs, wrapped.state(), timestep=0, timesteps=0)
                obs, *_ = wrapped.step(act[-1].get("mean_actions", act[0]))
            else:
                a = torch.zeros(n, 2, device=dev)
                a[:, 0] = 0.5
                env.step(a)
    u.update_lidar() if hasattr(u, "update_lidar") else None
    colours = {OBJECT: (0.9, 0.15, 0.1), VESSEL: (1.0, 0.55, 0.0), WATER: (0.1, 0.35, 0.95), NONE: (0.6, 0.6, 0.6)}
    mats = {k: sim_utils.PreviewSurfaceCfg(diffuse_color=c, emissive_color=tuple(0.15 * x for x in c), roughness=1.0)
            for k, c in colours.items()}
    # the channel's shapes (physics and lidar only, no bodies), as in video_transit.py: grey walls, brown boxes, yellow posts
    from usv_core.world import BOX, CAPSULE
    shapes = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/corridor", markers={
        "wall": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3))),
        "box": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.28, 0.15))),
        "post": sim_utils.CylinderCfg(radius=1.0, height=1.0, axis="Z",
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.8, 0.1)))}))
    with torch.inference_mode():
        o = u.objects
        seg = o.b - o.a
        cap, box = o.kind == CAPSULE, o.kind == BOX
        centre = torch.where(cap[..., None], o.a + seg / 2, o.a)
        syaw = torch.where(cap, torch.atan2(seg[..., 1], seg[..., 0]), torch.where(box, o.yaw, torch.zeros_like(o.yaw)))
        h = o.top.clamp_min(0.3) + 1.0
        sx = torch.where(cap, seg.norm(dim=-1) + 2 * o.radius, torch.where(box, 2 * o.b[..., 0], o.radius))
        sy = torch.where(cap, 2 * o.radius, torch.where(box, 2 * o.b[..., 1], o.radius))
        z0 = u.scene.env_origins[:, None, 2]
        zz = torch.where(o.active, z0 + h / 2 - 1.0, z0 - 100.0)
        xy = u.scene.env_origins[:, None, :2] + centre - u.sea_offset[:, None, :2]
        zq = torch.zeros_like(syaw)
        shapes.visualize(translations=torch.cat([xy, zz[..., None]], -1).reshape(-1, 3),
                         orientations=torch.stack([zq, zq, torch.sin(syaw / 2), torch.cos(syaw / 2)], -1).reshape(-1, 4),
                         scales=torch.stack([sx, sy, h], -1).reshape(-1, 3),
                         marker_indices=torch.where(cap, 0, torch.where(box, 1, 2)).reshape(-1))
    order = [OBJECT, VESSEL, WATER, NONE]
    beams = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/los_beams", markers={
        f"b{k}": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=mats[k]) for k in order}))
    dots = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/los_dots", markers={
        f"d{k}": sim_utils.SphereCfg(radius=1.0, visual_material=mats[k]) for k in order}))
    with torch.inference_mode():
        s = u.boat_state()
        q = s.quat
        yaw = torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
        lid = u.lidar
        mount = lid.mount.to(dev)
        c, sn = torch.cos(yaw), torch.sin(yaw)
        origin = s.pos.clone()
        origin[:, 0] += c * mount[0] - sn * mount[1]
        origin[:, 1] += sn * mount[0] + c * mount[1]
        origin[:, 2] += mount[2]
        d = lid.directions.to(dev)                                                       # [R, 3] body frame, level
        dx = c[:, None] * d[None, :, 0] - sn[:, None] * d[None, :, 1]
        dy = sn[:, None] * d[None, :, 0] + c[:, None] * d[None, :, 1]
        rng = u.lidar_ranges.reshape(n, -1).clone()
        src = u.lidar_source.reshape(n, -1)
        rng = torch.where(torch.isfinite(rng), rng, torch.full_like(rng, lid.cfg.max_range)).clamp(max=lid.cfg.max_range)
        R = rng.shape[1]
        plot = u.scene.env_origins[:, None, :2] - u.sea_offset[:, None, :2]
        o_xy = plot[:, 0] + origin[:, :2]
        z = (u.scene.env_origins[:, 2] + origin[:, 2])[:, None].expand(n, R)
        end = o_xy[:, None] + rng[..., None] * torch.stack([dx, dy], -1)
        mid = (o_xy[:, None] + end) / 2
        ang = torch.atan2(dy, dx)
        zero = torch.zeros_like(ang)
        quat = torch.stack([zero, zero, torch.sin(ang / 2), torch.cos(ang / 2)], -1)
        idx = torch.zeros_like(src)
        for i, k in enumerate(order):
            idx = torch.where(src == k, torch.full_like(idx, i), idx)
        width = 0.25 * args.height / 110.0
        z = z + 3.2                                           # drawn above the tallest shape (3 m piles) so nothing hides a beam
        beams.visualize(translations=torch.cat([mid, z[..., None]], -1).reshape(-1, 3), orientations=quat.reshape(-1, 4),
                        scales=torch.stack([rng, torch.full_like(rng, width), torch.full_like(rng, 0.05)], -1).reshape(-1, 3),
                        marker_indices=idx.reshape(-1))
        dots.visualize(translations=torch.cat([end, z[..., None] + 0.05], -1).reshape(-1, 3),
                       scales=torch.full((n * R, 3), 0.55 * args.height / 110.0, device=dev), marker_indices=idx.reshape(-1))
        shot = u.scene["shot"]
        eye = torch.cat([o_xy + torch.stack([-0.01 * c, -0.01 * sn], -1), u.scene.env_origins[:, 2:3] + args.height], -1)
        target = torch.cat([o_xy, u.scene.env_origins[:, 2:3]], -1)
        shot.set_world_poses_from_view(eye, target)
    for _ in range(3):
        u.sim.render()
    shot.update(u.step_dt, force_recompute=True)
    rgb = shot.data.output["rgb"]
    rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].to(torch.uint8).cpu().numpy()
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    stem = os.path.splitext(out)[0]
    tiles = []
    counts = [{k: int((src[i] == v).sum()) for k, v in (("obstacle", OBJECT), ("traffic", VESSEL), ("water", WATER), ("nothing", NONE))}
              for i in range(n)]
    label = (f"lidar {(float(mount[2]) - 0.1):.1f} m above water, sea state {args.sea_state}"
             f"{' (wind chop)' if args.wind and args.sea_state else ''}")
    for i in range(n):
        img = Image.fromarray(rgb[i])
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, img.width, 40], fill=(0, 0, 0))
        dr.text((10, 5), label + f"   world {i}", fill=(255, 255, 255))
        dr.text((10, 21), "red obstacle {obstacle}  orange traffic {traffic}  blue water {water}  grey nothing {nothing}"
                .format(**counts[i]), fill=(255, 255, 255))
        img.save(f"{stem}_world{i}.png")
        tiles.append(img)
    cols = min(2, n)
    rows = math.ceil(n / cols)
    sheet = Image.new("RGB", (cols * args.res, rows * args.res))
    for i, img in enumerate(tiles):
        sheet.paste(img, ((i % cols) * args.res, (i // cols) * args.res))
    sheet.save(out)
    print(f"LOS saved {out}: {counts}", flush=True)
    env.close()
