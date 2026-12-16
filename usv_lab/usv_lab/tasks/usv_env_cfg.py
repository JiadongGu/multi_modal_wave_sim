"""The scene and hull every boat task shares (the task settings files add the pieces).

The hull is described once (HullCfg) and both sides read it: usv_core for the
buoyancy columns, damping and thrusters, and Isaac Lab for the rigid body's
mass and visual size. Mass comes from HullGeometry (it floats at its design
draft), so the two cannot disagree.

For now the rigid body is drawn as a box the size of the hull's bounding box.
Its centre is the centre of mass, so HullCfg.com is set to the box centre.

Sensors (Isaac Lab 3.0; mount offsets are relative to the boat's body frame,
x forward, y port, z up, origin at the CoM; quaternions (x, y, z, w)):
    imu      on the boat body at the deck centre. Proper acceleration
             (+9.81 up when floating still) and angular velocity, IMU frame.
    top_cam  child prim of the boat, so it rides and tilts with the hull.
             Each env's camera renders only its own env plus the shared
             background (RTX per-env scene partitioning, on by default).
Set either to None to leave it out (physics-only runs skip the rendering cost).
"""

from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ImuCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from usv_core import HullCfg, HullGeometry

DRAFT, FREEBOARD = 0.60, 0.40
HULL = HullCfg(
    shape="wigley", length=6.10, beam=2.72, draft=DRAFT, freeboard=FREEBOARD,
    columns=(8, 4), com=(0.0, 0.0, (FREEBOARD - DRAFT) / 2),
)
HULL_MASS = HullGeometry(HULL).mass
DECK_Z = (HULL.draft + HULL.freeboard) / 2          # deck height above the CoM (box centre)

# A 60 m tanker: the vessel to refuel alongside. Wigley like the ego; 16 columns along so ~40 m waves are resolved.
TANKER = HullCfg(
    shape="wigley", length=60.0, beam=10.0, draft=4.0, freeboard=3.0,
    columns=(16, 4), com=(0.0, 0.0, (3.0 - 4.0) / 2),
)
TANKER_MASS = HullGeometry(TANKER).mass               # ~1,093 t
TANKER_DECK_Z = (TANKER.draft + TANKER.freeboard) / 2

# Scripted traffic (traffic_cfg.py): a 12 m workboat, drawn only; usv_core.Traffic moves it, nothing pushes it.
TRAFFIC = HullCfg(
    shape="wigley", length=12.0, beam=4.0, draft=1.0, freeboard=1.5,
    columns=(8, 4), com=(0.0, 0.0, (1.5 - 1.0) / 2),
)

CAMERA_PITCH_DOWN = math.radians(10.0)


def pitch_down(angle: float) -> tuple[float, float, float, float]:
    """(x, y, z, w) rotation that tilts a +X-looking ('world' convention) camera down by `angle`."""
    return (0.0, math.sin(angle / 2), 0.0, math.cos(angle / 2))


HULL_VISUAL = os.environ.get("USV_HULL_VISUAL", "wigley")      # "wigley" | "box"


def hull_body(prim_path: str, hull: HullCfg, mass: float, color, pos, kinematic: bool = False) -> RigidObjectCfg:
    """A hull's rigid body. Drawn as its Wigley mesh (usv_lab.assets) or, with USV_HULL_VISUAL=box, as its bounding
    box. Either way it has no collision shape and its mass and inertia are set from HullGeometry by the env, so the
    choice changes the picture only. kinematic: moved by the env (scripted traffic), never by forces."""
    rigid = [
        sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=kinematic),
        # usv_core does all the damping; no hidden engine damping, no sleeping
        PhysxRigidBodyCfg(linear_damping=0.0, angular_damping=0.0, sleep_threshold=0.0),
    ]
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=color)
    if HULL_VISUAL == "box":
        spawn = sim_utils.CuboidCfg(size=(hull.length, hull.beam, hull.draft + hull.freeboard), rigid_props=rigid,
                                    mass_props=sim_utils.MassPropertiesCfg(mass=mass), visual_material=material)
    else:
        from usv_lab.assets import wigley_usd

        spawn = sim_utils.UsdFileCfg(usd_path=wigley_usd(hull), rigid_props=rigid,
                                     mass_props=sim_utils.MassPropertiesCfg(mass=mass), visual_material=material)
    return RigidObjectCfg(prim_path=prim_path, spawn=spawn, init_state=RigidObjectCfg.InitialStateCfg(pos=pos))


@configclass
class UsvSceneCfg(InteractiveSceneCfg):
    boat: RigidObjectCfg = hull_body("{ENV_REGEX_NS}/Boat", HULL, HULL_MASS, (0.85, 0.35, 0.1), (0.0, 0.0, HULL.com[2]))
    # Optional second vessel (tasks with a tanker set this to TANKER_BODY); None: no tanker in the scene.
    tanker: RigidObjectCfg | None = None
    # Distant backdrop, shared by every camera. Each boat's own sea is drawn by water_visual.py
    # (when draw_water_envs > 0); this sits 3 m down so it never shows through wave troughs.
    backdrop = AssetBaseCfg(
        prim_path="/World/Backdrop",
        spawn=sim_utils.CuboidCfg(
            size=(4000.0, 4000.0, 0.02),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.03, 0.18, 0.3)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -3.0)),
    )
    imu: ImuCfg | None = ImuCfg(
        prim_path="{ENV_REGEX_NS}/Boat",
        offset=ImuCfg.OffsetCfg(pos=(0.0, 0.0, DECK_Z)),          # deck centre
    )
    top_cam: CameraCfg | None = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Boat/top_cam",
        update_period=1 / 30,                                        # once per policy step
        update_latest_camera_pose=True,                              # keep data.pos_w / quat_w current
        width=128,
        height=96,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.1, 200.0)),   # default lens: ~47 deg horizontal FOV
        offset=CameraCfg.OffsetCfg(
            pos=(1.0, 0.0, DECK_Z + 1.0),                            # 1 m forward of centre, 1 m above the deck
            rot=pitch_down(CAMERA_PITCH_DOWN),
            convention="world",                                      # +X forward, +Z up
        ),
    )
    # A dim sky and a low sun (30 degrees up): side light is what makes wave slopes visible.
    # A distant light shines along its local -Z; tilting it 60 degrees about Y gives a 30 degree sun.
    sky = AssetBaseCfg(prim_path="/World/Sky", spawn=sim_utils.DomeLightCfg(intensity=400.0))
    sun = AssetBaseCfg(
        prim_path="/World/Sun",
        spawn=sim_utils.DistantLightCfg(intensity=3000.0),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.0, math.sin(math.radians(30)), 0.0, math.cos(math.radians(30)))),
    )


TANKER_BODY = hull_body("{ENV_REGEX_NS}/Tanker", TANKER, TANKER_MASS, (0.45, 0.47, 0.5), (0.0, 25.0, TANKER.com[2]))


def traffic_body(k: int) -> RigidObjectCfg:
    """Traffic slot k: a kinematic Wigley hull, parked far below the sea until an episode uses it."""
    return hull_body(f"{{ENV_REGEX_NS}}/Traffic_{k}", TRAFFIC, HullGeometry(TRAFFIC).mass, (0.92, 0.92, 0.88),
                     (0.0, 0.0, -100.0), kinematic=True)
