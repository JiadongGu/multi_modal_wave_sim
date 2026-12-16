"""Obstacles in the scene (step 4): a fixed set of slots per world (pillars and pontoons), placed anew each episode.

Each slot is a kinematic body with no collision shape: it is drawn (cameras see it) and moved by the env; the lidar
and the collision ending use usv_core's WorldObjects table, which holds the same shapes in the voyage frame. Slots
not used in an episode are parked far below the sea. The treadmill moves them with the boat, like the tanker.

Usv-Float-Obstacles-v0   the floating boat among 2-6 obstacles 8-40 m away; touching one ends the episode.
"""

from __future__ import annotations

from dataclasses import dataclass

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from usv_lab import mdp

from .usv_env_cfg import UsvSceneCfg
from .usv_manager_env_cfg import UsvFloatManagerEnvCfg

PARKED_Z = -100.0


@dataclass(frozen=True)
class Slot:
    kind: str                       # "pillar" (circle in plan) or "pontoon" (box in plan)
    radius: float = 0.0             # pillar radius [m]
    half: tuple[float, float] = (0.0, 0.0)   # pontoon half length, half width [m]
    top: float = 2.0                # height of the top above the mean water level [m]
    height: float = 8.0             # drawn height (a pillar reaches below the troughs)

    @property
    def centre_z(self) -> float:
        return self.top - self.height / 2


SLOTS = (Slot("pillar", radius=1.5, top=4.0), Slot("pontoon", half=(6.0, 1.5), top=0.6, height=1.2),
         Slot("pillar", radius=1.0, top=3.0), Slot("pontoon", half=(4.0, 1.0), top=0.6, height=1.2),
         Slot("pillar", radius=2.0, top=5.0), Slot("pillar", radius=1.2, top=3.0))


def obstacle_body(k: int) -> RigidObjectCfg:
    s = SLOTS[k]
    rigid = [sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True)]
    if s.kind == "pillar":
        spawn = sim_utils.CylinderCfg(radius=s.radius, height=s.height, axis="Z", rigid_props=rigid,
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.65, 0.2)))
    else:
        spawn = sim_utils.CuboidCfg(size=(2 * s.half[0], 2 * s.half[1], s.height), rigid_props=rigid,
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.33, 0.27)))
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Obstacle_{k}", spawn=spawn,
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, PARKED_Z)))


@configclass
class ObstacleSceneCfg(UsvSceneCfg):
    obstacle_0: RigidObjectCfg = obstacle_body(0)
    obstacle_1: RigidObjectCfg = obstacle_body(1)
    obstacle_2: RigidObjectCfg = obstacle_body(2)
    obstacle_3: RigidObjectCfg = obstacle_body(3)
    obstacle_4: RigidObjectCfg = obstacle_body(4)
    obstacle_5: RigidObjectCfg = obstacle_body(5)


@configclass
class ObstaclesCfg:
    count: tuple[int, int] = (2, 6)            # slots used per episode (the first n of SLOTS)
    ring: tuple[float, float] = (8.0, 40.0)    # distance of each obstacle's centre from the boat's start [m]


@configclass
class EventsCfg:
    reset_boats = EventTerm(func=mdp.reset_boats, mode="reset")
    place_obstacles = EventTerm(func=mdp.place_obstacles, mode="reset")


@configclass
class TerminationsCfg:
    capsized = DoneTerm(func=mdp.capsized)
    not_finite = DoneTerm(func=mdp.not_finite)
    hit_obstacle = DoneTerm(func=mdp.hit_obstacle)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class FloatObstaclesEnvCfg(UsvFloatManagerEnvCfg):
    scene: ObstacleSceneCfg = ObstacleSceneCfg(num_envs=16, env_spacing=100.0, replicate_physics=True)
    obstacles: ObstaclesCfg = ObstaclesCfg()
    events: EventsCfg = EventsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
