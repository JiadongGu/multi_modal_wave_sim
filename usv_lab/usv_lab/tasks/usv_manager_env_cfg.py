"""Settings for the manager-based floating-boat environment: which pieces (terms) it is built from.

Scene, hull, sea, sensors and every option keep the names of usv_env_cfg.py, so the scripts run either version
with `--task Usv-Float-Manager-v0`. A task is this file with other observation / reward / termination terms.
"""

from __future__ import annotations

import math

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.physics import PhysxCfg

from usv_core import ActuatorCfg, DampingCfg, HullCfg, LidarCfg, RomCfg, SeaCfg, ThrusterCfg

from . import usv_manager_mdp as mdp
from .usv_env_cfg import DECK_Z, HULL, UsvSceneCfg


@configclass
class ActionsCfg:
    thrust = mdp.UsvThrustActionCfg()


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(func=mdp.body_lin_vel)          # 3, body frame
        ang_vel = ObsTerm(func=mdp.body_ang_vel)          # 3, body frame
        gravity = ObsTerm(func=mdp.gravity_in_body)       # 3, unit vector
        commands = ObsTerm(func=mdp.actuator_state)       # 2, what the actuators deliver now

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    water = EventTerm(func=mdp.create_water, mode="prestartup")
    reset_boats = EventTerm(func=mdp.reset_boats, mode="reset")


@configclass
class TerminationsCfg:
    capsized = DoneTerm(func=mdp.capsized)
    not_finite = DoneTerm(func=mdp.not_finite)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class RewardsCfg:
    none = RewTerm(func=mdp.zero_reward, weight=1.0)       # no task yet


@configclass
class UsvFloatManagerEnvCfg(ManagerBasedRLEnvCfg):
    """Boats floating in irregular seas, driven by (surge, turn) in [-1, 1]. No task and no reward."""

    decimation = 4                       # physics 120 Hz, policy 30 Hz
    episode_length_s = 60.0
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=4, physics=PhysxCfg())
    scene: UsvSceneCfg = UsvSceneCfg(num_envs=16, env_spacing=100.0, replicate_physics=True)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    rewards: RewardsCfg = RewardsCfg()

    # Same options as UsvFloatEnvCfg (usv_env_cfg.py); see there for what each does.
    hull: HullCfg = HULL
    sea: SeaCfg | None = SeaCfg(hs=(0.5, 2.0), tp=(5.0, 9.0))
    damping: DampingCfg = DampingCfg()
    thruster: ThrusterCfg = ThrusterCfg(max_thrust=1000.0)
    actuators: ActuatorCfg = ActuatorCfg()
    lidar: LidarCfg | None = LidarCfg(mount=(0.0, 0.0, DECK_Z + 1.0))
    sea_seed: int = 0
    rom: RomCfg | None = None
    capsize_up_z = 0.2
    recenter_radius = 10.0
    reset_yaw = (-math.pi, math.pi)
    live_feed = False
    live_feed_dir = "~/usv_feed"
    live_feed_period_s = 1.0
    live_feed_sensors = False
    live_feed_boats = 4
    draw_water_envs = 0
    water_patch_size = 80.0
    water_resolution = 96
    water_gpu = True

    def __post_init__(self):
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(-230.0, -230.0, 170.0), lookat=(0.0, 0.0, 0.0))
