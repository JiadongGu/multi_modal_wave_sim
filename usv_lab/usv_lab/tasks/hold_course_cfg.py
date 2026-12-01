"""Practice task: hold a target speed and heading in waves. Built only from usv_lab.mdp pieces.

Easy on purpose: if PPO cannot learn this, the training setup is broken, not the task. Each episode draws a
target speed (0.5-3 m/s) and heading (any direction); the boat starts at rest facing a random way.
Observations are privileged (exact state, no sensors); cameras, IMU and lidar are switched off.
"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from usv_lab import mdp

from .usv_manager_env_cfg import UsvFloatManagerEnvCfg


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(func=mdp.body_lin_vel)          # 3
        ang_vel = ObsTerm(func=mdp.body_ang_vel)          # 3
        gravity = ObsTerm(func=mdp.gravity_in_body)       # 3
        actuators = ObsTerm(func=mdp.actuator_state)      # 2
        course_error = ObsTerm(func=mdp.course_error)     # 3: speed error, sin and cos of heading error

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_boats = EventTerm(func=mdp.reset_boats, mode="reset")
    new_course = EventTerm(func=mdp.sample_course, mode="reset", params={"speed": (0.5, 3.0)})


@configclass
class RewardsCfg:
    speed = RewTerm(func=mdp.track_speed, weight=1.0, params={"sigma": 0.5})
    heading = RewTerm(func=mdp.track_heading, weight=1.0, params={"sigma": 0.3})
    smooth = RewTerm(func=mdp.action_rate, weight=-0.05)


@configclass
class TerminationsCfg:
    capsized = DoneTerm(func=mdp.capsized)
    not_finite = DoneTerm(func=mdp.not_finite)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class HoldCourseEnvCfg(UsvFloatManagerEnvCfg):
    episode_length_s = 30.0
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    lidar = None
    random_episode_start = True
    draw_water_envs = 100_000            # every boat's sea is drawn (visual only, ~2 ms per step at 1,024)

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1024
        self.scene.imu = None
        self.scene.top_cam = None
        # video camera: about 25 m from the boat whose plot centre is (50, 50), 8 m up (the treadmill keeps it within
        # 10 m of there)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(32.0, 36.0, 8.0), lookat=(50.0, 50.0, 0.5))
