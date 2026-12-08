"""Usv-Corridor-v0: run a harbour channel to the far end past moored boats, piles, buoys and lane traffic.

The channel (usv_core.corridor): 200 m long, quay walls 60 m apart, 4-10 clutter items outside a 24 m clear fairway,
lane traffic keeping to starboard and ferries crossing, every boat placed fair to the ego (it cannot be hit while
standing still for the first 10 s). The ego is the 6 m Wigley (swappable through the force-model socket). Its sensor
is a 2D lidar for ranging (Tim, 7 Dec): horizon-level, 40 sectors, the last 5 scans; the critic also sees the exact
clutter and traffic, where the boat is in its channel, time left, its curriculum level and the wave height.
Success: within 5 m of the goal (on the axis, near the far end) before the time-out, touching nothing.
Rewards and endings are T2's (transit_cfg.py), checked on the Mac with scripted episodes (tests/test_corridor_rewards.py).
Spec: docs/CORRIDOR_SPEC.md.
"""

from __future__ import annotations

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from usv_core import CorridorCfg, CorridorTrafficCfg, LidarCfg, sea_state

from usv_lab import mdp

from .transit_cfg import RewardsCfg, TerminationsCfg, TransitCfg
from .usv_env_cfg import DECK_Z, UsvSceneCfg, traffic_body
from .usv_manager_env_cfg import TrafficCfg, UsvFloatManagerEnvCfg

# Curriculum rows: (clutter lo, hi, traffic lo, hi) per level; the last row is the full task (the evaluation).
CORRIDOR_LEVELS = (
    (0, 2, 0, 0),           # 0: walls and a little clutter
    (2, 6, 0, 1),           # 1: more clutter, one boat
    (4, 8, 1, 3),           # 2
    (4, 10, 2, 5),          # 3
    (4, 10, 2, 6),          # 4: the full task
)


@configclass
class CorridorTaskCfg:
    channel: CorridorCfg = CorridorCfg()
    traffic: CorridorTrafficCfg = CorridorTrafficCfg()
    start_inset: float = 7.5                         # [m] the boat starts this far inside the start end, on the axis
    goal_inset: float = 7.5                          # [m] the goal sits this far inside the far end
    levels: tuple = CORRIDOR_LEVELS                  # () switches the curriculum off: counts from channel / traffic
    lidar_history: int = 5                           # scans kept for the policy (env.lidar_stack)


@configclass
class CorridorSceneCfg(UsvSceneCfg):
    traffic_0: RigidObjectCfg = traffic_body(0)
    traffic_1: RigidObjectCfg = traffic_body(1)
    traffic_2: RigidObjectCfg = traffic_body(2)
    traffic_3: RigidObjectCfg = traffic_body(3)
    traffic_4: RigidObjectCfg = traffic_body(4)
    traffic_5: RigidObjectCfg = traffic_body(5)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(func=mdp.body_lin_vel)                              # 3
        ang_vel = ObsTerm(func=mdp.body_ang_vel)                              # 3
        gravity = ObsTerm(func=mdp.gravity_in_body)                           # 3
        actuators = ObsTerm(func=mdp.actuator_state)                          # 2
        goal = ObsTerm(func=mdp.goal_error)                                   # 3
        previous_action = ObsTerm(func=mdp.previous_action)                   # 2
        lidar = ObsTerm(func=mdp.lidar_stack)                                 # 5 x 40

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        clutter = ObsTerm(func=mdp.nearest_clutter, params={"k": 6})          # 18
        traffic = ObsTerm(func=mdp.nearest_traffic, params={"k": 6})          # 30
        channel = ObsTerm(func=mdp.channel_pose)                              # 4
        time_left = ObsTerm(func=mdp.time_left)                               # 1
        hs = ObsTerm(func=mdp.sea_hs)                                         # 1

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    reset_boats = EventTerm(func=mdp.reset_boats, mode="reset")
    corridor = EventTerm(func=mdp.place_corridor, mode="reset")               # channel, goal, fair traffic


@configclass
class CurriculumCfg:
    corridor = CurrTerm(func=mdp.corridor_levels)


@configclass
class CorridorEnvCfg(UsvFloatManagerEnvCfg):
    episode_length_s = 100.0                          # 185 m at ~2.5 m/s is ~75 s
    sea = sea_state(2)                                # smooth: a sheltered harbour (waves are a later knob)
    scene: CorridorSceneCfg = CorridorSceneCfg(num_envs=16, env_spacing=150.0, replicate_physics=True)
    traffic: TrafficCfg = TrafficCfg(slots=6, count=(0, 0), levels=())       # bodies + hull; placement: corridor
    corridor: CorridorTaskCfg = CorridorTaskCfg(traffic=CorridorTrafficCfg(count=(2, 6)))
    transit: TransitCfg = TransitCfg()                # goal reach radius 5 m, near miss from 3 m (T2's terms)
    lidar: LidarCfg = LidarCfg(channels=1, vertical_fov=(0.0, 0.0), horizontal_res=9.0, max_range=60.0,
                               mount=(0.0, 0.0, DECK_Z + 1.0), level=True, update_period=0.1,
                               noise_std=0.05, dropout=0.01)
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    random_episode_start = True

    def __post_init__(self):
        super().__post_init__()
        self.scene.top_cam = None
        self.scene.imu = None
