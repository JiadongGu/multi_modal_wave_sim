"""T2 Transit: reach a goal 60-100 m away past obstacles on the route and traffic on planned encounters, in waves.

The goal lies within 20 deg of the start heading; 2-6 obstacles (pillars, pontoons) are placed along the start-goal
line up to 12 m to either side; 2-4 workboats meet the boat head-on, crossing from either side or overtaking,
planned for a 2.5 m/s transit (traffic_cfg / usv_core.Traffic). The traffic holds course: it never gives way.
Success: within 5 m of the goal before 75 s, without touching an obstacle or a boat.
Scores (eval_task.py): success rate, smallest clearance, closest approach to traffic, path efficiency, time.
Privileged observations (exact state), sensors off. Lessons from T1 built in (bug_log 2026-12-01): a ~17 s
discount horizon, closing on the goal pays enough to matter, a collision costs more than any timeout.
"""

from __future__ import annotations

import math

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from usv_core import sea_state

from usv_lab import mdp

from .obstacles_cfg import ObstaclesCfg, obstacle_body
from .usv_env_cfg import UsvSceneCfg, traffic_body
from .usv_manager_env_cfg import TrafficCfg, UsvFloatManagerEnvCfg


@configclass
class TransitCfg:
    distance: tuple[float, float] = (60.0, 100.0)   # start to goal [m]
    bearing: float = math.radians(20.0)              # goal within +- this of the start heading
    reach_radius: float = 5.0                        # [m]
    route_band: float = 12.0                         # obstacles up to this far either side of the start-goal line [m]
    route_gap: float = 15.0                          # ... and at least this far from the start and the goal [m]
    near_miss: float = 3.0                           # closer than this to anything costs (reward near_miss) [m]
    obstacle_tries: int = 8                          # re-draws of an obstacle that sits on a traffic course
                                                     # (5 m taught timidity: obstacles sit up to 12 m off the route)


@configclass
class TransitSceneCfg(UsvSceneCfg):
    obstacle_0: RigidObjectCfg = obstacle_body(0)
    obstacle_1: RigidObjectCfg = obstacle_body(1)
    obstacle_2: RigidObjectCfg = obstacle_body(2)
    obstacle_3: RigidObjectCfg = obstacle_body(3)
    obstacle_4: RigidObjectCfg = obstacle_body(4)
    obstacle_5: RigidObjectCfg = obstacle_body(5)
    traffic_0: RigidObjectCfg = traffic_body(0)
    traffic_1: RigidObjectCfg = traffic_body(1)
    traffic_2: RigidObjectCfg = traffic_body(2)
    traffic_3: RigidObjectCfg = traffic_body(3)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(func=mdp.body_lin_vel)
        ang_vel = ObsTerm(func=mdp.body_ang_vel)
        gravity = ObsTerm(func=mdp.gravity_in_body)
        actuators = ObsTerm(func=mdp.actuator_state)
        goal = ObsTerm(func=mdp.goal_error)                                   # 3
        obstacles = ObsTerm(func=mdp.nearest_obstacles, params={"k": 3})     # 9
        traffic = ObsTerm(func=mdp.nearest_traffic, params={"k": 2})         # 10

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_boats = EventTerm(func=mdp.reset_boats, mode="reset")                   # also sets the traffic encounters
    goal = EventTerm(func=mdp.sample_goal, mode="reset")
    obstacles = EventTerm(func=mdp.place_obstacles_on_route, mode="reset")


@configclass
class RewardsCfg:
    # v2 (4,096 worlds) learned to be timid: 64 % of episodes ran out the clock (bug_log 2026-12-02). Now time costs,
    # near misses start closer and cost less, and a collision (-40) costs more than any time-out (at most -15).
    progress = RewTerm(func=mdp.goal_progress, weight=10.0)         # metres closer per step (80 m pays ~27)
    time = RewTerm(func=mdp.time_spent, weight=-0.2)                # -0.2 per second: a 75 s time-out costs 15
    near = RewTerm(func=mdp.near_miss, weight=-0.5)                 # per metre inside 3 m of anything, per second
    reached = RewTerm(func=mdp.ended_by, weight=300.0, params={"term": "goal_reached"})        # +10 once
    hit_obstacle = RewTerm(func=mdp.ended_by, weight=-1200.0, params={"term": "hit_obstacle"})  # -40 once
    hit_traffic = RewTerm(func=mdp.ended_by, weight=-1200.0, params={"term": "hit_traffic"})    # -40 once
    smooth = RewTerm(func=mdp.action_rate, weight=-0.05)


@configclass
class TerminationsCfg:
    capsized = DoneTerm(func=mdp.capsized)
    not_finite = DoneTerm(func=mdp.not_finite)
    hit_obstacle = DoneTerm(func=mdp.hit_obstacle)
    hit_traffic = DoneTerm(func=mdp.hit_traffic)
    goal_reached = DoneTerm(func=mdp.goal_reached)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


# Traffic curriculum: (boats lo, boats hi, passing distance lo, hi [m]) per level; the last row is the full task.
# The first run without it (8 % success) was hit by traffic in ~41 % of episodes all run: it never got a quiet start.
TRAFFIC_LEVELS = (
    (0, 0, 0.0, 0.0),        # 0: obstacles and the goal only
    (1, 1, 15.0, 20.0),      # 1: one boat passing wide
    (2, 2, 8.0, 15.0),       # 2: two boats
    (3, 3, 4.0, 12.0),       # 3: three, closer
    (2, 4, 0.0, 12.0),       # 4: the full task (as TrafficCfg count / cpa below, which the evaluation uses)
)


@configclass
class CurriculumCfg:
    traffic = CurrTerm(func=mdp.traffic_levels)


@configclass
class TransitEnvCfg(UsvFloatManagerEnvCfg):
    episode_length_s = 75.0
    sea = sea_state(3)
    scene: TransitSceneCfg = TransitSceneCfg(num_envs=16, env_spacing=150.0, replicate_physics=True)
    obstacles: ObstaclesCfg = ObstaclesCfg(count=(2, 6))
    traffic: TrafficCfg = TrafficCfg(ego_speed=2.5, t_meet=(10.0, 30.0), levels=TRAFFIC_LEVELS)
    transit: TransitCfg = TransitCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    random_episode_start = True

    def __post_init__(self):
        super().__post_init__()
        self.lidar = None
        self.scene.top_cam = None
        self.scene.imu = None


# ---------------------------------------------------------------- v5: asymmetric critic

@configclass
class CriticObservationsCfg:
    """The policy sees exactly what T2's policy sees; the critic (value network) also sees what a real boat could
    not: every obstacle and boat, time left, the traffic level and the wave height. Training-only (skrl feeds the
    'critic' group to a value network with input STATES; agents/skrl_transit_critic_ppo.yaml)."""

    policy: ObservationsCfg.PolicyCfg = ObservationsCfg.PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        lin_vel = ObsTerm(func=mdp.body_lin_vel)
        ang_vel = ObsTerm(func=mdp.body_ang_vel)
        gravity = ObsTerm(func=mdp.gravity_in_body)
        actuators = ObsTerm(func=mdp.actuator_state)
        goal = ObsTerm(func=mdp.goal_error)                                   # 3
        obstacles = ObsTerm(func=mdp.nearest_obstacles, params={"k": 6})     # 18: every obstacle slot
        traffic = ObsTerm(func=mdp.nearest_traffic, params={"k": 4})         # 20: every traffic slot
        time_left = ObsTerm(func=mdp.time_left)                               # 1
        level = ObsTerm(func=mdp.traffic_level_obs)                           # 1
        hs = ObsTerm(func=mdp.sea_hs)                                         # 1

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()


@configclass
class TransitCriticEnvCfg(TransitEnvCfg):
    """Usv-Transit-Critic-v0: T2 unchanged except a privileged critic (T2 v5)."""

    observations: CriticObservationsCfg = CriticObservationsCfg()
