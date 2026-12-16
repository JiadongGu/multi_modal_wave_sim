"""Waypoint navigation and path following (USVBench's calm-navigation / patrol / path-following tasks, in waves).

Usv-Waypoints-v0      reach a chain of 4 waypoints (legs 15-25 m, turns up to +-57 deg) in order; reward = metres
                      gained toward the current waypoint + 10 on reaching it. Metric: waypoints reached per episode.
Usv-PathFollow-v0     the same chain, plus a cost per metre off the straight line between waypoints.
Built only from usv_lab.mdp pieces; privileged observations, sensors off.
"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from usv_lab import mdp

from .hold_course_cfg import HoldCourseEnvCfg


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(func=mdp.body_lin_vel)
        ang_vel = ObsTerm(func=mdp.body_ang_vel)
        gravity = ObsTerm(func=mdp.gravity_in_body)
        actuators = ObsTerm(func=mdp.actuator_state)
        waypoints = ObsTerm(func=mdp.waypoint_targets)    # 5: current and next waypoint ahead/port, last-one flag

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_boats = EventTerm(func=mdp.reset_boats, mode="reset")
    new_route = EventTerm(func=mdp.sample_waypoints, mode="reset", params={"count": 4, "spacing": (15.0, 25.0), "turn": 1.0})


@configclass
class RewardsCfg:
    # x10 (was 1): the course was worth ~4 in all and a waypoint ~0.33, too little against the costs (bug_log 2026-12-02)
    progress = RewTerm(func=mdp.waypoint_progress, weight=10.0, params={"reach_radius": 4.0, "bonus": 10.0})
    smooth = RewTerm(func=mdp.action_rate, weight=-0.05)


@configclass
class PathRewardsCfg(RewardsCfg):
    # a cost for leaving the line, never a payment for being on it: a per-step payment in a task that ends on success
    # made waiting at the start (which is on the line) the best policy (bug_log 2026-12-01)
    # and a light one (0.02 per metre beyond 1 m): at 0.2 it outweighed progress ~10:1 and the policy froze
    off_line = RewTerm(func=mdp.off_line, weight=-0.1, params={"deadband": 1.0})   # x5 with progress x10: still light


@configclass
class TerminationsCfg:
    capsized = DoneTerm(func=mdp.capsized)
    not_finite = DoneTerm(func=mdp.not_finite)
    done = DoneTerm(func=mdp.all_waypoints_reached)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class WaypointsEnvCfg(HoldCourseEnvCfg):
    episode_length_s = 60.0
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()


@configclass
class PathFollowEnvCfg(WaypointsEnvCfg):
    rewards: PathRewardsCfg = PathRewardsCfg()
