"""Scripted traffic in the scene (harness step 2): workboats on planned encounters with the ego. No learning yet.

Each world has `TrafficCfg.slots` kinematic Wigley hulls. usv_core.Traffic holds their courses in the voyage frame;
the env moves the bodies there once per policy step (riding the waves), so cameras see them; the lidar and the
collision ending read usv_core's table directly. Unused slots are parked far below the sea. The base for T2.

Usv-Float-Traffic-v0   the floating boat with 2-4 boats meeting it head-on, crossing or overtaking; touching ends it.
"""

from __future__ import annotations

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from usv_lab import mdp

from .usv_env_cfg import UsvSceneCfg, traffic_body
from .usv_manager_env_cfg import ObservationsCfg, TrafficCfg, UsvFloatManagerEnvCfg


@configclass
class TrafficSceneCfg(UsvSceneCfg):
    traffic_0: RigidObjectCfg = traffic_body(0)
    traffic_1: RigidObjectCfg = traffic_body(1)
    traffic_2: RigidObjectCfg = traffic_body(2)
    traffic_3: RigidObjectCfg = traffic_body(3)


@configclass
class TrafficObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        traffic = ObsTerm(func=mdp.nearest_traffic, params={"k": 2})     # 10

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    capsized = DoneTerm(func=mdp.capsized)
    not_finite = DoneTerm(func=mdp.not_finite)
    hit_traffic = DoneTerm(func=mdp.hit_traffic)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class FloatTrafficEnvCfg(UsvFloatManagerEnvCfg):
    scene: TrafficSceneCfg = TrafficSceneCfg(num_envs=16, env_spacing=100.0, replicate_physics=True)
    traffic: TrafficCfg = TrafficCfg()
    observations: TrafficObservationsCfg = TrafficObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
