"""Demo: the ego boat plus a physics-driven 60 m tanker per world, 25 m to port on a steady course. No learning.

The scenario the refuelling task (T1) builds on. Ends when the ego touches the tanker or drifts more than 80 m
from it. Tiles are 150 m apart and the drawn water patch is 100 m so the tanker stays on its own tile's sea.
"""

from __future__ import annotations

from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from usv_lab import mdp

from .usv_env_cfg import TANKER_BODY
from .usv_manager_env_cfg import TankerCfg, UsvFloatManagerEnvCfg


@configclass
class TerminationsCfg:
    capsized = DoneTerm(func=mdp.capsized)
    not_finite = DoneTerm(func=mdp.not_finite)
    touched_tanker = DoneTerm(func=mdp.touched_vessel)
    lost_tanker = DoneTerm(func=mdp.vessel_too_far, params={"max_distance": 80.0})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class FloatTankerEnvCfg(UsvFloatManagerEnvCfg):
    tanker: TankerCfg = TankerCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    water_patch_size = 100.0

    def __post_init__(self):
        super().__post_init__()
        self.scene.tanker = TANKER_BODY
        self.scene.env_spacing = 150.0
