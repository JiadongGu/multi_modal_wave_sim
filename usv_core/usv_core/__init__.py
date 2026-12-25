"""usv_core: vessel physics for many boats at once, as plain PyTorch.

Every function takes and returns batches with a leading dimension N (one row
per environment), so one boat and four thousand boats are the same code.
Nothing here imports Isaac Sim or Isaac Lab; the environment converts at its
boundary and calls in. Conventions live in `conventions.py`.
"""

from .conventions import (
    BodyState,
    Wrench,
    body_to_world,
    quat_to_matrix,
    world_to_body,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)
from .model import Composite, HullModel, ModelContext, ZeroModel
from .adapters import ConventionAdapter
from .spectrum import SeaCfg, WaveComponents
from .seastate import SEA_STATES, check_steepness, code_of, sea_state, steepness
from .waves import FlatWater, SeaView, SineWaveField, WaveField
from .fleet import Fleet, VesselGroup
from .traffic import Traffic, course_conflicts, encounter, quat_from_euler
from .world import (Berths, Shape, VesselBoxes, WorldObjects, box, capsule, circle, footprint_outline, place_outline,
                    polyline, ray_ranges)
from .safe_speed import SafeSpeedCfg, SafeSpeeds, safe_speeds, vo_penalty
from .safe_pilot import SafeSpeedPilot, SafeSpeedPilotCfg
from .corridor import (CorridorCfg, CorridorTrafficCfg, build_corridor, corridor_ends, corridor_lanes, corridor_slots,
                       place_corridor_traffic)
from .hull import ColumnBuoyancy, HullCfg, HullGeometry
from .damping import DampingCfg, HydroDamping
from .added_mass import AddedMass, AddedMassCfg, without_heave_pitch
from .planing import PlaningCfg
from .autopilot import (Autopilot, AutopilotCfg, SlotKeeper, SlotKeeperCfg, TransitPilot, TransitPilotCfg,
                        cruise_command, yaw_of)
from .propulsion import ActuatorCfg, Actuators, ThrusterCfg, TwinThruster
from .lidar import LidarCfg, LidarScan, SeaLidar
from .rom import RomCfg, RomSpec, TorchModel, make_stand_in, parse_size

__all__ = [
    "Autopilot",
    "AutopilotCfg",
    "SlotKeeper",
    "SlotKeeperCfg",
    "TransitPilot",
    "TransitPilotCfg",
    "cruise_command",
    "yaw_of",
    "ActuatorCfg",
    "AddedMass",
    "AddedMassCfg",
    "without_heave_pitch",
    "PlaningCfg",
    "Actuators",
    "ColumnBuoyancy",
    "Composite",
    "ConventionAdapter",
    "DampingCfg",
    "FlatWater",
    "Berths",
    "Fleet",
    "Shape",
    "CorridorCfg",
    "CorridorTrafficCfg",
    "SafeSpeedCfg",
    "SafeSpeedPilot",
    "SafeSpeedPilotCfg",
    "SafeSpeeds",
    "Traffic",
    "VesselBoxes",
    "build_corridor",
    "corridor_ends",
    "corridor_lanes",
    "corridor_slots",
    "place_corridor_traffic",
    "safe_speeds",
    "vo_penalty",
    "WorldObjects",
    "box",
    "capsule",
    "check_steepness",
    "circle",
    "code_of",
    "course_conflicts",
    "encounter",
    "footprint_outline",
    "place_outline",
    "polyline",
    "quat_from_euler",
    "sea_state",
    "steepness",
    "ray_ranges",
    "SeaView",
    "VesselGroup",
    "SEA_STATES",
    "SeaCfg",
    "SineWaveField",
    "ThrusterCfg",
    "TwinThruster",
    "WaveComponents",
    "WaveField",
    "HullCfg",
    "LidarCfg",
    "RomCfg",
    "RomSpec",
    "TorchModel",
    "make_stand_in",
    "parse_size",
    "LidarScan",
    "SeaLidar",
    "HullGeometry",
    "HullModel",
    "HydroDamping",
    "ModelContext",
    "ZeroModel",
    "BodyState",
    "Wrench",
    "body_to_world",
    "quat_to_matrix",
    "world_to_body",
    "wxyz_to_xyzw",
    "xyzw_to_wxyz",
]
