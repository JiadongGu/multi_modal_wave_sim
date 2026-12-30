"""Another boat in a task: the one of a boat file (docs/BOATS.md) in place of our standard ASV.

    cfg = with_boat(cfg, "catamaran")            # boats/catamaran.yaml, or a path; None: nothing changes
    USV_BOAT=catamaran ./isaaclab.sh -p ...      # the same for every task of any script, training too

It sets the hull, the body with its mass and inertia, drag, propellers, the drawn model and the places of the sensors a task has. Which
sensors a task has is the task's business; a boat without one of them is refused if the task steers by it. Before or after `with_scenario`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
from pathlib import Path

import numpy as np

from usv_core import HullGeometry
from usv_core.boatfile import build, load

from .asv import SENSORS, in_body


def with_boat(cfg, name):
    """This task with the boat of that name or file. Changes and returns cfg."""
    if name is None:
        return cfg
    asked = os.environ.get("USV_BOAT")
    if asked and asked != str(name):
        raise ValueError(f"two boats are asked for: {name} here and USV_BOAT={asked}. Leave one out.")
    import isaaclab.sim as sim_utils

    from .tasks.usv_env_cfg import HULL, RAISED_BOW
    from .asv import BOW

    boat = load(name)
    made = build(boat)
    cfg.boat, cfg.thruster, cfg.damping = str(name), made.thruster, made.damping
    cfg.added_mass, cfg.rom = made.added_mass or cfg.added_mass, made.rom or cfg.rom
    if made.model is None:                                             # built_in: only its bow can differ from today's
        cfg.hull = dataclasses.replace(HULL, bow_freeboard=BOW if boat["motion.raised_bow"] or RAISED_BOW else None)
    else:
        cfg.hull = made.hull
        body, mass = cfg.scene.boat, HullGeometry(made.hull).mass
        body.spawn = sim_utils.UsdFileCfg(usd_path=boat_usd(made, boat.path("model.file")), rigid_props=body.spawn.rigid_props,
                                          mass_props=sim_utils.MassPropertiesCfg(mass=mass))
        body.init_state.pos = (0.0, 0.0, made.hull.com[2])
        cfg.scene.aft_cam = None
        print(f"[boat] {boat.name}: {mass:.0f} kg, {made.hull.draft:.2f} m deep. A policy trained on another boat is not promised to work.",
              flush=True)
    place_sensors(cfg)
    return cfg


def place_sensors(cfg) -> None:
    """The sensors this task has, where the file of cfg.boat puts them; says so if it cannot be."""
    from .tasks.usv_env_cfg import looking

    boat = load(cfg.boat)
    made = build(boat)
    at = {k: in_body(p, made.hull.com) for k, p in made.sensors.items()}
    ours, s = made.model is None, cfg.scenario
    if s is not None:
        bow = cfg.hull.bow_freeboard is not None
        if s.boat.raised_bow != bow:
            raise ValueError(f"boat.raised_bow: the scenario says {'yes' if s.boat.raised_bow else 'no'}, the boat {boat.name} has "
                             f"{'the raised' if bow else 'the low' if ours else 'its own'} bow. Make the scenario fit"
                             + (", or motion.raised_bow in the boat file." if ours else ": raised_bow: no."))
        if s.spray.detail != "off" and not ours:
            raise ValueError(f"spray.detail: the splash is made for the bow of our ASV and cannot be had for {boat.name}. Set it to off.")
        if s.boat.camera != "off" and cfg.scene.top_cam is not None and "camera" not in at:
            raise ValueError(f"boat.camera: the scenario wants a camera, but {boat.name} has none. Give sensors.camera a place.")
    if cfg.scene.top_cam is not None:
        if "camera" in at:
            cfg.scene.top_cam.offset.pos = at["camera"]
            cfg.scene.top_cam.offset.rot = looking(boat["sensors.camera_down_deg"], boat["sensors.camera_left_deg"])
        else:
            cfg.scene.top_cam = None
    if cfg.scene.imu is not None:
        if "imu" in at:
            cfg.scene.imu.offset.pos = at["imu"]
        else:
            cfg.scene.imu = None
    if cfg.lidar is not None:
        if "lidar" not in at:
            if getattr(cfg, "corridor", None) is not None:
                raise ValueError(f"this task steers by its lidar, but {boat.name} has none. Give sensors.lidar a place.")
            cfg.lidar = None
        elif not (ours and at["lidar"] == in_body(SENSORS["lidar"][0])):   # at its standard place the task decides: some have an old height
            cfg.lidar = dataclasses.replace(cfg.lidar, mount=at["lidar"])


def policy_note(cfg, run) -> str | None:
    """A sentence if the policy in this skrl run folder was trained on another boat than that of cfg."""
    try:
        text = (Path(run) / "params" / "env.yaml").read_text()
    except OSError:
        return None
    trained = next((line.split(":", 1)[1].strip().strip("'\"") for line in text.splitlines() if line.startswith("boat:")), "null")
    name = lambda b: "asv" if b in (None, "null", "") else Path(b).stem
    if name(trained) == name(cfg.boat):
        return None
    return f"[boat] This policy was trained on {name(trained)} and now drives {name(cfg.boat)}: it is not promised to work."


# ---- the picture

PHYSICS = ("RigidBodyAPI", "CollisionAPI", "ArticulationRootAPI", "Joint", "MassAPI")


def boat_usd(made, source) -> str:
    """The drawn model about the centre of mass as a USD file (written once, kept by its content), and its path. A USD model is taken in as
    it is, with its materials, unless it has physics of its own; others as one mesh with a colour for each face."""
    from .assets import CACHE

    model = made.model
    shift = model.shift - np.array(made.drawn_origin) - np.array(made.hull.com)
    tri = model.tri - np.array(made.drawn_origin) - np.array(made.hull.com)
    inside = _reference(Path(source), model.turn, shift) or _mesh(tri, model.says.get("colour"))
    text = f'''#usda 1.0
(
    defaultPrim = "Boat"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "Boat" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
{inside}
}}
'''
    path = CACHE / f"boat_{Path(source).stem}_{hashlib.sha256(text.encode()).hexdigest()[:10]}.usda"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(text)
        tmp.replace(path)
    return str(path)


def _reference(source: Path, turn, shift) -> str | None:
    if not source.suffix.lower().startswith(".usd"):
        return None
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(source))
    root = stage.GetDefaultPrim()
    if not root or root.GetParent() != stage.GetPseudoRoot():
        return None
    for p in stage.Traverse(Usd.TraverseInstanceProxies()):
        outside = p.IsA(UsdGeom.Mesh) and not p.GetPath().HasPrefix(root.GetPath())
        if outside or any(w in s for s in (*map(str, p.GetAppliedSchemas()), str(p.GetTypeName())) for w in PHYSICS):
            return None
    rows = ", ".join(f"({a:.9g}, {b:.9g}, {c:.9g}, {w})" for (a, b, c), w in zip([*turn, shift], (0, 0, 0, 1)))
    return f'''    def Xform "drawn"
    {{
        matrix4d xformOp:transform = ( {rows} )
        uniform token[] xformOpOrder = ["xformOp:transform"]

        def "model" (
            prepend references = @{source}@
        )
        {{
        }}
    }}'''


def _mesh(tri, colour) -> str:
    points, index = np.unique(np.round(tri.reshape(-1, 3), 5), axis=0, return_inverse=True)
    colour = np.full((1, 3), 0.55) if colour is None else colour
    row = lambda v: ", ".join("({:.5g}, {:.5g}, {:.5g})".format(*q) for q in v)
    return f'''    def Mesh "mesh"
    {{
        uniform bool doubleSided = 1
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [{", ".join("3" for _ in tri)}]
        int[] faceVertexIndices = [{", ".join(map(str, index.reshape(-1)))}]
        point3f[] points = [{row(points)}]
        color3f[] primvars:displayColor = [{row(colour)}] (
            interpolation = "{'constant' if len(colour) == 1 else 'uniform'}"
        )
        float3[] extent = [{row([points.min(0), points.max(0)])}]
    }}'''
