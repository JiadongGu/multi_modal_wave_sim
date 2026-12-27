"""Our standard boat: an unmanned surface vehicle with one hull, a camera, a lidar and an IMU.

    from usv_lab.asv import SENSORS, AsvHull, asv_usd
    path = asv_usd(full=False)          # writes ~/.cache/usv_lab/asv_<light|full>_<hash>.usda once, returns its path

What the physics knows is the 6.10 x 2.72 x 0.60 m Wigley hull the tasks have always used. The drawn hull (asv_mesh.py) follows
it within 3 cm up to the deck line with the raised bow, 0.97 m at the stem; the tasks float on that bow with USV_BOW=raised, on
the old low one otherwise (tasks/usv_env_cfg.py). Above the line looks are free:
  after deck   the Wigley stern is pointed; aft of midship the drawn deck keeps its breadth, to carry the two pods that hang where
               ThrusterCfg pushes. **This overhang, 0.40 m above the water, pushes no water in the physics**; nor do the pods
  solid        `AsvHull.outline` is what stops spray (usv_core.interference): hull, after deck and deck as drawn, within 3 cm
               (tests/test_asv.py). House, arch and drive covers stand on the deck and do not stop spray; the picture's depth
               hides what is behind or inside them
SENSORS is the one place for where the sensors are: the mesh draws them there, and the tasks mount camera, IMU and lidar there.
The exceptions are the 13 tasks in OLD_LIDAR_HEIGHTS: they simulate the lidar lower than it is drawn, inside the drawn house. The
simulated lidar does not see its own boat, so they run as they always did.

Frame here: x forward from midship, y port, z up from the still waterline [m]. The body frame of the tasks is about the centre of
mass, 0.1 m under the waterline: `in_body`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from usv_core import HullCfg

L, B, T, F, BOW = 6.10, 2.72, 0.60, 0.40, 0.97                      # length, beam, draft, freeboard, freeboard at the stem
COM = (0.0, 0.0, -0.1)                                              # the tasks' centre of mass
SCREWS = tuple((-0.42 * L, side * 0.22 * B, -0.55 * T) for side in (1, -1))         # ThrusterCfg's default places
SENSORS = {                                                         # place [m], degrees down, degrees to port from ahead
    "camera": ((1.00, 0.0, 1.55), 10.0, 0.0),                       # high enough that the level lidar looks under it
    "lidar": ((0.0, 0.0, 1.40), 0.0, 0.0),
    "imu": ((0.0, 0.0, 0.40), 0.0, 0.0),                            # deck line, under the house
    "aft_camera": ((-1.56, 0.0, 1.80), 14.0, 180.0),                # an option: in no task by default
}

# [m] above the still water: tasks whose policies were trained, and are still tested, with a lower lidar, from before its place was
# decided (1.4 m). 0.6 m was the corridor's first height, 1.0 m half of the study that compared heights. Do not add new ones.
OLD_LIDAR_HEIGHTS = {
    "Usv-Corridor-v0": 0.6, "Usv-Corridor-Waves-v0": 0.6, "Usv-Corridor-SS3-v0": 0.6, "Usv-Corridor-SS4-v0": 0.6,
    "Usv-Corridor-VOP-Rew-v0": 0.6, "Usv-Corridor-VOP-In-v0": 0.6, "Usv-Corridor-VOP-Both-v0": 0.6,
    "Usv-Corridor-Waves-VOP-Both-v0": 0.6, "Usv-Corridor-Waves-VOP-Wave-v0": 0.6,
    "Usv-Corridor-L10-v0": 1.0, "Usv-Corridor-Waves-L10-v0": 1.0, "Usv-Corridor-SS3-L10-v0": 1.0, "Usv-Corridor-SS4-L10-v0": 1.0,
}


def in_body(place, com=COM) -> tuple[float, float, float]:
    """A place of this file in the body frame (about the centre of mass)."""
    return tuple(p - c for p, c in zip(place, com))


# ---- the lines of the boat (numpy); mesh and outline both come from here

STERN = -3.075


def half(x, z=0.0):
    """Half breadth of the hull of the physics."""
    return B / 2 * np.clip(1 - (2 * x / L) ** 2, 0, 1) * np.where(z < 0, 1 - (np.minimum(z, 0) / T) ** 2, 1.0)


def sheer(x):
    """Deck line of the physics (HullCfg.bow_rise)."""
    return F + (BOW - F) * (2 * np.maximum(x, 0) / L) ** 2


def _rim(points: int = 720):
    """The deck's edge seen from above, a closed curve [points, 2]: along the hull, but aft of midship it keeps its breadth."""
    x = np.linspace(-0.45, 3.03, 80)
    fore = np.c_[x[::-1], half(x[::-1]) + 0.006]
    aft = _smooth(np.array([fore[-1], (-1.0, 1.262), (-1.6, 1.140), (-2.2, 0.995), (-2.93, 0.800)]), 10)[1:]
    side = np.r_[fore, aft, [(-3.050, 0.745), (STERN, 0.62), (STERN, 0.33)]]
    q = np.r_[[(3.066, 0.0)], side, [(STERN, 0.0)], side[::-1] * [1, -1]]
    q = np.r_[q, q[:1]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], points + 1)[:-1]
    q = np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])]
    k = np.arange(-6, 7)                                                            # corners rounded
    w = np.exp(-((k / 1.6) ** 2) / 2)
    return sum(np.roll(q, i, 0) * v for i, v in zip(k, w / w.sum()))


def _smooth(p, n):
    """Soft curve through points [k, 2], n steps between two (Catmull-Rom, end slopes from the end pieces)."""
    q = np.r_[[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]]
    u = (np.arange(n) / n)[:, None]
    out = [0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u**2 + (3 * b - a - 3 * c + d) * u**3)
           for a, b, c, d in zip(q, q[1:], q[2:], q[3:])]
    return np.r_[np.concatenate(out), p[-1:]]


RIM = _rim()
_PORT = RIM[RIM[:, 1] >= 0][np.argsort(RIM[RIM[:, 1] >= 0][:, 0], kind="stable")]


def width(x):
    """Half breadth of the deck, edge included."""
    return np.interp(x, _PORT[:, 0], _PORT[:, 1])


def edge(x):
    """(lower, upper) height of the deck's edge: 12 cm thick aft, 4 cm at the stem, so the bow stays low for the camera."""
    aft = np.clip((-0.6 - x) / 1.8, 0, 1)
    low = sheer(x) + 0.055 * aft * aft * (3 - 2 * aft)
    return low, np.maximum(sheer(x) + 0.125 - 0.085 * np.clip((x + 0.4) / 3.2, 0, 1) ** 1.2, low + 0.03)


def deck(x, y):
    """Height of the deck: its edge and up to 4.5 cm of camber."""
    w = np.maximum(width(x), 0.02)
    camber = 0.045 * np.clip(w / 0.7, 0, 1) * np.clip((x - STERN) / 0.45, 0, 1)
    return edge(x)[1] + camber * (1 - np.clip(y / w, -1, 1) ** 2)


@dataclass
class AsvHull(HullCfg):
    """The same hull for the physics, whatever its bow_freeboard; for spray, the solid boat as it is drawn."""

    def outline(self, x: torch.Tensor, z: torch.Tensor):
        """(half breadth at (x, z), height of the deck at x), as usv_core.interference.outline: the first is negative outside."""
        key = (x.device, x.dtype)
        tables = self.__dict__.setdefault("_tables", {})
        if key not in tables:
            g = np.linspace(-3.2, 3.2, 1281)                                                       # every 5 mm
            columns = np.stack([sheer(g), width(g), *edge(g), deck(g, 0.6 * width(g))])            # a middling camber
            tables[key] = torch.tensor(columns, device=x.device, dtype=x.dtype)
        u = ((x + 3.2) / 0.005).clamp(0, 1279.999)
        i = u.long()
        line, wide, low, _, top = torch.lerp(tables[key][:, i], tables[key][:, i + 1], u - i)
        body = B / 2 * (1 - (2 * x / L) ** 2).clamp_min(0) * (1 - (-z / T).clamp(0, 1) ** 2)
        spread = ((z - line) / (low - line).clamp_min(1e-3)).clamp(0, 1)                           # the overhang's underside
        above = z > line
        broad = torch.where(above, body + (wide - body) * spread, body)
        fore, aft = torch.where(above, 3.066, L / 2), torch.where(above & (spread >= 1), -STERN, L / 2)
        off = (x - fore).clamp_min(0) + (-x - aft).clamp_min(0) + (-T - z).clamp_min(0)            # past the ends, or under the keel
        return torch.where(off > 0, -off, broad), top


def asv_usd(full: bool = False) -> str:
    """Path of the drawn boat as a USD file, built on first use: light (for thousands of boats) or full (for videos)."""
    from . import asv_mesh
    from .assets import CACHE

    source = b"".join(p.read_bytes() for p in (Path(__file__), Path(asv_mesh.__file__)))
    path = CACHE / f"asv_{'full' if full else 'light'}_{hashlib.sha256(source).hexdigest()[:10]}.usda"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{id(path)}.tmp")
        tmp.write_text(asv_mesh.usda(full))
        tmp.replace(path)                                           # atomic: two processes starting at once never read half a file
    return str(path)
