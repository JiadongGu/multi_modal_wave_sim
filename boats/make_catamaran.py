"""Make the 3D model of our example catamaran, catamaran.obj and .mtl: two hulls, a bridge, a mast for the sensors. Nothing here is a real boat.

    python boats/make_catamaran.py

4.9 m long, 2.4 m wide, metres, x ahead, z up from the keels. Every part is closed; parts may overlap.
"""

from pathlib import Path

import numpy as np

LENGTH, HULL, APART = 4.9, 0.44, 1.96             # length, breadth of one hull, distance between their middles
SIDE = 0.62                                       # height of the sides amidships
COLOURS = {"hull": (0.80, 0.82, 0.83), "bridge": (0.10, 0.11, 0.12), "orange": (0.80, 0.16, 0.02), "sensor": (0.03, 0.03, 0.035)}


def hull(y):
    """Rounded sections, a fine bow with some sheer, a stern cut off at 0.8 of the breadth."""
    x = LENGTH / 2 * np.sin(np.linspace(-np.pi / 2, np.pi / 2, 49))
    s = x[:, None] / LENGTH + 0.5                 # 0 at the stern, 1 at the bow
    half = HULL / 2 * np.where(s < 0.55, 0.8 + 0.2 * np.sin(np.pi / 2 * s / 0.55), np.maximum(1 - np.maximum((s - 0.55) / 0.45, 0) ** 2.2, 0.03))
    keel, deck = 0.30 * np.maximum((s - 0.7) / 0.3, 0) ** 2, SIDE + 0.12 * np.maximum((s - 0.4) / 0.6, 0) ** 2
    a = np.linspace(-np.pi / 2, np.pi / 2, 17)[None]
    round_y, round_z = half * np.sin(a), keel + 0.26 * (1 - np.cos(a) ** 0.8)
    ring = np.stack([np.c_[-half, round_y, half], np.c_[deck, round_z, deck]], -1)
    n, m = ring.shape[:2]
    p = np.concatenate([np.repeat(x[:, None], m, 1)[..., None], ring + [y, 0]], -1).reshape(-1, 3)
    at = lambda i, k: i * m + k % m
    f = [(at(i, k), at(i, k + 1), at(i + 1, k + 1), at(i + 1, k)) for i in range(n - 1) for k in range(m)]
    return p, [q[::-1] for q in f] + [tuple(range(m)), tuple(at(n - 1, k) for k in range(m))[::-1]]


def box(low, high):
    p = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]) * (np.array(high) - low) + low
    return p, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def drum(at, radius, height, n=24):
    a = 2 * np.pi * np.arange(n) / n
    ring = np.c_[at[0] + radius * np.cos(a), at[1] + radius * np.sin(a)]
    p = np.r_[np.c_[ring, 0 * a + at[2]], np.c_[ring, 0 * a + at[2] + height]]
    return p, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))]


def parts():
    """(name, colour, points, faces), faces looking out."""
    s = APART / 2
    yield "port", "hull", *hull(s)
    yield "starboard", "hull", *hull(-s)
    for name, x in (("beam_aft", -1.5), ("beam_fore", 0.9)):
        yield name, "bridge", *box((x, -s, 0.56), (x + 0.16, s, 0.70))
    yield "bridge", "bridge", *box((-1.55, -0.72, 0.66), (1.15, 0.72, 0.74))
    yield "case", "orange", *box((-1.2, -0.42, 0.74), (0.1, 0.42, 1.08))
    for name, y in (("leg_port", 0.5), ("leg_starboard", -0.5)):
        yield name, "bridge", *box((0.42, y - 0.03, 0.74), (0.48, y + 0.03, 1.75))
    yield "bar", "bridge", *box((0.42, -0.53, 1.75), (0.48, 0.53, 1.81))
    yield "lidar", "sensor", *drum((0.45, 0.0, 1.81), 0.06, 0.10)
    yield "camera", "sensor", *box((0.48, -0.06, 1.64), (0.60, 0.06, 1.74))
    yield "camera_foot", "bridge", *box((0.44, -0.02, 1.68), (0.49, 0.02, 1.76))
    for name, y in (("motor_port", s), ("motor_starboard", -s)):
        yield name, "sensor", *box((-2.62, y - 0.07, 0.35), (-2.42, y + 0.07, 0.80))
        yield name + "_leg", "sensor", *box((-2.58, y - 0.025, 0.05), (-2.48, y + 0.025, 0.36))


if __name__ == "__main__":
    here, lines, start = Path(__file__).parent, ["# made by make_catamaran.py", "mtllib catamaran.mtl"], 1
    for name, colour, p, f in parts():
        lines += [f"o {name}", f"usemtl {colour}", *("v {:.4f} {:.4f} {:.4f}".format(*q) for q in p)]
        lines += ["f " + " ".join(str(i + start) for i in q) for q in f]
        start += len(p)
    (here / "catamaran.obj").write_text("\n".join(lines) + "\n")
    (here / "catamaran.mtl").write_text("".join("newmtl {}\nKd {} {} {}\n".format(n, *c) for n, c in COLOURS.items()))
