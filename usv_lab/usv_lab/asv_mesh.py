"""The drawn shape of our standard boat (asv.py), made from nothing but numbers: bars, boxes, lathe work, lofts.

    text = usda(full=True)              # the boat as USD text, about its centre of mass

One set of parts, two versions: `full` for videos, light for thousands of boats (fewer sides to everything round, the smallest
parts left out). A part is a triangle mesh with a material's name; in USD all parts of one material are one mesh. The boat is
drawn only: no part of it collides or weighs anything.
"""

from __future__ import annotations

import math

import numpy as np

from .asv import BOW, COM, F, L, RIM, SCREWS, SENSORS, STERN, T, deck, edge, half, sheer, width

MATERIALS = {  # colour (linear), roughness, metal, clear coat
    "hull": ((0.215, 0.228, 0.236), 0.50, 0, 0.04),
    "grey": ((0.13, 0.14, 0.145), 0.50, 0, 0.05),
    "bottom": ((0.022, 0.025, 0.030), 0.50, 0, 0),
    "orange": ((0.62, 0.082, 0.004), 0.62, 0, 0),
    "patch": ((0.040, 0.043, 0.046), 0.78, 0, 0),
    "rubber": ((0.012, 0.012, 0.013), 0.55, 0, 0),
    "plastic": ((0.016, 0.016, 0.018), 0.42, 0, 0),
    "frame": ((0.028, 0.029, 0.031), 0.34, 0, 0.3),
    "steel": ((0.60, 0.60, 0.60), 0.24, 1, 0),
    "line": ((0.30, 0.31, 0.32), 0.35, 0.6, 0),
    "white": ((0.70, 0.70, 0.68), 0.30, 0, 0.3),
    "screen": ((0.004, 0.006, 0.010), 0.05, 0, 0),
    "solar": ((0.006, 0.009, 0.022), 0.12, 0, 0.8),
    "lamp": ((0.80, 0.82, 0.80), 0.08, 0, 0),
    "red": ((0.42, 0.012, 0.010), 0.28, 0, 0.3),
    "green": ((0.010, 0.22, 0.05), 0.28, 0, 0.3),
    "prop": ((0.45, 0.43, 0.38), 0.28, 1, 0),
}
SMALL = {  # parts the light version leaves out
    "bolt", "cable", "camera_cable", "camera_fin", "camera_ring", "cell_line", "dog", "door_catch", "door_hinge", "drive_vent",
    "eye_foot", "flood_arm", "hinge", "lidar_fin", "lid_handle", "light_foot", "port_bar", "strut_foot", "bollard_pin", "filler",
}  # fmt: skip


class Parts:
    """Collects parts: (name, material, points [n, 3], triangles [m, 3], normals [n, 3])."""

    def __init__(self, full: bool = True):
        self.full, self.list = full, []

    def add(self, mesh, mat, name, crease=38.0, mirror=False):
        if not self.full and name.removesuffix("_r") in SMALL:
            return
        for side in (1, -1) if mirror else (1,):
            v, f, n = split(mesh[0] * [1, side, 1], mesh[1][:, ::side], crease)
            self.list.append((name + ("" if side > 0 else "_r"), mat, v, f, n))


def split(v, f, crease):  # normals: faces that meet at less than `crease` degrees share one, others have a sharp edge
    p = v[f]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(fn, axis=1)
    ok = area > 1e-12
    f, p, fn, area = f[ok], p[ok], fn[ok], area[ok]
    un = fn / area[:, None]
    key = np.unique(np.round(v, 6), axis=0, return_inverse=True)[1].reshape(-1)
    c = key[f].ravel()
    face = np.repeat(np.arange(len(f)), 3)
    order = np.argsort(c, kind="stable")
    c_, fa = c[order], face[order]
    start = np.r_[0, np.nonzero(np.diff(c_))[0] + 1, len(c_)]
    out = np.zeros((len(c_), 3))
    cosc = math.cos(math.radians(crease))
    size = np.diff(start)
    for k in np.unique(size):  # all corners with the same number of faces at once
        i = start[:-1][size == k]
        idx = i[:, None] + np.arange(k)
        ff = fa[idx]
        a = un[ff]
        w = area[ff]
        near = np.einsum("nid,njd->nij", a, a) > cosc
        s = np.einsum("nij,nj,njd->nid", near, w, a)
        out[idx.ravel()] = s.reshape(-1, 3)
    n = np.empty_like(out)
    n[order] = out
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    pos = p.reshape(-1, 3)
    q, inv = np.unique(np.round(np.c_[pos, n], 5), axis=0, return_inverse=True)
    return q[:, :3], inv.reshape(-1, 3), q[:, 3:]


# ---- forms

_full = True  # set by build(): the light version has fewer sides to everything


def _n(count, least=3):
    return count if _full else max(least, round(count * 0.34))


def grid(P, closed_u=False, closed_v=False, flip=False):  # P [a, b, 3] -> triangles
    a, b = P.shape[:2]
    i, j = np.meshgrid(np.arange(a if closed_u else a - 1), np.arange(b if closed_v else b - 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    I, J = (i + 1) % a, (j + 1) % b
    q = lambda x, y: x * b + y
    f = np.r_[np.c_[q(i, j), q(I, j), q(I, J)], np.c_[q(i, j), q(I, J), q(i, J)]]
    return P.reshape(-1, 3), f[:, ::-1] if flip else f


def join(*ms):
    v, f, n = [], [], 0
    for m in ms:
        v.append(m[0])
        f.append(m[1] + n)
        n += len(m[0])
    return np.concatenate(v), np.concatenate(f)


def fan(ring, flip=False):
    c = ring.mean(0)
    n = len(ring)
    i = np.arange(n)
    f = np.c_[i, (i + 1) % n, np.full(n, n)]
    return np.r_[ring, c[None]], f[:, ::-1] if flip else f


def frames(path, up=(0, 0, 1.0)):
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    s = np.cross(np.broadcast_to(up, t.shape), t)
    bad = np.linalg.norm(s, axis=1) < 1e-3
    s[bad] = np.cross([1.0, 0, 0], t[bad])
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    return t, s, np.cross(t, s)


def sweep(path, r, n=16, cap=True, up=(0, 0, 1.0)):  # round bar along a path
    path = np.asarray(path, float)
    t, s, u = frames(path, up)
    n = _n(n, 5)
    a = np.arange(n) / n * 2 * np.pi
    c = np.c_[np.cos(a), np.sin(a)]
    r = np.broadcast_to(np.asarray(r, float), len(path))
    P = path[:, None] + (s[:, None] * c[None, :, :1] + u[:, None] * c[None, :, 1:]) * r[:, None, None]
    ms = [grid(P, closed_v=True)]
    cap and ms.extend([fan(P[0], flip=False), fan(P[-1], flip=True)])
    v, f = join(*ms)
    return v, f


def bend(pts, r=0.08, n=7):  # straight bars with rounded corners
    p = np.asarray(pts, float)
    out = [p[0]]
    for a, b, c in zip(p, p[1:], p[2:]):
        u, w = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        k = min(r, 0.45 * np.linalg.norm(a - b), 0.45 * np.linalg.norm(c - b))
        s = np.linspace(0, 1, _n(n))[:, None]
        A, C = b + u * k, b + w * k
        out.extend((1 - s) ** 2 * A + 2 * s * (1 - s) * b + s**2 * C)
    out.append(p[-1])
    return np.array(out)


def rbox(size, r=0.01, at=(0, 0, 0), n=4, rot=None):  # box with round edges
    h = np.asarray(size) / 2
    if not _full:
        r, n = 0.0, 0
    r = min(r, h.min() * 0.98)
    e = lambda H: np.r_[-(H - r) - r * np.linspace(1, 0, n + 1), (H - r) + r * np.linspace(0, 1, n + 1)]
    ms = []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        A, B = np.meshgrid(e(h[i]), e(h[j]), indexing="ij")
        for s in (1, -1):
            P = np.zeros(A.shape + (3,))
            P[..., i], P[..., j], P[..., k] = A, B, s * h[k]
            ms.append(grid(P, flip=s < 0))
    v, f = join(*ms)
    c = np.clip(v, -(h - r), h - r)
    d = v - c
    v = c + r * d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    v = v if rot is None else v @ np.asarray(rot).T
    return v + at, f


def rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array({ "x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]], "z": [[c, -s, 0],
            [s, c, 0], [0, 0, 1]], }[axis])


def move(m, R=None, at=(0, 0, 0)):
    return (m[0] if R is None else m[0] @ R.T) + at, m[1]


def turn(prof, n=40, at=(0, 0, 0), R=None):  # turned on a lathe: prof [(radius, height)]
    n = _n(n, 6)
    p = np.asarray(prof, float)
    a = np.arange(n) / n * 2 * np.pi
    P = np.stack([p[:, :1] * np.cos(a), p[:, :1] * np.sin(a), np.repeat(p[:, 1:], n, 1)], -1)
    m = grid(P, closed_v=True, flip=True)
    return move(m, R, at)


def loft(rings, cap=True, flip=False):
    P = np.asarray(rings)
    ms = [grid(P, closed_v=True, flip=flip)]
    cap and ms.extend([fan(P[0], flip=flip), fan(P[-1], flip=not flip)])
    return join(*ms)


def soft(poly, r=0.03, n=6):  # polygon with rounded corners
    p = np.asarray(poly, float)
    q = np.r_[p[-1:], p, p[:1]]
    out = []
    for a, b, c in zip(q, q[1:], q[2:]):
        u, w = a - b, c - b
        k = min(r, 0.48 * np.linalg.norm(u), 0.48 * np.linalg.norm(w))
        s = np.linspace(0, 1, n)[:, None]
        A, C = b + u / np.linalg.norm(u) * k, b + w / np.linalg.norm(w) * k
        out.extend((1 - s) ** 2 * A + 2 * s * (1 - s) * b + s**2 * C)
    return np.array(out)


def frame_of(x_axis, normal):  # rotation whose x lies along x_axis and z along the normal
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    a = np.asarray(x_axis, float)
    a = a - n * (a @ n)
    a /= np.linalg.norm(a)
    return np.stack([a, np.cross(n, a), n], 1)


def on_deck(x, y):  # a place on the deck and the frame there
    e = 0.02
    n = np.array([-(deck(x + e, y) - deck(x - e, y)) / 2 / e, -(deck(x, y + e) - deck(x, y - e)) / 2 / e, 1.0])
    return np.array([x, y, float(deck(x, y))]), frame_of((1, 0, 0), n)


def put(b, mesh, place, mat, name, crease=38.0):
    p, R = place
    b.add(move(mesh, R, p), mat, name, crease)


def hull(b):
    x = L / 2 * np.sin(np.linspace(-np.pi / 2, np.pi / 2, _n(181)))
    end = np.clip((L / 2 - np.abs(x)) / 0.55, 0, 1)
    under = -T * np.sin(np.linspace(np.pi / 2, 0, _n(25)))
    paint = 0.085  # the dark paint ends 8.5 cm above the water

    def rows(zs):  # zs: heights as functions of x, with what they stand out
        return np.stack([np.c_[x, half(x, z) + d * end, z] for z, d in zs], 1)

    flat = lambda z, d=0.0: (np.full(len(x), z), d)
    low = rows([flat(z) for z in under] + [flat(paint)])
    b.add(grid(low, flip=True), "bottom", "bottom", 24, mirror=True)
    s = sheer(x)
    k = paint + 0.52 * (s - paint)  # a knuckle halfway up: 2.4 cm out, sharp above, so that it throws a shadow line
    swell = [(paint + (k - paint) * t, 0.024 * t**2) for t in (0.25, 0.5, 0.75, 0.92, 1.0)]
    side = rows([flat(paint), flat(paint + 0.02)] + swell + [(k + 0.012, 0.002)])
    b.add(grid(side, flip=True), "hull", "side", 24, mirror=True)
    side = rows([(k + 0.012, 0.002), (k + 0.016, 0)] + [(k + (s - k) * t, 0) for t in (0.3, 0.6, 0.9, 1.0)])
    b.add(grid(side, flip=True), "grey", "side_upper", 24, mirror=True)
    for d, r in ((L / 2, 0.020), (-L / 2, 0.016)):  # stem and stern bars
        z = np.linspace(-T, paint, 12)
        b.add(sweep(np.c_[0 * z + d, 0 * z, z], r, 16, up=(1, 0, 0.0)), "bottom", "stem_low", 50)
        z = np.linspace(paint, BOW + 0.01 if d > 0 else F + 0.02, 16)
        b.add(sweep(np.c_[0 * z + d, 0 * z, z], r, 16, up=(1, 0, 0.0)), "hull", "stem", 50)
    # moulding: underside, edge, rounded shoulder
    rim = RIM if b.full else RIM[::5]
    X, Y = rim.T
    c = np.roll(rim, -1, 0) - np.roll(rim, 1, 0)
    n = np.c_[c[:, 1], -c[:, 0]]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n *= np.sign((n * (rim - [-0.2, 0])).sum(1))[:, None]
    inner = np.clip(Y, -half(X), half(X))
    zb, zt = edge(X)
    rings = [np.c_[X, inner, sheer(X) - 0.002], np.c_[rim - n * 0.01, zb], np.c_[rim, zb + 0.008]]
    for a in np.linspace(np.pi / 2, 0, _n(6)):
        rings.append(np.c_[rim - n * 0.022 * (1 - math.sin(a)), zt - 0.022 * (1 - math.cos(a))])
    b.add(grid(np.stack(rings), closed_v=True), "grey", "moulding", 32)
    # rubbing strake around it: (out, up) of its outline
    path = np.c_[rim + n * 0.001, zb + 0.012 + 0.45 * (zt - zb - 0.034)]
    D = ((-0.001, -0.030), (0.015, -0.028), (0.022, -0.014), (0.0235, 0), (0.022, 0.014), (0.015, 0.028), (-0.001, 0.030))
    h = np.clip((zt - zb) / 0.10, 0.42, 1.0)
    b.add(grid(np.stack([path + np.c_[n * d, h * z] for d, z in D], 1), closed_u=True), "rubber", "strake", 40)
    z = np.linspace(0.70, BOW + 0.035, _n(40))
    end = np.clip(1 - np.minimum(z - 0.70, (BOW + 0.035 - z) * 2) / 0.05, 0, 1)
    r = 0.015 + 0.022 * np.sqrt(1 - end**2)
    b.add(sweep(np.c_[0 * z + L / 2 - 0.012, 0 * z, z], r, 24, up=(1, 0, 0.0)), "rubber", "bow_fender", 50)
    # deck
    xs = np.r_[STERN + 0.022, np.linspace(-3.02, 2.98, _n(150)), 3.035]
    v = np.linspace(-1, 1, _n(25))
    w = np.maximum(width(xs) - 0.020, 0.004)
    P = np.stack([np.repeat(xs[:, None], len(v), 1), w[:, None] * v, 0 * w[:, None] * v], -1)
    P[..., 2] = deck(P[..., 0], P[..., 1]) - 0.002
    P[:, [0, -1], 2] = edge(xs)[1][:, None]
    b.add(grid(P), "grey", "deck", 50)


def deck_works(b):
    def panel(x0, x1, v0, v1, r=0.05):  # non-skid sheet with round corners, v: share of the half breadth
        x = np.linspace(x0, x1, _n(26, 8))
        e = np.minimum(x - x0, x1 - x)
        cut = r - np.sqrt(np.maximum(r * r - np.maximum(r - e, 0) ** 2, 0))
        w = width(x) - 0.02
        a, c = w * v0 + cut, w * v1 - cut
        s = np.linspace(0, 1, _n(9))
        Y = a[:, None] + (c - a)[:, None] * s
        X = np.repeat(x[:, None], len(s), 1)
        P = np.stack([X, Y, deck(X, Y) + 0.004], -1)
        b.add(grid(P), "patch", "non_skid", 60)

    for s in (1, -1):
        for x0, x1 in ((-1.62, -0.98), (-0.92, -0.26), (-0.20, 0.46), (0.52, 1.18)):
            panel(x0, x1, *sorted((s * 0.70, s * 0.925)))
        panel(1.24, 1.98, *sorted((s * 0.50, s * 0.89)))
        panel(-2.28, -1.68, *sorted((s * 0.36, s * 0.90)))
    panel(2.04, 2.46, -0.86, 0.86)

    def hatch(x, y, lx, ly):  # coaming, lid, hinges, dogs
        at = on_deck(x, y)
        put(b, rbox((lx + 0.07, ly + 0.07, 0.060), 0.012, (0, 0, -0.007)), at, "line", "coaming")
        put(b, rbox((lx, ly, 0.040), 0.018, (0, 0, 0.022)), at, "grey", "lid")
        put(b, rbox((lx - 0.10, ly - 0.10, 0.006), 0.003, (0, 0, 0.043)), at, "patch", "lid_grip")
        for d in (-1, 1):
            put(b, rbox((0.030, 0.075, 0.026), 0.008, (-lx / 2 - 0.012, d * ly * 0.30, 0.036)), at, "steel", "hinge")
            put(b, sweep(bend([(lx / 2 - 0.035, d * ly * 0.30, 0.05), (lx / 2 + 0.03, d * ly * 0.30, 0.05), (lx / 2 + 0.03,
                    d * ly * 0.30, 0.02)], 0.012), 0.008, 10), at, "steel", "dog", 60)
        put(b, sweep(bend([(-0.06, -0.05, 0.044), (-0.06, -0.05, 0.070), (-0.06, 0.05, 0.070), (-0.06, 0.05, 0.044)],
                0.018), 0.007, 10), at, "steel", "lid_handle", 60)

    hatch(1.63, 0, 0.52, 0.56)
    hatch(-2.06, 0, 0.46, 0.50)
    put(b, turn([(0, 0.016), (0.095, 0.016), (0.108, 0.010), (0.112, 0)], 36), on_deck(-2.62, 0), "steel", "port")
    put(b, rbox((0.12, 0.018, 0.014), 0.005, (0, 0, 0.020)), on_deck(-2.62, 0), "frame", "port_bar")

    def bollard(x, y, turned=0.0, k=1.0):  # two posts on a foot, a pin through each
        p, R = on_deck(x, y)
        at = p, R @ rot("z", turned)
        put(b, rbox((0.26 * k, 0.10 * k, 0.012), 0.005, (0, 0, 0.006)), at, "steel", "bollard_foot")
        for d in (-1, 1):
            put(b, turn([(0, 0.125 * k), (0.024 * k, 0.125 * k), (0.031 * k, 0.118 * k), (0.031 * k, 0.104 * k), (0.023 * k,
                    0.094 * k), (0.023 * k, 0.01)], 24, (d * 0.075 * k, 0, 0)), at, "steel", "bollard")
        put(b, sweep([(-0.13 * k, 0, 0.068 * k), (0.13 * k, 0, 0.068 * k)], 0.009 * k, 10), at, "steel", "bollard_pin")

    bollard(2.60, 0, 90.0, 0.95)
    for s in (1, -1):
        bollard(-2.80, s * 0.30, 0, 0.8)
        bollard(0.16, s * (width(0.16) - 0.10), 0, 0.75)

    def eye(x, y, turned=0.0):  # lifting eye: plate and ring
        p, R = on_deck(x, y)
        at = p, R @ rot("z", turned)
        a = np.linspace(0, 2 * np.pi, _n(33))
        put(b, rbox((0.13, 0.09, 0.012), 0.004, (0, 0, 0.006)), at, "steel", "eye_foot")
        put(b, sweep(np.c_[0.036 * np.cos(a), 0 * a, 0.046 + 0.036 * np.sin(a)], 0.011, 12, cap=False, up=(0, 1.0, 0)), at,
                "steel", "lifting_eye", 60)
        for i in (-1, 1):
            put(b, turn([(0, 0.008), (0.009, 0.008), (0.010, 0)], 6, (i * 0.050, 0.03, 0.012)), at, "steel", "bolt")
            put(b, turn([(0, 0.008), (0.009, 0.008), (0.010, 0)], 6, (i * 0.050, -0.03, 0.012)), at, "steel", "bolt")

    for s in (1, -1):
        eye(1.98, s * 0.52, -s * 28)
        eye(-1.70, s * 0.70, s * 10)
    # air pipes, filler caps
    for s in (1, -1):
        put(b, sweep(bend([(0, 0, 0), (0, 0, 0.13), (-0.075, 0, 0.13), (-0.075, 0, 0.075)], 0.036), 0.020, 16),
                on_deck(-1.98, s * 0.52), "steel", "air_pipe", 60)
        put(b, turn([(0, 0.009), (0.036, 0.009), (0.042, 0)], 28), on_deck(1.26, s * 0.74), "steel", "filler")


# ---- the house: a low closed body for electronics; walls lean in
Z0, Z1 = 0.44, 1.02
LOW = np.array([(1.36, 0.30), (0.98, 0.62), (-0.95, 0.68), (-1.52, 0.50)])
HIGH = np.array([(0.86, 0.24), (0.62, 0.42), (-0.86, 0.48), (-1.22, 0.38)])


# place on wall i (between corners i and i + 1, left side) and its frame: x along the wall, z outward
def wall(i, u, h, out=0.0):
    p = lambda P, z: np.r_[P[i] + (P[i + 1] - P[i]) * u, z]
    q = p(LOW, Z0) + (p(HIGH, Z1) - p(LOW, Z0)) * h
    e = np.r_[LOW[i] - LOW[i + 1], 0]
    up = p(HIGH, Z1) - p(LOW, Z0)
    n = np.cross(up, e)
    n = n if n[1] > 0 else -n
    n /= np.linalg.norm(n)
    return q + n * out, frame_of(e, n)


def mirrored(place):
    p, R = place
    return p * [1, -1, 1], np.diag([1, -1, 1.0]) @ R @ np.diag([1, -1, 1.0])


def house(b):
    level = lambda q, z: np.c_[q, np.full(len(q), z)]
    ring = lambda P, z, r: level(soft(np.r_[P, P[::-1] * [1, -1]], r, _n(7)), z)
    mid = lambda h, d=0.0: ring((LOW + (HIGH - LOW) * h) * [1 - d / 1.2, 1 - d / 0.5], Z0 + (Z1 - Z0) * h, 0.085)
    rings = [mid(h) for h in (0.0, 0.3, 0.6, 0.9, 0.945)] + [mid(0.945 + 0.055 * math.sin(a),
            0.030 * (1 - math.cos(a))) for a in np.linspace(0.3,
            np.pi / 2, _n(6))]
    P = np.stack(rings)
    b.add(grid(P, closed_v=True), "orange", "house", 30)
    r = P[-1]
    c = r.mean(0)
    b.add(grid(np.stack([r, c + (r - c) * 0.6 + [0, 0, 0.008], c + (r - c) * 0.02 + [0, 0, 0.010]]), closed_v=True),
            "orange", "roof", 30)
    foot = mid(0.10)
    foot[:, 2] = [deck(x, y) + 0.003 for x, y in foot[:, :2]]
    o = foot[:, :2]
    m = np.c_[o / np.linalg.norm(o / [2.2, 1], axis=1, keepdims=True) * 0.004, 0 * o[:, :1]]
    b.add(sweep(np.r_[foot, foot[:1]] + np.r_[m, m[:1]], 0.014, 10, cap=False), "rubber", "house_seal", 60)

    def both(mesh, place, mat, name, crease=38.0):
        put(b, mesh, place, mat, name, crease)
        v, f = mesh
        put(b, (v * [1, -1, 1], f[:, ::-1]), mirrored(place), mat, name + "_r", crease)

    # left and right: air grille aft, access door ahead, grab bar
    at = wall(1, 0.80, 0.52)
    both(rbox((0.50, 0.27, 0.022), 0.010), at, "frame", "grille_frame")
    for i in range(7):
        both(rbox((0.44, 0.022, 0.012), 0.005, (0, -0.105 + 0.035 * i, 0.014), rot=rot("x", 32)), at, "plastic", "louvre")
    at = wall(1, 0.40, 0.50)
    both(rbox((0.62, 0.34, 0.012), 0.005), at, "orange", "door")
    both(rbox((0.655, 0.375, 0.005), 0.002), at, "rubber", "door_seal")
    for d in (-1, 1):
        both(rbox((0.028, 0.070, 0.018), 0.006, (d * 0.27, 0, 0.012)), at, "frame", "door_catch")
        both(rbox((0.055, 0.018, 0.016), 0.005, (d * 0.18, 0.172, 0.008)), at, "steel", "door_hinge")
    both(sweep(bend([(-0.62, 0, 0), (-0.62, 0, 0.050), (0.62, 0, 0.050), (0.62, 0, 0)], 0.03), 0.011, 12), wall(1, 0.47,
            0.90), "steel", "grab_bar", 60)
    both(rbox((0.105, 0.062, 0.030), 0.010, (0, 0, 0.012)), wall(0, 0.5, 0.74), "plastic", "side_light")
    p, R = wall(0, 0.5, 0.74, 0.029)
    put(b, rbox((0.080, 0.040, 0.012), 0.005), (p, R), "red", "lens")
    put(b, rbox((0.080, 0.040, 0.012), 0.005), mirrored((p, R)), "green", "lens")
    # front: a panel held by bolts
    f0, f1 = np.array([LOW[0, 0], 0, Z0]), np.array([HIGH[0, 0], 0, Z1])
    n = np.cross(f1 - f0, [0, 1.0, 0])
    n *= np.sign(n[0])
    R = frame_of((0, 1, 0), n)
    c = f0 + (f1 - f0) * 0.60
    put(b, rbox((0.40, 0.36, 0.010), 0.004), (c, R), "orange", "front_panel")
    put(b, rbox((0.43, 0.39, 0.005), 0.002), (c, R), "rubber", "front_seal")
    for i in (-1, 0, 1):
        for j in (-1, 1):
            put(b, turn([(0, 0.006), (0.009, 0.006), (0.011, 0)], 6, (i * 0.175, j * 0.155, 0.005)), (c, R), "steel", "bolt")
    # back: door
    f0, f1 = np.array([LOW[-1, 0], 0, Z0]), np.array([HIGH[-1, 0], 0, Z1])
    n = np.cross(f1 - f0, [0, 1.0, 0])
    n *= -np.sign(n[0])
    R = frame_of((0, -1, 0), n)
    c = f0 + (f1 - f0) * 0.53
    put(b, rbox((0.52, 0.38, 0.012), 0.005), (c, R), "orange", "back_door")
    put(b, rbox((0.555, 0.415, 0.005), 0.002), (c, R), "rubber", "back_seal")
    for d in (-1, 1):
        put(b, rbox((0.055, 0.018, 0.016), 0.005, (d * 0.16, 0.192, 0.008)), (c, R), "steel", "door_hinge")
        put(b, rbox((0.028, 0.070, 0.018), 0.006, (d * 0.17, -0.13, 0.012)), (c, R), "frame", "door_catch")
    # roof: solar panels, grip, junction box, pedestal of the lidar
    zr = Z1 + 0.008
    for x in (-0.86, -0.50):
        b.add(rbox((0.335, 0.74, 0.016), 0.005, (x, 0, zr + 0.008)), "line", "solar_frame")
        b.add(rbox((0.315, 0.72, 0.004), 0.001, (x, 0, zr + 0.0155)), "solar", "solar")
        for i in range(1, 6):
            b.add(rbox((0.313, 0.0025, 0.001), 0.0004, (x, -0.36 + 0.12 * i, zr + 0.0178)), "line", "cell_line")
        for i in range(1, 3):
            b.add(rbox((0.0025, 0.718, 0.001), 0.0004, (x - 0.157 + 0.105 * i, 0, zr + 0.0178)), "line", "cell_line")
    b.add(rbox((0.36, 0.56, 0.006), 0.002, (0.42, 0, zr + 0.003)), "patch", "roof_grip")
    b.add(rbox((0.15, 0.11, 0.07), 0.014, (0.20, -0.26, zr + 0.035)), "frame", "junction_box")
    b.add(sweep(bend([(0.20, -0.20, zr + 0.03), (0.17, -0.12, zr + 0.012), (0.05, -0.06, zr + 0.012), (0.02, -0.03,
            zr + 0.06)],
            0.03), 0.008, 8), "rubber", "cable", 60)


def sensors(b):
    zr = Z1 + 0.008
    x, y, z = SENSORS["lidar"][0]  # lidar: its middle (where the beams start) at the simulated place
    b.add(turn([(0.062, z - 0.075), (0.050, z - 0.10), (0.048, z - 0.16), (0.072, zr + 0.05), (0.125, zr + 0.016), (0.135,
            zr)], 40, (x, y, 0)), "orange", "lidar_post", 40)
    b.add(turn([(0, z - 0.058), (0.070, z - 0.058), (0.074, z - 0.063), (0.074, z - 0.073), (0.068, z - 0.078), (0,
            z - 0.078)],
            40, (x, y, 0)), "frame", "lidar_plate")
    b.add(turn([(0, 0.062), (0.040, 0.062), (0.056, 0.055), (0.060, 0.044), (0.060, 0.032), (0.057, 0.030)], 48, (x, y, z)),
            "frame", "lidar_cap")
    b.add(turn([(0.057, 0.031), (0.0575, 0), (0.057, -0.031)], 48, (x, y, z)), "screen", "lidar_window", 60)
    b.add(turn([(0.057, -0.030), (0.061, -0.033), (0.061, -0.056), (0.055, -0.058)], 48, (x, y, z)), "frame", "lidar_foot")
    for a in range(0, 360, 20):
        b.add(rbox((0.004, 0.003, 0.020), 0.001, (x + 0.0615 * math.cos(math.radians(a)),
                y + 0.0615 * math.sin(math.radians(a)),
                z - 0.045), rot=rot("z", a)), "plastic", "lidar_fin")
    camera(b, *SENSORS["camera"])
    p = np.array(SENSORS["camera"][0])
    R = rot("y", SENSORS["camera"][1])
    for s in (1, -1):
        b.add(sweep([(0.76, s * 0.17, zr - 0.01), p + R @ [-0.075, s * 0.030, -0.046]], 0.0125, 14), "frame",
                "camera_strut", 60)
        b.add(turn([(0, 0.012), (0.026, 0.012), (0.030, 0)], 24, (0.76, s * 0.17, zr)), "steel", "strut_foot")
        b.add(sweep([(0.52, s * 0.09, zr - 0.01), p + R @ [-0.105, s * 0.026, -0.046]], 0.010, 12), "frame", "camera_stay", 60)
    b.add(move(rbox((0.075, 0.080, 0.010), 0.003, (-0.085, 0, -0.044)), R, p), "steel", "camera_plate")
    b.add(sweep(bend([p + R @ [-0.13, 0, -0.01], p + R @ [-0.19, 0, -0.03], (0.70, 0.02, zr + 0.10), (0.62, 0.03, zr)],
            0.05), 0.006, 8), "rubber", "camera_cable", 60)


# the lens' front glass sits just behind the place, so that nothing of it is in its own picture
def camera(b, place, down, heading):
    R = rot("z", heading) @ rot("y", down)
    p = np.array(place, float)
    m = lambda mesh, mat, name, c=38.0: b.add(move(mesh, R, p), mat, name, c)
    m(rbox((0.125, 0.074, 0.070), 0.012, (-0.080, 0, 0)), "white", "camera")
    m(rbox((0.010, 0.066, 0.062), 0.004, (-0.016, 0, 0)), "plastic", "camera_face")
    m(turn([(0, 0.003), (0.016, 0.002), (0.022, 0)], 32, (-0.0095, 0, 0), rot("y", 90.0)), "screen", "camera_glass", 60)
    m(turn([(0.022, 0), (0.027, 0.003), (0.029, 0), (0.029, -0.004)], 32, (-0.0085, 0, 0), rot("y", 90.0)), "frame",
            "camera_ring")
    m(rbox((0.150, 0.088, 0.005), 0.002, (-0.080, 0, 0.042)), "white", "sun_shade")
    [m(rbox((0.130, 0.004, 0.022), 0.0015, (-0.088, d * 0.042, 0.033)), "white", "sun_shade") for d in (-1, 1)]
    for i in range(5):
        m(rbox((0.004, 0.060, 0.055), 0.001, (-0.146 - 0.007 * i, 0, 0)), "frame", "camera_fin")


def arch(b):  # carries what must be high; its legs pass the lidar's height between two beams
    a = np.linspace(0, 2 * np.pi, _n(28, 8), endpoint=False)
    xt, zt, yt = -1.26, 1.90, 0.56
    leg = bend([(-0.90, 0.955, 0.50), (xt - 0.10, yt, zt), (xt - 0.10, -yt, zt), (-0.90, -0.955, 0.50)], 0.20, _n(14))
    way = np.linspace(0, 1, _n(14))[:, None]
    leg = np.concatenate([leg[:1] + (leg[1] - leg[0]) * way[:-1], leg[1:-1], leg[-2:-1] + (leg[-1] - leg[-2]) * way[1:]])
    t = np.gradient(leg, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    fore = np.array([1.0, 0, 0]) - t * t[:, :1]
    fore /= np.linalg.norm(fore, axis=1, keepdims=True)
    side = np.cross(t, fore)
    prof = np.c_[0.095 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.9, 0.026 * np.sin(a) * (1 + 0.25 * np.cos(a))]
    chord = 1 + 0.35 * np.clip((1.0 - leg[:, 2]) / 0.5, 0, 1) ** 2
    P = leg[:, None] + fore[:, None] * (prof[None, :, :1] * chord[:, None, None]) + side[:, None] * prof[None, :, 1:]
    b.add(grid(P, closed_v=True), "orange", "arch", 50)
    for s in (1, -1):
        p, R = on_deck(-0.905, s * 0.95)
        put(b, rbox((0.34, 0.13, 0.022), 0.009, (0, 0, 0.010)), (p, R), "frame", "arch_foot")
        [put(b, turn([(0, 0.010), (0.012, 0.010), (0.013, 0)], 6, (i * 0.145, j * 0.045, 0.020)), (p, R), "steel",
                "bolt") for i in (-1,
                1) for j in (-1, 1)]
    x = xt - 0.10
    z = zt + 0.026
    b.add(rbox((0.30, 0.60, 0.016), 0.006, (x, 0, z + 0.006)), "frame", "shelf")
    b.add(turn([(0, 0.205), (0.10, 0.203), (0.19, 0.192), (0.232, 0.165), (0.246, 0.125), (0.246, 0.075), (0.232, 0.035),
            (0.19, 0.012), (0.0, 0.010)], 56, (x, 0, z + 0.05)), "white", "radar")
    b.add(turn([(0.12, 0.06), (0.12, 0)], 36, (x, 0, z)), "frame", "radar_foot")
    for s in (1, -1):
        b.add(turn([(0, 0.062), (0.034, 0.058), (0.050, 0.040), (0.054, 0.018), (0.046, 0)], 32, (x, s * 0.375, z + 0.045)),
                "white", "gnss")
        b.add(turn([(0.016, 0.05), (0.016, 0)], 16, (x, s * 0.375, z)), "frame", "gnss_foot")
        q = np.array([xt - 0.05, s * 0.60, 1.70])
        b.add(rbox((0.06, 0.05, 0.09), 0.012, q + [-0.10, s * 0.035, 0.02]), "frame", "aerial_bracket")
        f = q + [-0.10, s * 0.06, 0.04]
        b.add(turn([(0, 0.20), (0.013, 0.20), (0.017, 0.18), (0.017, 0)], 16, f), "plastic", "aerial_foot")
        k = 1.75 if s > 0 else 1.25
        b.add(sweep([f + [0, 0, 0.19], f + [-0.10, 0, 0.19 + k]], np.linspace(0.0065, 0.0028, 2), 8), "white", "aerial", 60)
        b.add(rbox((0.055, 0.135, 0.078), 0.014, (x + 0.125, s * 0.25, zt - 0.072), rot=rot("y", 12)), "plastic", "flood_light")
        b.add(rbox((0.006, 0.118, 0.060), 0.002, np.array([x + 0.125, s * 0.25, zt - 0.072]) + rot("y", 12) @ [0.029, 0, 0],
                rot=rot("y", 12)), "lamp", "flood_glass")
        b.add(sweep([(x + 0.08, s * 0.25, zt), (x + 0.11, s * 0.25, zt - 0.035)], 0.011, 10), "frame", "flood_arm")
    m = np.array([x - 0.175, 0, z])
    b.add(rbox((0.10, 0.07, 0.014), 0.004, m + [0.05, 0, 0.006]), "frame", "mast_foot")
    b.add(sweep([m, m + [-0.03, 0, 0.52]], 0.015, 14), "frame", "light_mast", 60)
    q = m + [-0.03, 0, 0.52]
    b.add(turn([(0, 0.022), (0.034, 0.022), (0.034, 0), (0, 0)], 24, q), "plastic", "light_foot")
    b.add(turn([(0.029, 0.085), (0.031, 0.055), (0.029, 0.022)], 24, q), "lamp", "top_light", 60)
    b.add(turn([(0, 0.108), (0.022, 0.106), (0.031, 0.095), (0.031, 0.083), (0, 0.083)], 24, q), "plastic", "light_cap")
    camera(b, *SENSORS["aft_camera"])
    p = np.array(SENSORS["aft_camera"][0])
    b.add(sweep([p + [0.10, 0, 0.03], (x - 0.02, 0, zt - 0.01)], 0.012, 12), "frame", "aft_camera_arm")


def drives(b):  # what turns the pods: two housings on the after deck
    for s in (1, -1):
        p, R = on_deck(SCREWS[0][0], s * SCREWS[0][1])[0] - [0, 0, 0.012], np.eye(3)
        w = np.array([(0.27, 0.10), (0.16, 0.165), (-0.18, 0.165), (-0.27, 0.11)])
        f = np.r_[w, w[::-1] * [1, -1]]
        outline = lambda k: soft(f * k, 0.05, _n(6))
        ring = lambda k, z: np.c_[outline(k), np.full(len(outline(k)), z)]
        q = [ring(1.0, -0.03), ring(0.985, 0.05), ring(0.94, 0.16), ring(0.90,
                0.215)] + [ring(0.90 - 0.10 * (1 - math.cos(a)),
                0.215 + 0.035 * math.sin(a)) for a in np.linspace(0.3, np.pi / 2, _n(5))]
        Q = np.stack(q)
        put(b, grid(Q, closed_v=True), (p, R), "orange", "drive_cover", 30)
        put(b, fan(Q[-1]), (p, R), "orange", "drive_top", 30)
        put(b, rbox((0.565, 0.35, 0.060), 0.010, (0, 0, 0)), (p, R), "frame", "drive_foot")
        put(b, turn([(0, 0.012), (0.055, 0.012), (0.062, 0)], 28, (0.02, 0, 0.250)), (p, R), "frame", "drive_cap")
        for d in (-1, 1):
            [put(b, rbox((0.17, 0.010, 0.013), 0.004, (-0.02, d * 0.158, 0.10 + 0.028 * i), rot=rot("x", d * 12)), (p, R),
                    "plastic", "drive_vent") for i in range(3)]


def pods(b):  # below the after deck; the steering axis passes through the place where the thruster pushes
    a = np.linspace(0, 2 * np.pi, _n(48), endpoint=False)
    up = F - SCREWS[0][2] + 0.05
    foil = lambda c, w, z, x=0.0: np.c_[x + c * np.cos(a), w * np.sin(a) * (1 + 0.35 * np.cos(a)), np.full(len(a), z)]

    def e(mesh, mat, name, crease=38.0):
        for place in SCREWS:
            b.add(move(mesh, None, place), mat, name, crease)

    e(loft([foil(0.125, 0.030, 0.04), foil(0.125, 0.029, 0.20), foil(0.135, 0.031, 0.45), foil(0.15, 0.034, up - 0.03),
            foil(0.15, 0.034, up)]), "frame", "strut", 45)
    e(turn([(0.165, up + 0.02), (0.165, up - 0.035), (0.10, up - 0.045), (0, up - 0.045)], 40), "frame", "turntable")
    t = np.linspace(0, 1, _n(40))
    r = (0.078 * np.sqrt(np.clip(1 - (1 - np.clip(t / 0.32, 0, 1)) ** 2, 0, 1)) * (1 - 0.45 * np.clip((t - 0.62) / 0.38, 0,
            1) ** 1.6))
    e(sweep(np.c_[0.30 - 0.56 * t, 0 * t, 0 * t], np.maximum(r, 0.001), 32), "frame", "pod", 60)
    e(loft([foil(0.09, 0.011, -0.06, -0.04), foil(0.07, 0.008, -0.15, -0.07), foil(0.045, 0.004, -0.22, -0.10)]), "frame",
            "fin", 45)
    e(sweep(np.c_[np.linspace(-0.262, -0.38, 8), np.zeros(8), np.zeros(8)], [0.041, 0.042, 0.042, 0.040, 0.036, 0.029,
            0.019, 0.004], 24), "prop", "hub", 60)
    for i in range(4):
        r = np.linspace(0.03, 0.165, _n(14))
        c = np.linspace(-1, 1, _n(11))
        C, Rr = np.meshgrid(c, r)
        f = (Rr - 0.03) / 0.135
        ch = (0.040 + 0.060 * np.sin(np.pi * np.clip(f * 0.8 + 0.12, 0,
                1))) * np.sqrt(np.clip(1 - np.clip((f - 0.72) / 0.285,
                0, 1) ** 2, 0, 1))
        pit = np.arctan(0.34 / (2 * np.pi * Rr))
        th = C * ch * np.cos(pit) / Rr + 0.35 * f
        z = -0.315 - C * ch * np.sin(pit) - 0.03 * f
        P = np.stack([z, Rr * np.cos(th), Rr * np.sin(th)], -1)
        m = grid(P)
        e(move(join(m, (P.reshape(-1, 3) + [0.004, 0, 0], m[1][:, ::-1])), rot("x", 90 * i)), "prop", "blade", 50)


def build(full: bool = True) -> Parts:
    global _full
    b, _full = Parts(full), full
    for part in (hull, deck_works, house, sensors, arch, drives, pods):
        part(b)
    return b


def _look(name, colour, rough, metal, coat):
    """A preview material as USD text; colour None: each point's own (displayColor)."""
    paint = f"color3f inputs:diffuseColor = {colour}"
    reader = ""
    if colour is None:
        paint = f"color3f inputs:diffuseColor.connect = </Asv/Looks/{name}/colour.outputs:result>"
        reader = """
            def Shader "colour"
            {
                uniform token info:id = "UsdPrimvarReader_float3"
                string inputs:varname = "displayColor"
                float3 outputs:result
            }"""
    return f'''
        def Material "{name}"
        {{
            token outputs:surface.connect = </Asv/Looks/{name}/surface.outputs:surface>
            def Shader "surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                {paint}
                float inputs:roughness = {rough}
                float inputs:metallic = {metal}
                float inputs:clearcoat = {coat}
                token outputs:surface
            }}{reader}
        }}'''


def _mesh(name, parts, coloured=False):
    """These parts as one mesh of USD text, about the centre of mass."""
    rows = lambda a, form: ", ".join(form % tuple(q) for q in a.tolist())
    start = np.cumsum([0] + [len(p[2]) for p in parts])
    v, n = np.concatenate([p[2] for p in parts]) - COM, np.concatenate([p[4] for p in parts])
    f = np.concatenate([p[3] + k for p, k in zip(parts, start)])
    paint = ""
    if coloured:
        c = np.concatenate([np.tile(MATERIALS[p[1]][0], (len(p[2]), 1)) for p in parts])
        paint = f'''
        color3f[] primvars:displayColor = [{rows(c, "(%.3g, %.3g, %.3g)")}] (
            interpolation = "vertex"
        )'''
    return f'''
    def Mesh "{name}" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform bool doubleSided = 1
        uniform token subdivisionScheme = "none"
        rel material:binding = </Asv/Looks/{name}>
        float3[] extent = [{rows(np.stack([v.min(0), v.max(0)]), "(%.4f, %.4f, %.4f)")}]
        int[] faceVertexCounts = [{", ".join(["3"] * len(f))}]
        int[] faceVertexIndices = [{", ".join(map(str, f.ravel().tolist()))}]
        point3f[] points = [{rows(v, "(%.4f, %.4f, %.4f)")}]
        normal3f[] normals = [{rows(n, "(%.3f, %.3f, %.3f)")}] (
            interpolation = "vertex"
        ){paint}
    }}'''


def usda(full: bool) -> str:
    """The boat as USD text. Full: a mesh and a material for each colour. Light: one mesh with one half-matt material and
    each point's own colour, since every mesh costs a camera picture time (tools: usv_lab/scripts/bench.py)."""
    parts = build(full).list
    if full:
        looks = [_look(name, *look) for name, look in MATERIALS.items()]
        meshes = [_mesh(name, [p for p in parts if p[1] == name]) for name in MATERIALS]
    else:
        looks, meshes = [_look("paint", None, 0.5, 0.0, 0.0)], [_mesh("paint", parts, coloured=True)]
    return f'''#usda 1.0
(
    defaultPrim = "Asv"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "Asv" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    def Scope "Looks"
    {{{"".join(looks)}
    }}
{"".join(meshes)}
}}
'''
