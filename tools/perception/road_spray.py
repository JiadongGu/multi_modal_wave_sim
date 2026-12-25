"""The spray rule of the lidar against real scans: SemanticSpray++ (Piroli et al. 2024, Ulm University and BMW AG, CC BY 4.0), a car or van
on a wet airstrip seen by a roof lidar 20-30 m behind. Cars are not bows: this tests what beams do in spray, not how much a bow throws.

    python -I tools/perception/road_spray.py unpack DATA OUT        .mcap files to one .npz a drive (needs zstandard)
    PYTHONPATH=usv_core python tools/perception/road_spray.py fit OUT [SEED] choose the settings on the fitting half
    PYTHONPATH=usv_core python tools/perception/road_spray.py test OUT "{'puff': ..}" [first] [middle]     the held-out half, with those settings
        first: the search for the water starts at 0.001 per m, as in the first reading (too high for drives with little spray)
        'lumps': 8, 'ragged': 1 among the settings: every puff of the road cloud as so many ragged lumps (interference.split); without them
        even puffs, as fitted
        middle: the window and the 200 returns of the first plan (the middle of the car's rear face) for every measure

Beams looked at: aimed at the rear face of the car ahead, so each has a known target. Measures, per drive: see `measures`. The water of
our road cloud is set per drive so that as many beams return spray as in the drive; nothing else is taken from the held-out half.
"""

import json
import math
import os
import struct
import sys
from glob import glob
from types import SimpleNamespace

import numpy as np

FIT = ("Crafter_20_50 Golf_30_50 Crafter_30_60 Golf_20_60 Crafter_20_70 Golf_30_70 Crafter_30_80 Golf_20_80 Crafter_30_90 Golf_20_90 "
       "Crafter_20_100 Crafter_30_100 Crafter_20_110 Crafter_30_110 Crafter_20_120 Crafter_30_120 Crafter_20_130 Golf_30_130").split()
SENSOR = np.array([1.333, 0.009, 1.686])                 # the lidar in the frame of the points (the files' own /tf)
STEP = 0.2                                               # [deg] between beams of a ring at 10 turns a second
NEAR = 3.0                                               # [m] returns closer than this are left out: water on the car itself
PLAN = ("replaced", "dim", "bright", "jump", "patchy", "spread")     # the six measures of the first plan: the score counts these
LATER = ("cost", "next")                                 # put in for replaced and patchy once the real fitting drives had been measured
FITTED = ("cost", "dim", "bright", "jump", "next", "spread")         # what `fit` looked at
NAMES = PLAN + LATER
ENOUGH = {"all": 100, "car": 200}                        # spray returns a drive needs to be scored, per window


# ---- the files ------------------------------------------------------------------------------------------------------------

def _records(b, o=0):
    while o + 9 <= len(b):
        n = struct.unpack_from("<Q", b, o + 1)[0]
        yield b[o], b[o + 9:o + 9 + n]
        o += 9 + n


def _text(b, o):
    n = struct.unpack_from("<I", b, o)[0]
    return bytes(b[o + 4:o + 4 + n]).decode(), o + 4 + n


def _fields(b):
    """(number, value) of each field of a protobuf message."""
    o = 0

    def varint():
        nonlocal o
        v = shift = 0
        while True:
            c = b[o]
            o += 1
            v |= (c & 127) << shift
            shift += 7
            if c < 128:
                return v

    while o < len(b):
        key = varint()
        kind = key & 7
        if kind == 0:
            v = varint()
        elif kind in (1, 5):
            size = 8 if kind == 1 else 4
            v = struct.unpack_from("<d" if kind == 1 else "<f", b, o)[0]
            o += size
        else:
            n = varint()
            v = b[o:o + n]
            o += n
        yield key >> 3, v


def unpack(data, out):
    import zstandard
    os.makedirs(out, exist_ok=True)
    get = lambda b, k: [v for q, v in _fields(b) if q == k]
    for m in json.load(open(f"{data}/samples.json"))["samples"]:
        topics, points, boxes = {}, [], []
        for op, r in _records(memoryview(open(f"{data}/{m['filepath']}", "rb").read()), 8):
            if op != 6:
                continue
            how, o = _text(r, 28)
            size, n = struct.unpack_from("<Q", r, 16)[0], struct.unpack_from("<Q", r, o)[0]
            chunk = bytes(r[o + 8:o + 8 + n])
            chunk = zstandard.ZstdDecompressor().decompress(chunk, max_output_size=size) if how else chunk
            for p, q in _records(memoryview(chunk)):
                if p == 4:
                    topics[struct.unpack_from("<H", q)[0]] = _text(q, 4)[0]
                elif p == 5:
                    topic, body = topics[struct.unpack_from("<H", q)[0]], bytes(q[22:])
                    if topic == "/velodyne_points":
                        points.append(np.frombuffer(get(body, 6)[0], "<f4").reshape(-1, 8))
                    elif topic == "/objects/lidar_boxes":
                        cube = get(get(body, 2)[0], 8)[0]
                        where, size = dict(_fields(get(get(cube, 1)[0], 1)[0])), dict(_fields(get(cube, 2)[0]))
                        boxes.append([v.get(k, 0.0) for v in (where, size) for k in (1, 2, 3)])
        a = np.concatenate(points)
        label = np.where(a[:, 5] > 0.8, 2, np.where(a[:, 7] > 0.8, 0, 1)).astype("u1")      # red: spray, blue: the car ahead
        name = f"{m['vehicle_type']}_{m['distance_to_object_m']:.0f}_{m['ego_velocity_kmh']:.0f}"
        np.savez(f"{out}/{name}.npz", p=a[:, :5], label=label, box=np.array(boxes, float),
                 scan=np.repeat(np.arange(len(points)), [len(x) for x in points]).astype("u2"))
        print(name, len(points), "scans", flush=True)


# ---- what the real beams did ----------------------------------------------------------------------------------------------

def load(out, name):
    """One drive: per scan the window of the car's rear face, and the beams of each ring through it."""
    z = np.load(f"{out}/{name}.npz")
    d = z["p"][:, :3] - SENSOR
    flat = np.hypot(d[:, 0], d[:, 1])
    az, el, ring = np.degrees(np.arctan2(d[:, 1], d[:, 0])), np.degrees(np.arctan2(d[:, 2], flat)), z["p"][:, 4].astype(int)
    solid = (z["label"] == 1) & (flat > 4)                                                  # the sensor leans by a degree or so
    A = np.zeros((solid.sum(), 34))
    A[np.arange(len(A)), ring[solid]] = 1
    A[:, 32], A[:, 33] = np.cos(np.radians(az[solid])), np.sin(np.radians(az[solid]))
    fit = np.linalg.lstsq(A[::7], el[solid][::7], rcond=None)[0]
    for _ in range(3):                                                                      # leave out what does not fit
        good = np.abs(A @ fit - el[solid]) < 0.3
        fit = np.linalg.lstsq(A[good][::7], el[solid][good][::7], rcond=None)[0]
    box = z["box"]
    gap = box[:, 0] - box[:, 3] / 2 - SENSOR[0]                                             # to the rear face
    s, r = z["scan"], np.linalg.norm(d, axis=1)
    label = z["label"].copy()
    label[(label == 2) & (r > gap[s] - 0.5)] = 1                                            # behind the rear face: not in the way
    out = dict(name=name, gap=float(np.median(gap)), size=np.median(box[:, 3:6], 0))
    for key, wide, below, above in (("car", -0.1 * box[:, 4:5], 0.3, -0.3), ("all", 0.5, 0.3, 1.0)):
        side = np.degrees(np.arctan2(box[:, 1:2] - SENSOR[1] + np.array([-1, 1]) * (box[:, 4:5] / 2 + wide), gap[:, None]))
        high = np.degrees(np.arctan2(box[:, 2:3] - SENSOR[2] + np.array([-1, 1]) * box[:, 5:6] / 2 + np.array([below, above]), gap[:, None]))
        lean = fit[32] * np.cos(np.radians(side.mean(1))) + fit[33] * np.sin(np.radians(side.mean(1)))
        tilt = fit[:32] + lean[:, None]
        used = np.isin(np.arange(32), np.unique(ring[solid][good])) & (tilt > high[:, :1]) & (tilt < high[:, 1:])     # [scans, 32]
        inside = used[s, ring] & (az > side[s, 0]) & (az < side[s, 1]) & (r > NEAR)
        out[key] = dict(beams=used.sum(1) * (side[:, 1] - side[:, 0]) / STEP, side=np.median(side, 0), scan=s[inside], ring=ring[inside],
                        az=az[inside], r=r[inside], label=label[inside], bright=z["p"][inside, 3],
                        rows=[float(np.median(tilt[:, k])) for k in range(32) if used[:, k].mean() > 0.5], top=float(np.median(high[:, 1])))
    return out


def measures(d, window="all"):
    """Per drive, real or ours. In the beams aimed at the car: replaced and cost. In `window` ("all": 0.5 m wider and up to 1 m above the
    car; "car": the beams aimed at it): the others.
    replaced    of the beams aimed at the car that do not return it, the share that returns spray
    patchy  next / share of the beams that return spray: 1 if returns were scattered at random
    cost    car returns lost per spray return: minus the slope of their shares over the scans of the drive
    dim     share of spray returns with a reflectivity of 0 or 1 %;  bright: the 99th percentile [%]
    jump    median range difference [m] of neighbouring beams that both return spray
    next    chance that the next beam returns spray when this one does
    spread  90th - 10th percentile of their range / distance to the car"""
    a = d[window]
    spray = a["label"] == 2
    e, out = int(spray.sum()), dict.fromkeys(("car", "spray") + NAMES, math.nan)
    out.update(returns=e, spray=e / a["beams"].sum(), car=(d["car"]["label"] == 0).sum() / d["car"]["beams"].sum())
    if e < ENOUGH[window]:
        return out
    c = d["car"]
    out["replaced"] = (c["label"] == 2).sum() / max(c["beams"].sum() - (c["label"] == 0).sum(), 1)
    count = lambda kind: np.bincount(c["scan"][c["label"] == kind], minlength=len(c["beams"])) / c["beams"].clip(1)
    x, y = count(2), count(0)
    out["cost"] = -np.cov(x, y)[0, 1] / x.var(ddof=1) if x.std() > 0 else math.nan
    order = np.lexsort((a["az"], a["ring"], a["scan"]))
    scan, ring, az, r, hit = (v[order] for v in (a["scan"], a["ring"], a["az"], a["r"], spray))
    both = (scan[1:] == scan[:-1]) & (ring[1:] == ring[:-1]) & (np.diff(az) < 1.5 * STEP) & hit[1:] & hit[:-1]
    lo, hi = np.percentile(a["r"][spray], [10, 90])
    out.update(dim=float(np.mean(a["bright"][spray] < 1.5)), bright=float(np.percentile(a["bright"][spray], 99)),
               jump=float(np.median(np.abs(np.diff(r))[both])) if both.any() else math.nan, next=both.sum() / e, spread=(hi - lo) / d["gap"])
    out["patchy"] = out["next"] / out["spray"]
    return out


# ---- what ours do ---------------------------------------------------------------------------------------------------------

ROAD = 2.05                                              # [m] the lidar above the road
PLUME = (3.0, 2.5)                                       # [m] width and height of the spray behind the car, even from the car to the lidar
NOTHING_FITTED = dict(puff=0.30, fill=1.0, drop=1e-3, ref_range=90.0, drop_ratio=40.0)      
# puff: median radius [m] (Linnhoff et al. 2022, sigma 0.8); drop: ours, no source; the lidar as LidarCfg was before this comparison
SCANS = 64


def ours(d, share, clear, puff, fill, drop, ref_range, drop_ratio, pulse=1.5, lumps=1, ragged=0.0, seed=0, window="all", first=False):
    """The same beams through our rule: SeaLidar with the drive's rings, car and distance, SCANS separate scans. share: spray returns
    per beam to reach by choosing the water; clear: share of the beams at this car that it returns in clear air."""
    import torch
    from usv_core import BodyState, FlatWater, LidarCfg, SeaLidar, WorldObjects, box
    from usv_core import interference, lidar
    from usv_core.lidar import OBJECT, SPRAY
    dev, n, a, gap = "cuda" if torch.cuda.is_available() else "cpu", SCANS, d["all"], d["gap"]
    kw = {"device": dev, "dtype": torch.float32}
    gen = torch.Generator(dev).manual_seed(seed)
    lid = SeaLidar(LidarCfg(channels=1, horizontal_res=360.0, mount=(0.0, 0.0, 0.0), water="angle", max_range=100.0, noise_std=0.03,
                            ref_range=ref_range, drop_ratio=drop_ratio, pulse=pulse), **kw)
    az = np.arange(a["side"][0], a["side"][1], STEP)
    el, turn = (torch.deg2rad(torch.tensor(v, **kw)) for v in np.meshgrid(a["rows"], az, indexing="ij"))
    lid.directions = torch.stack([el.cos() * turn.cos(), el.cos() * turn.sin(), el.sin()], -1).reshape(-1, 3)
    zero = torch.zeros(n, 3, **kw)
    state = BodyState(zero + torch.tensor([0.0, 0.0, ROAD], **kw), torch.tensor([0.0, 0.0, 0.0, 1.0], **kw).expand(n, 4), zero, zero)
    long, wide, high = d["size"]
    car, middle = WorldObjects(n, 1, **kw), math.radians(a["side"].mean())
    for i in range(n):
        car.set(i, [box(gap + long / 2, gap * math.tan(middle), long, wide, 0.0, top=high)])
    room = gap * PLUME[0] * PLUME[1]
    puffs = max(1, round(fill * room / (4 / 3 * math.pi * puff ** 3 * math.exp(4.5 * 0.8 ** 2))))
    place = torch.rand(n, puffs, 3, generator=gen, **kw) * torch.tensor([gap, *PLUME], **kw) - torch.tensor([0.0, PLUME[0] / 2, 0.0], **kw)
    radius = puff * torch.exp(0.8 * torch.randn(n, puffs, generator=gen, **kw))

    kind = (torch.arange(n, device=dev)[:, None] * 59 + torch.arange(puffs, device=dev)) % interference.KINDS

    def run(thick):
        depth = 2 * radius * thick / fill                                                   # thick: mean extinction [1/m]
        cloud = SimpleNamespace(pos=place, radius=radius, drop=torch.full_like(radius, drop), depth=lambda: depth,
                                balls=lambda: interference.split(place, radius, depth, kind, lumps, ragged))
        return lid.scan(state, FlatWater(n, **kw), 0.0, objects=car, spray=cloud, generator=torch.Generator(dev).manual_seed(seed + 1))

    ring, step = np.divmod(np.arange(lid.num_rays), len(az))
    within = {key: np.isin(np.round(a["rows"], 3), np.round(d[key]["rows"], 3))[ring] & (az[step] >= d[key]["side"][0])
              & (az[step] <= d[key]["side"][1]) for key in ("car", "all")}
    counted = torch.tensor(within[window], device=dev)

    def reach(thick):
        s = run(thick)
        return float(((s.source == SPRAY) & (s.ranges > NEAR) & (s.ranges < gap - 0.5))[:, counted].float().mean())

    grid = np.geomspace(1e-3, 10.0, 9) if first else np.geomspace(1e-5, 10.0, 13)           # then halve the step that crosses it
    got = [reach(g) for g in grid]
    k = next((i for i, v in enumerate(got) if v >= share), None)
    reached = k is not None
    lo, hi = (grid[max(k - 1, 0)], grid[k]) if reached else (grid[int(np.argmax(got))],) * 2
    for _ in range((6 if first else 7) if reached else 0):
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if reach(mid) >= share else (mid, hi)
    thick = hi
    echoes, cross = [], lidar.cross                                                         # look at the echoes on their way in
    lidar.cross = lambda *a: echoes.append(cross(*a)) or echoes[-1]
    s = run(thick)
    lidar.cross = cross
    kept = torch.rand(s.ranges.shape, generator=gen, device=dev) < clear
    label = torch.where((s.source == SPRAY) & (s.ranges < gap - 0.5), 2, torch.where((s.source == OBJECT) & kept, 0, 1)).cpu().numpy()
    out = dict(name=d["name"], gap=gap, thick=thick, reached=reached)
    r, bright = s.ranges.cpu().numpy(), (echoes[0].signal * 100 * s.ranges ** 2).round().cpu().numpy()
    for key, inside in within.items():
        seen = inside & np.isfinite(r) & (r > NEAR)
        scan, ray = np.nonzero(seen)
        out[key] = dict(beams=np.full(n, inside.sum()), scan=scan, ring=ring[ray], az=az[step[ray]], r=r[seen], label=label[seen],
                        bright=bright[seen])
    return out


def compare(drives, settings, clear, verbose=True, window="all", first=False):
    rows = []
    for d in drives:
        name, real = d["name"], measures(d, window)
        if real["returns"] < ENOUGH[window]:
            print(f"{name:16s} only {real['returns']} spray returns: left out")
            continue
        sim = ours(d, real["spray"], clear[name.split("_")[0]], window=window, first=first, **settings)
        mine = measures(sim, window)
        rows.append((name, real, mine, sim["reached"]))
        if verbose:
            show(name, real)
            show("   ours", mine)
            print(f"                 mean extinction {sim['thick']:.3f} per m" + ("" if sim["reached"] else " (CANNOT reach the share)"))
    return rows


def clear_share(drives):
    """Share of the beams aimed at each car that it returns: median of the fitting half."""
    got = {d["name"]: measures(d)["car"] for d in drives}
    return {car: float(np.median([v for k, v in got.items() if k.startswith(car)])) for car in ("Crafter", "Golf")}


def verdict(rows, pick=2):
    """Per measure: the real drives' 10th, 50th and 90th percentile, our median, and whether it lies inside."""
    out = {}
    for m in NAMES:
        real, mine = (np.array([row[i][m] for row in rows]) for i in (1, pick))
        lo, mid, hi = np.nanpercentile(real, [10, 50, 90])
        me = np.nanmedian(mine) if np.isfinite(mine).any() else math.nan
        out[m] = (lo, mid, hi, me, bool(lo <= me <= hi))
    return out


def show(name, m):
    print(f"{name:16s}" + "".join(f" {k} {m[k]:6.3f}" for k in ("car", "spray") + NAMES) + f" n {m.get('returns', 0):6.0f}", flush=True)


def scattered(d, real, seed=0, window="all"):
    """The plain baseline: each beam returns spray by chance, at the drive's own rate and anywhere before the car, whatever its
    neighbours do; the others return the car at the drive's own rate. It says nothing about reflectivity."""
    rng, a = np.random.default_rng(seed), d["all"]
    az = np.arange(a["side"][0], a["side"][1], STEP)
    rows, n = np.round(a["rows"], 3), SCANS
    u = rng.random((n, len(rows), len(az)))
    out = dict(name=d["name"], gap=d["gap"])
    r = rng.uniform(NEAR, d["gap"] - 0.5, u.shape)
    label = np.where(u < real["spray"], 2, np.where(rng.random(u.shape) < real["car"], 0, 1))
    for key in ("car", "all"):
        w = d[key]
        inside = np.isin(rows, np.round(w["rows"], 3))[:, None] & (az >= w["side"][0]) & (az <= w["side"][1])
        scan, ring, turn = np.nonzero(np.broadcast_to(inside, u.shape))
        out[key] = dict(beams=np.full(n, inside.sum()), scan=scan, ring=ring, az=az[turn], r=r[scan, ring, turn], label=label[scan, ring, turn],
                        bright=np.full(len(scan), np.nan))
    return measures(out, window) | {"dim": math.nan, "bright": math.nan}


def report(rows, who):
    """The six measures of the first plan, misses first, with their score; then the two put in later."""
    found = verdict(rows)
    for title, names in (("first plan", PLAN), ("added later", LATER)):
        for m in sorted(names, key=lambda m: found[m][4]):
            lo, mid, hi, me, inside = found[m]
            print(f"{m:8s} real {lo:6.3f} {mid:6.3f} {hi:6.3f}   {who} {me:6.3f} {'inside' if inside else 'OUTSIDE'}")
        print(f"         {title}: {sum(found[m][4] for m in names)} of {len(names)} inside, {len(rows)} drives scored")


def misfit(rows):
    """Distance of our medians from the real ones, in units of the real drives' spread, worst counted fully; a drive whose share of
    spray returns cannot be reached costs 1."""
    total = sum(not row[3] for row in rows)
    found = verdict(rows)
    for lo, mid, hi, me, _ in (found[m] for m in FITTED):
        total += min(((me - mid) / max(hi - lo, 1e-9)) ** 2, 4.0) if math.isfinite(me) else 4.0
    return total


CHOICES = dict(puff=(0.05, 0.1, 0.2, 0.4), fill=(0.01, 0.03, 0.1, 0.3, 1.0), drop=(3e-4, 1e-3, 2e-3, 4e-3), ref_range=(60.0, 90.0, 120.0),
               drop_ratio=(20.0, 40.0, 80.0))


def choose(drives, clear, seed):
    """One setting at a time, each tried at all its choices, until nothing improves; from a random start (seed)."""
    rng = np.random.default_rng(seed)
    now, score, known = {k: v[rng.integers(len(v))] for k, v in CHOICES.items()}, math.inf, {}
    while True:
        before = score
        for k, values in CHOICES.items():
            for v in values:
                trial = now | {k: v}
                key = tuple(trial.values())
                if key not in known:
                    known[key] = misfit(compare(drives, trial, clear, verbose=False))
                    print(f"misfit {known[key]:.3f} with {trial}", flush=True)
                if known[key] < score:
                    now, score = trial, known[key]
        if score >= before:
            print(f"BEST {score:.3f} with {now}", flush=True)
            return now


if __name__ == "__main__":
    what, out = sys.argv[1], sys.argv[2]
    if what == "unpack":
        unpack(out, sys.argv[3])
    elif what == "look":                                 # the real drives of the fitting half
        for name in FIT:
            show(name, measures(load(out, name)))
    else:
        drives = [load(out, name) for name in FIT]
        clear = clear_share(drives)
        print("share of beams the cars return in clear air:", clear)
        if what == "fit":
            choose([d for d in drives if measures(d)["returns"] >= ENOUGH["all"]], clear, int((sys.argv[3:] + ["0"])[0]))
        else:                                            # "try": the fitting half with given settings; "test": the half held out
            if what == "test":
                drives = [load(out, os.path.basename(f)[:-4]) for f in sorted(glob(out + "/*.npz")) if os.path.basename(f)[:-4] not in FIT]
                assert len(drives) == 18
            how = dict(window="car" if "middle" in sys.argv[4:] else "all", first="first" in sys.argv[4:])
            for title, settings in (("nothing fitted", {}), ("fitted", eval(sys.argv[3]))):
                print(f"---- {title}: {NOTHING_FITTED | settings} {how}")
                rows = compare(drives, NOTHING_FITTED | settings, clear, **how)
                report(rows, "ours")
            by = {d["name"]: d for d in drives}
            print("---- returns scattered at random")
            report([(name, real, scattered(by[name], real, window=how["window"]), True) for name, real, *_ in rows], "random")
