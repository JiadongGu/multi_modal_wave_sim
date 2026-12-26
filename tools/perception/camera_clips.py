"""Spray in front of a boat's camera and drops on its lens, measured the same way in onboard clips and in our pictures. What the
numbers mean, and what counts as a miss: docs/PERCEPTION_SPRAY_CAMERA.md, written before our pictures were measured.

    python3 tools/perception/camera_clips.py clips ~/datasets/boat_videos                # the two clips (needs OpenCV)
    python3 tools/perception/camera_clips.py ours FOLDER                                 # burst_*.npz of spray_frames.py
    PYTHONPATH=usv_core python3 tools/perception/camera_clips.py lens FOLDER             # single drops on the lens, before its dry pictures

burst()  pictures [T, H, W, 3] of one burst, the same without it, and where the sky is.
patch()  one wet patch that stays where it is on the lens, along a horizontal line through it.
All on linear luminance, 0 to 1.
"""

import glob
import os
import sys

import numpy as np

RED_GREEN_BLUE = np.array([0.2126, 0.7152, 0.0722], np.float32)


def luminance(rgb):
    return (np.asarray(rgb, np.float32)[..., :3] / 255) ** 2.2 @ RED_GREEN_BLUE


def blur(x, size):
    import cv2

    return cv2.GaussianBlur(x, (0, 0), size)


def burst(pictures, without, box, sky, seconds):
    """box, sky: (x, y, width, height). `without`: one picture, or one for each of `pictures`. -> dict, or None: no spray seen."""
    cut = lambda v, b: v[..., b[1]:b[1] + b[3], b[0]:b[0] + b[2]]
    full = luminance(pictures)
    light = np.median(cut(full, sky), axis=(1, 2))                                      # the sky, picture by picture
    y, dry = cut(full, box), np.broadcast_to(cut(luminance(without), box), cut(full, box).shape)
    more = np.stack([blur(a - b, 3) for a, b in zip(y, dry)])
    seen = more > 0.06 * light[:, None, None]
    share = seen.mean(axis=(1, 2))
    top = int(share.argmax())
    if share[top] < 0.02:
        return None
    a = b = top
    while a > 0 and share[a - 1] > 0.1 * share[top]:
        a -= 1
    while b < len(share) - 1 and share[b + 1] > 0.1 * share[top]:
        b += 1
    m, p = seen[top], y[top]
    fine, mean = p - blur(p, 2), (p - dry[top])[m].mean()
    gx, gy = np.gradient(fine)[::-1]
    xx, yy, xy = ((g * h)[m].mean() for g, h in ((gx, gx), (gy, gy), (gx, gy)))
    return {"white": float(np.percentile(p[m], 90) / light[top]),                       # bright spray against the sky
            "life": (b - a + 1) * seconds,                                              # [s] seen over a tenth of its largest area
            "grain": float(fine[m].std() / mean),                                       # unevenness finer than 2 pixels
            "lumps": float((blur(p, 2) - blur(p, 12))[m].std() / mean),                 # and from 2 to 12 pixels
            "streaks": float(np.hypot(xx - yy, 2 * xy) / (xx + yy)),                    # 0: specks alike in all directions, 1: lines
            "area": float(share[top]), "first": a, "top": top}


def patch(picture, x0, x1, y):
    """Excess light along row y (mean of 5 rows) between x0 and x1, over a straight line from end to end."""
    full = picture if picture.ndim == 2 else luminance(picture)
    row = np.convolve(full[y - 2:y + 3, x0:x1].mean(0), np.ones(5) / 5, "valid")
    n = len(row)
    more = row - np.linspace(row[:n // 12].mean(), row[-(n // 12):].mean(), n)
    top = int(more.argmax())
    level = lambda q, side: next((i for i in range(top, -1 if side < 0 else n, side) if more[i] < q * more[top]), 0 if side < 0 else n - 1)
    width = level(0.5, 1) - level(0.5, -1)
    soft = ((level(0.1, 1) - level(0.9, 1)) + (level(0.9, -1) - level(0.1, -1))) / 2
    return {"size": width / full.shape[1],                                              # width at half height / picture width
            "edge": soft / width,                                                       # 90 % to 10 % of its light / that width
            "veil": float(more[top] / full.mean())}                                     # light it adds / mean light of the picture


def show(name, d):
    print(f"{name:28s}" + ("nothing seen" if d is None else "  ".join(f"{k} {v:.3g}" for k, v in d.items())), flush=True)


def clips(folder):
    import cv2

    def read(name, start, stop):                                                        # frames start to stop
        c, out = cv2.VideoCapture(os.path.join(folder, name)), []
        for i in range(stop):
            ok, f = c.read()
            if not ok:
                break
            if i >= start:
                out.append(f[..., ::-1])
        return np.stack(out)

    v = read("Raz_de_Sein_passage_du_Trouz_yar.ogv", 0, 410)
    for a, b in ((183, 200), (203, 222), (306, 326), (385, 406)):                       # 854 x 480, 25 a second, left of the bow
        show(f"Raz de Sein, {a / 25:.1f} s", burst(v[a:b], np.median(v[a - 9:a - 1], 0), (0, 240, 260, 235), (430, 0, 200, 40), 1 / 25))
    show("the same box, no spray", burst(v[165:180], np.median(v[156:164], 0), (0, 240, 260, 235), (430, 0, 200, 40), 1 / 25))
    v = read("Fireball_EC_WC_2013_Portoro_Slovenia.webm", 92 * 24, 110 * 24)            # 1280 x 720, 24 a second, two patches
    for s in (93, 95, 98, 100, 103, 106):
        m = v[(s - 92) * 24:(s - 92) * 24 + 48].astype(np.float32).mean(0)
        show(f"Fireball {s} s, bottom", patch(m, 400, 720, 690))


def ours(folder):
    """Every burst, left and right of the bow: our spray, and the same made flat. Then the median of each measure."""
    rows = {"air": [], "flat": []}
    for name in sorted(glob.glob(os.path.join(folder, "burst_*.npz"))):
        d = np.load(name)
        for side, box in (("left", (0, 150, 250, 270)), ("right", (470, 150, 250, 270))):
            for kind in rows:
                got = burst(d[kind], d["dry"], box, (0, 0, 720, 40), 1 / 30)
                show(f"{os.path.basename(name)[:8]} {side} {kind}", got)
                rows[kind] += [got] if got else []
    for kind, got in rows.items():
        if got:
            show(f"median, {kind} ({len(got)})", {k: float(np.median([g[k] for g in got])) for k in got[0]})


def lens(folder):
    """One drop at a time, 1 to 3 mm in radius, on the lens before the first dry picture of every burst, at the bottom as in the clip. The
    lowest third of the picture is painted dark, as the dinghy is there. `flat`: the same with a pinhole. `share` (added after the first run): the
    share of light that came through water, instead of the light itself."""
    import torch
    from types import SimpleNamespace

    from usv_core.interference_camera import CameraCfg, LensWater, through_spray

    K, none = torch.tensor([[360.0, 0.0, 360.0], [0.0, 360.0, 210.0], [0.0, 0.0, 1.0]]), torch.zeros(1, 1)
    empty = SimpleNamespace(pos=torch.zeros(1, 1, 3), vel=torch.zeros(1, 1, 3), radius=none, drop=none, depth=lambda: none)
    rows = {"ours": [], "flat": [], "share": [], "flat share": [], "coated": []}
    for name in sorted(glob.glob(os.path.join(folder, "burst_*.npz"))):
        picture = torch.tensor(np.load(name)["dry"][:1])
        picture[:, 280:] = 30
        for size in (1.0e-3, 1.5e-3, 2.0e-3, 2.5e-3, 3.0e-3):
            for kind, cfg in (("ours", CameraCfg()), ("flat", CameraCfg(pupil=1e-4)), ("coated", CameraCfg(coated=True))):
                glass = LensWater(1, K, (720, 420), cfg)
                glass.volume[0, 0] = glass.bulk * size ** 3
                glass.place[0, 0] = torch.tensor([0.0, 180.0 / 360.0 * cfg.glass])
                v = through_spray(picture, torch.full((1, 420, 720), 100.0), torch.zeros(1, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]), K, empty, glass=glass)
                rows[kind].append(patch(v.rgb[0].numpy(), 180, 540, 390))
                if kind != "coated":
                    rows["share" if kind == "ours" else "flat share"].append(patch(v.wet[0].numpy(), 180, 540, 390))
    for kind, got in rows.items():
        for k in got[0]:
            a = np.array([g[k] for g in got])
            print(f"lens, {kind} ({len(a)}): {k} median {np.median(a):.3g}, from {a.min():.3g} to {a.max():.3g}", flush=True)


if __name__ == "__main__":
    {"clips": clips, "ours": ours, "lens": lens}[sys.argv[1]](os.path.expanduser(sys.argv[2]))
