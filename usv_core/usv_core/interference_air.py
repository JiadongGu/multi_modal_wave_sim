"""Haze and falling rain between a camera and what it looks at.

    fade = extinction(visibility_km, rain_mm_h)                  # [1/m]: light from a thing d metres away arrives as exp(-fade d); air_light takes its place
    streaks = falling(rain, wind, vel, quat, K, depth, height)             # [N, H, W] share of each pixel that drops near the camera cover

Haze. Visibility is where a black thing keeps 2 % of its contrast against the sky (Koschmieder): exp(-3.9 d / visibility). Rain has its own:
0.16 R^0.74 per km at R mm/h, measured by Shipley et al. 1974, read as quoted in Atmosfera 39 (2024), 10.20937/ATM.53491, whose own two sites gave
0.11 R^0.88 and 0.12 R^0.81: 7.4 km at 5 mm/h, 4.4 at 10, 2.7 at 20, 1.3 at 50. The drops drawn here (rain_drops) take 0.67 to 1.34 per km at 10 mm/h,
without and with the light they only bend by a hair; the law, 0.88, lies between.

Falling rain. The drops are those that land on the glass (interference_camera.rain_drops: sizes, number, fall) in the same wind, seen from the moving
camera. Each is a line as long as it flies while the shutter is open, and thin: a drop 2 mm wide that flies 27 mm in 1/300 s covers what is behind
it for 6 % of the time. So a line is faint, and only drops near the camera can be seen at all: a drop is drawn if it changes a pixel by more than FAINT
of the sky's light, nearest first if there are too many. All others are the haze. Every picture has new drops: a real one crosses it in one or two.
Drops are as bright as the sky on average, since each shows nearly the whole of it.

NOT modelled: glitter of drops in the sun, a rainbow, drops that shake, gusts smaller than the wind of the scenario, rain blown over the boat's own hull.
"""

from __future__ import annotations

import math

import torch
import warp as wp

from .conventions import quat_to_matrix
from .interference_camera import _lens, rain_drops

wp.set_module_options({"enable_backward": False})

KOSCHMIEDER = 3.9
FAINT = 0.02                                                        # a change smaller than this share of the light between sky and scene is not drawn
NEAREST = 0.06                                                      # [m] drops nearer than this would hit the housing
SHAKE = 0.5                                                         # [m/s] how much the drops' ways differ, by eye


def rain_extinction(rain):
    """[1/m] at `rain` mm/h."""
    return 1.6e-4 * rain ** 0.74


def extinction(visibility_km, rain=0.0):
    """[1/m] in air one can see `visibility_km` through, with `rain` mm/h falling in it."""
    return KOSCHMIEDER / (1e3 * visibility_km) + rain_extinction(rain)


@wp.kernel
def _draw(
    boat: wp.array(dtype=int), start: wp.array(dtype=wp.vec2), way: wp.array(dtype=wp.vec2),       # [pixels] where a drop is when the shutter opens, how far it goes
    wide: wp.array(dtype=float), area: wp.array(dtype=float),       # [pixels] breadth of its line; [pixels^2] of the drop
    z: wp.array(dtype=float), far: wp.array(dtype=float, ndim=3),
    out: wp.array(dtype=float, ndim=3),
):
    q = wp.tid()
    e = boat[q]
    h = out.shape[1]
    w = out.shape[2]
    a = start[q]
    d = way[q]
    long = wp.length(d)
    along = d / wp.max(long, 1.0e-6)
    s = 0.5 * wide[q]
    reach = 2.0 * s + 0.5
    flat = wp.abs(along[0]) > wp.abs(along[1])                      # walk along the longer side, a few pixels across at each
    k = 1 if flat else 0
    main = 1 - k
    slope = along[k] / wp.where(wp.abs(along[main]) < 1.0e-6, 1.0, along[main])
    lo = wp.min(a[main], a[main] + d[main]) - reach
    hi = wp.max(a[main], a[main] + d[main]) + reach
    size_main = w if flat else h
    size_k = h if flat else w
    side = reach * wp.sqrt(1.0 + slope * slope) + 0.5
    strong = area[q] / ((long + 2.5066 * s) * 2.5066 * s)           # the light it takes is the same however thin the line
    for i in range(wp.max(int(wp.floor(lo)), 0), wp.min(int(wp.floor(hi)) + 1, size_main)):
        c = a[k] + (float(i) + 0.5 - a[main]) * slope
        for j in range(wp.max(int(wp.floor(c - side)), 0), wp.min(int(wp.floor(c + side)) + 1, size_k)):
            x = i if flat else j
            y = j if flat else i
            if z[q] >= far[e, y, x]:
                continue
            p = wp.vec2(float(x) + 0.5, float(y) + 0.5) - a
            t = p[0] * along[0] + p[1] * along[1]
            n = p[0] * along[1] - p[1] * along[0]
            over = wp.max(wp.max(-t, t - long), 0.0)
            wp.atomic_add(out, e, y, x, strong * wp.exp(-(n * n + over * over) / (2.0 * s * s)))


@torch.no_grad()
def falling(rain, wind, vel, quat, K, depth, height, exposure: float = 1 / 300, pupil: float = 1e-3, most: int = 64, gen=None):
    """[N, H, W] the share of each pixel's light that comes from drops falling near the camera. rain [N] mm/h, wind and vel [N, 3] of air and camera
    [m/s], quat of the camera (x ahead, z up), depth [N, H, W, (1)] of the scene along the lens axis, height [N] of the camera over the water."""
    n, h, w = depth.shape[:3]
    dev, (fx, fy, cx, cy) = depth.device, _lens(K)
    out = torch.zeros(n, h, w, device=dev)
    f = math.sqrt(fx * fy)
    size, fall, many = rain_drops(rain)                                                             # [B], [B], [N, B] per m^3
    near = torch.minimum(size ** 2 * f / (fall * exposure * FAINT), size.new_tensor(30.0))          # [B] a drop further off is too faint
    near = torch.where((size / (fall * exposure) > FAINT) & (near > NEAREST), near, 0.0)
    margin = 0.1                                                                                    # drops that only begin or end in the picture
    room = (w / fx + 2 * margin) * (h / fy + 2 * margin) / 3
    mean = many * room * near ** 3                                                                  # drops of each size in view
    scale = (0.8 * most / mean.sum(-1).clamp_min(1e-9)).clamp(max=1.0) ** (1 / 3)                   # too many: only the nearer ones
    count = (mean.sum(-1) * scale ** 3 + torch.rand(n, device=dev, generator=gen)).floor().clamp(max=most)
    dice, shake = torch.rand(n, most, 4, device=dev, generator=gen), torch.randn(n, most, 3, device=dev, generator=gen)        # as many for every boat, whatever it needs
    if not bool((count > 0).any()):
        return out
    b, j = (torch.arange(most, device=dev) < count[:, None]).nonzero(as_tuple=True)
    share = (mean / mean.sum(-1, keepdim=True).clamp_min(1e-12)).cumsum(-1)
    kind, u = torch.searchsorted(share, dice[..., 3].contiguous()).clamp(max=len(size) - 1)[b, j], dice[b, j]
    z = (near[kind] * scale[b]) * u[:, 0] ** (1 / 3)
    at = torch.stack([-cx / fx - margin + u[:, 1] * (w / fx + 2 * margin), -cy / fy - margin + u[:, 2] * (h / fy + 2 * margin)], -1)
    turn = quat_to_matrix(quat.float())
    axes = torch.stack([-turn[..., 1], -turn[..., 2], turn[..., 0]], -1)                            # world from camera: right, down, ahead
    move = (wind - vel).float()[b] + SHAKE * shake[b, j]
    move[:, 2] -= fall[kind]
    move = (move[:, None] @ axes[b])[:, 0] * exposure
    middle = torch.cat([at * z[:, None], z[:, None]], -1)
    first, last = middle - move / 2, middle + move / 2
    over = height[b] + (middle[:, None] @ axes[b].transpose(1, 2))[:, 0, 2]                          # above still water
    ok = (first[:, 2] > NEAREST) & (last[:, 2] > NEAREST) & (over > 0)
    lens, mid = torch.tensor([fx, fy], device=dev), torch.tensor([cx, cy], device=dev)
    first, last = (p[:, :2] / p[:, 2:].clamp_min(1e-3) * lens + mid for p in (first, last))
    looks = f * size[kind] / z                                                                      # [pixels]
    wide = (looks ** 2 + (f * pupil / z) ** 2 / 2 + 0.7 ** 2).sqrt()                                # the drop, out of focus, and the pixel
    b, first, last, wide, looks, z = (v[ok].contiguous() for v in (b.int(), first, last, wide, looks, z))
    if len(b):
        wp.init()
        cuda = dev.type == "cuda"
        far = torch.where(depth > 0, depth, math.inf).reshape(n, h, w).float().contiguous()
        with wp.ScopedStream(wp.stream_from_torch(dev) if cuda else None):
            wp.launch(_draw, dim=len(b), device=wp.device_from_torch(dev), inputs=[
                wp.from_torch(b), wp.from_torch(first, dtype=wp.vec2), wp.from_torch(last - first, dtype=wp.vec2), wp.from_torch(wide),
                wp.from_torch(math.pi / 4 * looks ** 2), wp.from_torch(z), wp.from_torch(far), wp.from_torch(out)])
    return out.clamp_(max=1.0)
