"""The lidar's wave search as one Warp kernel: each ray marches and bisects in registers, no [boats x rays x waves]
tensors. Same maths as SeaLidar's torch loop (march `march_steps` steps across the ray's wave-band window, first
step with the ray at or below the surface brackets the hit, `refine_steps` bisections), so ranges match it to
float32 rounding. Optional: used only when warp imports and the tensors are on a CUDA device (SeaLidar backend
"auto"); the torch path stays the reference and the Mac default.

Sea: usv_core.SineWaveField (eta = sum a_i sin(k_i (x cos th_i + y sin th_i) - w_i t + phi_i)), FlatWater, or a SeaView.
"""

from __future__ import annotations

import math

import torch

_wp = None
_kernel = None
_cosine_kernel = None


def available(device) -> bool:
    """True if the warp backend can run on `device`."""
    if torch.device(device).type != "cuda":
        return False
    try:
        _load()
    except Exception:
        return False
    return True


def _load():
    global _wp, _kernel, _cosine_kernel
    if _kernel is not None:
        return
    import warp as wp

    wp.init()

    @wp.func
    def above(ox: float, oy: float, oz: float, dx: float, dy: float, dz: float, s: float, i: int, t: float,
              amp: wp.array2d(dtype=float), kx: wp.array2d(dtype=float), ky: wp.array2d(dtype=float),
              omega: wp.array2d(dtype=float), phase: wp.array2d(dtype=float), nwaves: int) -> float:
        px = ox + s * dx
        py = oy + s * dy
        eta = float(0.0)
        for j in range(nwaves):
            eta += amp[i, j] * wp.sin(kx[i, j] * px + ky[i, j] * py - omega[i, j] * t + phase[i, j])
        return oz + s * dz - eta

    @wp.kernel
    def sea_march(origin: wp.array2d(dtype=float), dirs: wp.array3d(dtype=float),
                  amp: wp.array2d(dtype=float), kx: wp.array2d(dtype=float), ky: wp.array2d(dtype=float),
                  omega: wp.array2d(dtype=float), phase: wp.array2d(dtype=float), times: wp.array(dtype=float),
                  start: wp.array2d(dtype=float), end: wp.array2d(dtype=float),
                  march_steps: int, refine_steps: int, nwaves: int, out: wp.array2d(dtype=float)):
        i, r = wp.tid()
        ox, oy, oz = origin[i, 0], origin[i, 1], origin[i, 2]
        dx, dy, dz = dirs[i, r, 0], dirs[i, r, 1], dirs[i, r, 2]
        t = times[i]
        inf = float(1.0e30)
        if above(ox, oy, oz, dx, dy, dz, 0.0, i, t, amp, kx, ky, omega, phase, nwaves) <= 0.0:
            out[i, r] = 0.0                                    # sensor under the water
            return
        s0 = start[i, r]
        s1 = end[i, r]
        if not (s1 > s0):
            out[i, r] = inf                                    # never enters the wave band
            return
        low = float(s0)
        high = float(s1)
        found = int(0)
        prev = float(s0)
        for step in range(1, march_steps + 1):
            s = s0 + (s1 - s0) * float(step) / float(march_steps)
            if above(ox, oy, oz, dx, dy, dz, s, i, t, amp, kx, ky, omega, phase, nwaves) <= 0.0:
                low = prev
                high = s
                found = 1
                break
            prev = s
        if found == 0:
            out[i, r] = inf
            return
        for _ in range(refine_steps):
            mid = 0.5 * (low + high)
            if above(ox, oy, oz, dx, dy, dz, mid, i, t, amp, kx, ky, omega, phase, nwaves) <= 0.0:
                high = mid
            else:
                low = mid
        out[i, r] = high

    @wp.kernel
    def cosine_at(origin: wp.array2d(dtype=float), dirs: wp.array3d(dtype=float), ranges: wp.array2d(dtype=float),
                  amp: wp.array2d(dtype=float), kx: wp.array2d(dtype=float), ky: wp.array2d(dtype=float),
                  omega: wp.array2d(dtype=float), phase: wp.array2d(dtype=float), times: wp.array(dtype=float),
                  nwaves: int, out: wp.array2d(dtype=float)):
        i, r = wp.tid()
        s = ranges[i, r]
        if not (s < 1.0e29):
            out[i, r] = 1.0                                    # no water met
            return
        dx, dy = dirs[i, r, 0], dirs[i, r, 1]
        px = origin[i, 0] + s * dx
        py = origin[i, 1] + s * dy
        sx = float(0.0)
        sy = float(0.0)
        for j in range(nwaves):
            g = amp[i, j] * wp.cos(kx[i, j] * px + ky[i, j] * py - omega[i, j] * times[i] + phase[i, j])
            sx += g * kx[i, j]
            sy += g * ky[i, j]
        out[i, r] = (sx * dx + sy * dy - dirs[i, r, 2]) / wp.sqrt(1.0 + sx * sx + sy * sy)

    _wp, _kernel, _cosine_kernel = wp, sea_march, cosine_at


def waves_of(sea, t, n: int, device, dtype):
    """(amp, kx, ky, omega, phase [N, K], t [N]) for a SineWaveField or a SeaView of one; None for other seas."""
    field, tt = sea, t
    if hasattr(sea, "_current") and hasattr(sea, "_t"):                 # SeaView: the rows' own copy, per-row time
        field, tt = sea._current(), sea._t(t)
    w = getattr(field, "waves", None)
    f = lambda x: x.to(device=device, dtype=torch.float32).contiguous()
    if w is None or not hasattr(w, "amp"):
        if type(field).__name__ != "FlatWater":
            return None
        z = torch.zeros(n, 1, device=device, dtype=torch.float32)       # flat water: one wave of zero height
        return z, z, z, z, z, torch.zeros(n, device=device, dtype=torch.float32)
    amp, k = f(w.amp), f(w.k)
    times = (tt.to(device=device, dtype=torch.float32).reshape(-1) if torch.is_tensor(tt) else
             torch.full((n,), float(tt), device=device, dtype=torch.float32))
    if times.numel() == 1:
        times = times.expand(n)
    return amp, (k * f(w.cos_dir)).contiguous(), (k * f(w.sin_dir)).contiguous(), f(w.omega), f(w.phase), times.contiguous()


def sea_ranges(origin, dirs, sea, t, start, end, march_steps: int, refine_steps: int, waves=None):
    """[N, R] range to the sea surface per ray (0 if the sensor is under water, inf if no hit), or None if the sea
    is not one the kernel knows (then use the torch path). origin [N, 3], dirs [N, R, 3], start / end [N, R]. waves: from
    waves_of, if the caller already has them."""
    _load()
    n, r = dirs.shape[0], dirs.shape[1]
    dev = dirs.device
    waves = waves_of(sea, t, n, dev, dirs.dtype) if waves is None else waves
    if waves is None:
        return None
    amp, kx, ky, omega, phase, times = waves
    f32 = lambda x: x.to(torch.float32).contiguous()
    out = torch.empty(n, r, device=dev, dtype=torch.float32)
    wp = _wp
    wdev = wp.device_from_torch(dev)
    wp.launch(_kernel, dim=(n, r), device=wdev,
              inputs=[wp.from_torch(f32(origin)), wp.from_torch(f32(dirs)), wp.from_torch(amp), wp.from_torch(kx),
                      wp.from_torch(ky), wp.from_torch(omega), wp.from_torch(phase), wp.from_torch(times),
                      wp.from_torch(f32(start)), wp.from_torch(f32(end)), int(march_steps), int(refine_steps),
                      int(amp.shape[1])],
              outputs=[wp.from_torch(out)])
    out = torch.where(out > 1.0e29, torch.full_like(out, math.inf), out)
    return out.to(dirs.dtype)


def hit_cosine(origin, dirs, ranges, waves):
    """[N, R] cosine of the angle between each beam and the water's normal where it lands, `ranges` [N, R] along it (inf:
    no water, reads 1). waves: from waves_of."""
    amp, kx, ky, omega, phase, times = waves
    out = torch.empty(ranges.shape, device=dirs.device, dtype=torch.float32)
    arr, f32 = _wp.from_torch, lambda x: x.to(torch.float32).contiguous()
    _wp.launch(_cosine_kernel, dim=tuple(ranges.shape), device=_wp.device_from_torch(dirs.device),
               inputs=[arr(f32(origin)), arr(f32(dirs)), arr(f32(ranges)), arr(amp), arr(kx), arr(ky), arr(omega), arr(phase),
                       arr(times), int(amp.shape[1])],
               outputs=[arr(out)])
    return out.to(dirs.dtype)
