"""GPU water: wave heights and normals written straight into the renderer's meshes, no CPU copy.

One Warp kernel thread per (mesh, vertex). Each thread evaluates the same sum of sine waves as
usv_core's SineWaveField (height and slope) at that vertex's voyage position, and writes the vertex
position and normal into Fabric, the scene data the RTX renderer draws from. All boats' meshes in one
launch; nothing goes through the CPU.

Kept free of Isaac Sim imports so it can be tested anywhere Warp runs (see usv_lab/tests).

Inputs, per launch:
  points, normals   Fabric arrays of arrays: [meshes][vertices] vec3, written
  env_of            Fabric array: which environment each mesh belongs to (the order Fabric hands
                    meshes over in is not the env order, so every mesh carries its env index)
  grid              [M] vec2: each vertex's (x, y) within its patch, centred on the boat
  centre, offset    [N] vec2: patch centre relative to the env origin (the boat's plot position),
                    and the treadmill offset. Heights use voyage position = grid + centre + offset;
                    the drawn vertex sits at grid + centre (relative to the env origin, its parent)
  waves             [N, K] amplitude, wavenumber, angular frequency, phase, cos and sin of direction
"""

from __future__ import annotations

import torch
import warp as wp


@wp.kernel
def _water_kernel(
    points: wp.fabricarrayarray(dtype=wp.vec3),
    normals: wp.fabricarrayarray(dtype=wp.vec3),
    env_of: wp.fabricarray(dtype=wp.int32),
    grid: wp.array(dtype=wp.vec2),
    centre: wp.array(dtype=wp.vec2),
    offset: wp.array(dtype=wp.vec2),
    amp: wp.array2d(dtype=float),
    wavenumber: wp.array2d(dtype=float),
    omega: wp.array2d(dtype=float),
    phase: wp.array2d(dtype=float),
    cos_dir: wp.array2d(dtype=float),
    sin_dir: wp.array2d(dtype=float),
    t: float,
):
    i, j = wp.tid()
    e = env_of[i]
    local = grid[j] + centre[e]
    voyage = local + offset[e]
    eta = float(0.0)
    sx = float(0.0)
    sy = float(0.0)
    for c in range(amp.shape[1]):
        cd = cos_dir[e, c]
        sd = sin_dir[e, c]
        psi = wavenumber[e, c] * (voyage[0] * cd + voyage[1] * sd) - omega[e, c] * t + phase[e, c]
        eta += amp[e, c] * wp.sin(psi)
        g = amp[e, c] * wavenumber[e, c] * wp.cos(psi)
        sx += g * cd
        sy += g * sd
    points[i][j] = wp.vec3(local[0], local[1], eta)
    normals[i][j] = wp.normalize(wp.vec3(-sx, -sy, 1.0))


def _vec2(x: torch.Tensor) -> wp.array:
    return wp.from_torch(x.float().contiguous(), dtype=wp.vec2)


def write_water(points, normals, env_of, num_vertices: int, grid: torch.Tensor, waves, centre: torch.Tensor,
                offset: torch.Tensor, t: float) -> None:
    """Fill every selected mesh. points/normals/env_of: Warp Fabric arrays (or anything with the same
    interface). grid [M, 2]; centre, offset [N, 2] torch tensors on the Warp device; waves: WaveComponents."""
    f = lambda x: wp.from_torch(x.float().contiguous())                   # [N, K], shared memory, no copy
    inputs = [points, normals, env_of, _vec2(grid), _vec2(centre), _vec2(offset),
              f(waves.amp), f(waves.k), f(waves.omega), f(waves.phase), f(waves.cos_dir), f(waves.sin_dir), float(t)]
    dim = (env_of.size, num_vertices)
    if grid.device.type == "cuda":
        # launch on PyTorch's stream: the boat positions and seas come from PyTorch work that may still be queued
        with wp.ScopedStream(wp.stream_from_torch(grid.device)):
            wp.launch(_water_kernel, dim=dim, inputs=inputs)
    else:
        wp.launch(_water_kernel, dim=dim, inputs=inputs, device="cpu")


# ---------------------------------------------------------------- foam (render-only, 10 Dec)
# Breaking-wave whitecaps as in the extension's field/fft.py: foam is born where the surface accelerates downward
# faster than FOAM_ACCEL g (each component oscillates at its own omega, so d2(eta)/dt2 = -sum omega^2 a sin(psi)),
# is fully white FOAM_SPAN g above that (the extension used 0.35 g, tuned on its FFT sea; a 48-wave sum peaks lower,
# so foam stayed at 20-40 % grey: coverage ~1 % of the surface at SS3-5, as real whitecaps, but faint), and lingers, fading with time constant FOAM_DECAY s: the brighter of "breaking now" and
# "was breaking recently" wins (a maximum, so passing waves do not pile up into a white sea). The colour goes from
# the deep-water colour to white; the water material reads it as displayColor.
FOAM_ACCEL = 0.35
FOAM_SPAN = 0.10
FOAM_DECAY = 0.8
GRAVITY = 9.81


@wp.kernel
def _water_foam_kernel(
    points: wp.fabricarrayarray(dtype=wp.vec3),
    normals: wp.fabricarrayarray(dtype=wp.vec3),
    colors: wp.fabricarrayarray(dtype=wp.vec3),
    env_of: wp.fabricarray(dtype=wp.int32),
    foam: wp.array2d(dtype=float),
    fine: wp.array(dtype=float),
    grid: wp.array(dtype=wp.vec2),
    centre: wp.array(dtype=wp.vec2),
    offset: wp.array(dtype=wp.vec2),
    amp: wp.array2d(dtype=float),
    wavenumber: wp.array2d(dtype=float),
    omega: wp.array2d(dtype=float),
    phase: wp.array2d(dtype=float),
    cos_dir: wp.array2d(dtype=float),
    sin_dir: wp.array2d(dtype=float),
    t: float,
    fade: float,
    deep: wp.vec3,
    foam_accel: float,
    foam_span: float,
    foam_alpha: float,
):
    i, j = wp.tid()
    e = env_of[i]
    local = grid[j] + centre[e]
    voyage = local + offset[e]
    eta = float(0.0)
    sx = float(0.0)
    sy = float(0.0)
    acc = float(0.0)
    for c in range(amp.shape[1]):
        cd = cos_dir[e, c]
        sd = sin_dir[e, c]
        psi = wavenumber[e, c] * (voyage[0] * cd + voyage[1] * sd) - omega[e, c] * t + phase[e, c]
        s = wp.sin(psi)
        eta += amp[e, c] * s
        acc -= omega[e, c] * omega[e, c] * amp[e, c] * s
        g = amp[e, c] * wavenumber[e, c] * wp.cos(psi)
        sx += g * cd
        sy += g * sd
    down = -acc / GRAVITY
    born = wp.clamp((down - foam_accel) / foam_span, 0.0, 1.0)
    f = wp.max(foam[e, j] * fade, born)
    foam[e, j] = f
    points[i][j] = wp.vec3(local[0], local[1], eta)
    normals[i][j] = wp.normalize(wp.vec3(-sx, -sy, 1.0))
    shown = f * fine[j] * foam_alpha                     # coarse far cells: a whitecap is smaller than a cell
    colors[i][j] = deep * (1.0 - shown) + wp.vec3(0.9, 0.92, 0.95) * shown


def foam_fineness(grid: torch.Tensor, cell: float = 1.5) -> torch.Tensor:
    """[M] 1 where the grid's local spacing is under `cell` m, falling as cell / spacing (to 0.05) beyond: whitecaps are
    a few metres across, so on a coarse far cell (the stretched grid reaches ~50 m) one would paint a white tile."""
    xs = torch.unique(grid[:, 0])
    gap = torch.diff(xs)
    sp = torch.cat([gap[:1], torch.maximum(gap[:-1], gap[1:]), gap[-1:]])            # local spacing per x line
    spx = sp[torch.searchsorted(xs, grid[:, 0].contiguous())]
    spy = sp[torch.searchsorted(xs, grid[:, 1].clamp(xs[0], xs[-1]).contiguous())]
    return (cell / torch.maximum(spx, spy).clamp_min(1e-6)).clamp(0.05, 1.0).float()


def write_water_foam(points, normals, colors, env_of, foam: torch.Tensor, num_vertices: int, grid: torch.Tensor, waves,
                     centre: torch.Tensor, offset: torch.Tensor, t: float, dt: float, deep=(0.0, 0.05, 0.12),
                     fine: torch.Tensor | None = None, accel: float = FOAM_ACCEL, span: float = FOAM_SPAN,
                     alpha: float = 1.0) -> None:
    """write_water plus per-vertex foam colours. foam: [envs, M] float32 torch tensor kept between frames (0 at start);
    fine: [M] foam_fineness (default: all 1)."""
    import math
    f = lambda x: wp.from_torch(x.float().contiguous())
    fade = math.exp(-max(dt, 0.0) / FOAM_DECAY) if dt > 0 else 0.0
    if fine is None:
        fine = torch.ones(grid.shape[0], device=grid.device)
    inputs = [points, normals, colors, env_of, wp.from_torch(foam), wp.from_torch(fine.float().contiguous()),
              _vec2(grid), _vec2(centre), _vec2(offset),
              f(waves.amp), f(waves.k), f(waves.omega), f(waves.phase), f(waves.cos_dir), f(waves.sin_dir), float(t),
              float(fade), wp.vec3(*deep), float(accel), float(span), float(alpha)]
    dim = (env_of.size, num_vertices)
    if grid.device.type == "cuda":
        with wp.ScopedStream(wp.stream_from_torch(grid.device)):
            wp.launch(_water_foam_kernel, dim=dim, inputs=inputs)
    else:
        wp.launch(_water_foam_kernel, dim=dim, inputs=inputs, device="cpu")
