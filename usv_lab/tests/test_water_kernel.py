"""GPU water kernel, run on the CPU against fake Fabric meshes, checked vertex by vertex against usv_core's sea.

No Isaac Sim needed: Warp accepts any object shaped like Fabric's array interface, so the meshes here are
plain Warp arrays laid out the way Fabric lays them out (one bucket, meshes in a shuffled env order).

    python3 -m pytest usv_lab/tests/test_water_kernel.py
"""

import importlib.util
from pathlib import Path

import pytest
import torch

wp = pytest.importorskip("warp")

from usv_core import SeaCfg, SineWaveField  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "water_kernel", Path(__file__).resolve().parents[1] / "usv_lab" / "tasks" / "water_kernel.py")
water_kernel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(water_kernel)          # by path: the tasks package itself imports Isaac Lab


def fake_fabric_array_of_arrays(rows: list, attrib: str) -> dict:
    """Fabric's interface for an array-valued attribute (e.g. mesh points), one bucket."""
    pointers = wp.array([r.ptr for r in rows], dtype=wp.uint64, device="cpu")
    lengths = wp.array([r.size for r in rows], dtype=wp.uint64, device="cpu")
    info = {"type": (True, "f4", 3, 1, "vector"), "access": 2, "pointers": [int(pointers.ptr)],
            "counts": [len(rows)], "array_lengths": [int(lengths.ptr)]}
    return {"version": 1, "device": "cpu", "attribs": {attrib: info}, "_refs": (rows, pointers, lengths)}


def fake_fabric_ints(values: wp.array, attrib: str) -> dict:
    info = {"type": (True, "i4", 1, 0, ""), "access": 1, "pointers": [int(values.ptr)], "counts": [values.size]}
    return {"version": 1, "device": "cpu", "attribs": {attrib: info}, "_refs": (values,)}


def test_kernel_matches_the_physics_sea_at_every_vertex():
    wp.init()
    n_envs, n = 6, 9                                            # 6 seas, 9 x 9 vertex patches
    size = 40.0
    lin = torch.linspace(-size / 2, size / 2, n)
    gx, gy = torch.meshgrid(lin, lin, indexing="xy")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)    # [M, 2]
    m = grid.shape[0]
    sea = SineWaveField(SeaCfg(hs=(1.0, 4.0), tp=(5.0, 10.0)), n_envs, seed=3)
    g = torch.Generator().manual_seed(0)
    centre = (torch.rand(n_envs, 2, generator=g) - 0.5) * 20    # boat's place on its plot
    offset = (torch.rand(n_envs, 2, generator=g) - 0.5) * 500   # treadmill offset
    t = 123.4

    drawn = [4, 1, 5]                                           # meshes for 3 of the 6 envs, Fabric's order
    pts = [wp.zeros(m, dtype=wp.vec3, device="cpu") for _ in drawn]
    nrm = [wp.zeros(m, dtype=wp.vec3, device="cpu") for _ in drawn]
    tags = wp.array(drawn, dtype=wp.int32, device="cpu")
    # the interfaces own the pointer tables the kernel follows: keep them alive until it has run
    ifaces = (fake_fabric_array_of_arrays(pts, "points"), fake_fabric_array_of_arrays(nrm, "normals"),
              fake_fabric_ints(tags, "mmws:waterEnv"))
    points = wp.fabricarrayarray(data=ifaces[0], attrib="points")
    normals = wp.fabricarrayarray(data=ifaces[1], attrib="normals")
    env_of = wp.fabricarray(data=ifaces[2], attrib="mmws:waterEnv")

    water_kernel.write_water(points, normals, env_of, m, grid, sea.waves, centre, offset, t)
    wp.synchronize()

    voyage = grid[None] + centre[:, None, :] + offset[:, None, :]          # [N, M, 2]
    eta = sea.height(voyage, t)
    slope = sea.slope(voyage, t)
    for row, e in enumerate(drawn):
        p = torch.from_numpy(pts[row].numpy())
        q = torch.from_numpy(nrm[row].numpy())
        assert torch.allclose(p[:, :2], grid + centre[e], atol=1e-5), "vertex drawn in the wrong place"
        assert torch.allclose(p[:, 2], eta[e], atol=2e-3), f"height differs: {(p[:, 2] - eta[e]).abs().max()}"
        want = torch.cat([-slope[e], torch.ones(m, 1)], -1)
        want = want / want.norm(dim=-1, keepdim=True)
        assert torch.allclose(q, want, atol=2e-3)
        assert eta[e].abs().max() > 0.3                                     # a real sea, not a flat one


def _foam_run(sea_cfg, steps, dt=1 / 30, seed=3):
    wp.init()
    n_envs, n = 2, 21
    lin = torch.linspace(-40.0, 40.0, n)
    gx, gy = torch.meshgrid(lin, lin, indexing="xy")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)
    m = grid.shape[0]
    sea = SineWaveField(sea_cfg, n_envs, seed=seed)
    centre, offset = torch.zeros(n_envs, 2), torch.zeros(n_envs, 2)
    drawn = [1, 0]
    pts = [wp.zeros(m, dtype=wp.vec3, device="cpu") for _ in drawn]
    nrm = [wp.zeros(m, dtype=wp.vec3, device="cpu") for _ in drawn]
    col = [wp.zeros(m, dtype=wp.vec3, device="cpu") for _ in drawn]
    tags = wp.array(drawn, dtype=wp.int32, device="cpu")
    ifaces = (fake_fabric_array_of_arrays(pts, "points"), fake_fabric_array_of_arrays(nrm, "normals"),
              fake_fabric_array_of_arrays(col, "primvars:displayColor"), fake_fabric_ints(tags, "mmws:waterEnv"))
    points = wp.fabricarrayarray(data=ifaces[0], attrib="points")
    normals = wp.fabricarrayarray(data=ifaces[1], attrib="normals")
    colors = wp.fabricarrayarray(data=ifaces[2], attrib="primvars:displayColor")
    env_of = wp.fabricarray(data=ifaces[3], attrib="mmws:waterEnv")
    foam = torch.zeros(n_envs, m)
    history = []
    for k in range(steps):
        water_kernel.write_water_foam(points, normals, colors, env_of, foam, m, grid, sea.waves, centre, offset,
                                      k * dt, dt if k else 0.0)
        wp.synchronize()
        history.append(foam.clone())
    return sea, grid, pts, col, foam, history, drawn


def test_foam_on_steep_crests_none_on_calm_water_and_heights_unchanged():
    """Render-only: the foam kernel writes the same heights as the plain one, whitecaps appear in a steep wind sea
    and not in a gentle swell, and foam fades with time once born."""
    from usv_core import sea_state
    sea, grid, pts, col, foam, hist, drawn = _foam_run(sea_state(5, period="wind"), 90)
    t_last = 89 / 30
    eta = sea.height(grid[None].expand(2, -1, -1), t_last)
    for row, e in enumerate(drawn):
        assert torch.allclose(torch.from_numpy(pts[row].numpy())[:, 2], eta[e], atol=2e-3)
    covered = float((foam > 0.05).float().mean())
    assert 0.0 < covered < 0.5, covered                                       # some whitecaps, not a white sea
    c = torch.cat([torch.from_numpy(x.numpy()) for x in col])
    assert float(max(h.max() for h in hist)) > 0.9                             # crests turn fully white at some point
    assert float(c.min()) < 0.2                                                # deep water stays dark
    _, _, _, _, calm, _, _ = _foam_run(SeaCfg(hs=(0.2, 0.2), tp=(9.0, 9.0)), 30)
    assert float(calm.max()) == 0.0
    born = hist[10] > 0.5
    if bool(born.any()):                                                     # foam outlasts the crest, then fades
        later = hist[20][born]
        assert float(later.max()) > 0.0 and float(later.mean()) <= float(hist[10][born].mean()) + 1e-6
