"""Fast water (tasks/water_fast.py): where it stands is the physics' sea, objects stay, boats do not mix, and only the boat's camera uses it.

Needs Warp; runs on the processor.     python3 -m pytest usv_lab/tests/test_water_fast.py
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("warp")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                              # this copy's usv_lab, not an installed one

from usv_core import FlatWater, SeaCfg, SineWaveField, quat_from_euler, sea_state  # noqa: E402
from usv_lab.tasks.water_fast import FLOOR, FastWater, FastWaterCfg, dark_floor  # noqa: E402

W, H, DOWN = 128, 96, math.radians(10)
F = W / 2 / math.tan(math.radians(47 / 2))
K = [[F, 0.0, W / 2], [0.0, F, H / 2], [0.0, 0.0, 1.0]]


def sea_of(n, state=3, seed=3):
    return SineWaveField(sea_state(state, period="wind"), n, seed=seed)


def scene(n, sea, t, height=1.5, roll=0.0):
    """Cameras `height` over the water below them, 10 deg down, each looking its own way; empty pictures."""
    pos = torch.stack([torch.arange(n) * 37.0 - 5000.0, torch.arange(n) * -11.0 + 300.0, torch.zeros(n)], -1)
    pos[:, 2] = sea.height(pos[:, None, :2], t)[:, 0] + height
    quat = quat_from_euler(torch.full((n,), roll), torch.full((n,), DOWN), torch.arange(n) * 1.3)
    return torch.randint(0, 255, (n, H, W, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(0)), torch.full((n, H, W, 1), math.inf), pos, quat


def rays(quat):
    v, u = torch.meshgrid((H / 2 - torch.arange(H) - 0.5) / F, (W / 2 - torch.arange(W) - 0.5) / F, indexing="ij")
    local = torch.stack([torch.ones_like(u), u, v], -1).reshape(1, -1, 3).expand(quat.shape[0], -1, 3)
    q, r = quat[:, None, :3].expand_as(local), quat[:, None, 3:]
    return local + 2 * torch.linalg.cross(q, torch.linalg.cross(q, local) + r * local)


@pytest.mark.parametrize("state", [2, 3, 4, 5])
def test_the_water_is_drawn_where_the_physics_has_it(state):
    n, t = 6, 12.3
    sea = sea_of(n, state)
    rgb, depth, pos, quat = scene(n, sea, t)
    s = FastWater(n).draw(rgb, depth, pos, quat, K, sea, t)[1].reshape(n, -1)
    d = rays(quat)
    near = s * d.norm(dim=-1) < 30.0
    assert near.float().mean() > 0.3
    hit = pos[:, None] + d * torch.where(near, s, torch.zeros_like(s))[..., None]
    off = (hit[..., 2] - sea.height(hit[..., :2], t)).abs()[near]
    assert (off < 0.02).float().mean() > 0.997, f"{off.kthvalue(int(0.997 * off.numel())).values:.3f} m"
    # and it is the first water on the way: no crest was jumped over
    way = torch.linspace(0.02, 0.98, 60)
    over = torch.stack([(pos[:, None] + d * (s * near.nan_to_num() * f).nan_to_num(posinf=0.0)[..., None])[..., 2]
                        - sea.height((pos[:, None] + d * (s * near * f).nan_to_num(posinf=0.0, nan=0.0)[..., None])[..., :2], t) for f in way]).amin(0)
    assert (over[near] > -0.02).float().mean() > 0.997


def test_a_nearer_object_stays_and_one_under_water_is_hidden():
    n, t = 3, 4.0
    sea = sea_of(n)
    rgb, depth, pos, quat = scene(n, sea, t)
    water = FastWater(n)
    clean, far = water.draw(rgb, depth, pos, quat, K, sea, t)
    board = depth.clone()
    board[:, 20:80, 30:60] = 0.9 * far[:, 20:80, 30:60].clamp(max=150.0)                      # before the water, or before the sky
    board[:, 40:80, 70:100] = 1.1 * far[:, 40:80, 70:100]                                     # behind the water
    out, seen = water.draw(rgb, board, pos, quat, K, sea, t)
    assert torch.equal(out[:, 20:80, 30:60], rgb[:, 20:80, 30:60]) and torch.equal(seen[:, 20:80, 30:60], board[:, 20:80, 30:60])
    rest = torch.ones(H, W, dtype=torch.bool)
    rest[20:80, 30:60] = False
    assert torch.equal(out[:, rest], clean[:, rest]) and torch.equal(seen[:, rest], far[:, rest])


def test_each_boat_alone_looks_as_in_the_crowd():
    n, t = 5, 7.7
    sea = sea_of(n)
    rgb, depth, pos, quat = scene(n, sea, t)
    water = FastWater(n, seed=2)
    out, far = water.draw(rgb, depth, pos, quat, K, sea, t)
    for i in range(n):
        one, one_far = water.rows([i]).draw(rgb[i:i + 1], depth[i:i + 1], pos[i:i + 1], quat[i:i + 1], K, sea._rows([i]), t)
        assert torch.equal(one[0], out[i]) and torch.equal(one_far[0], far[i])


def test_the_seed_decides_the_look_and_a_reset_changes_only_that_boat():
    n, t = 4, 1.0
    sea = sea_of(n)
    args = (*scene(n, sea, t), K, sea, t)
    water = FastWater(n, seed=5)
    first = water.draw(*args)[0]
    assert torch.equal(first, water.draw(*args)[0]) and torch.equal(first, FastWater(n, seed=5).draw(*args)[0])
    assert not torch.equal(first, FastWater(n, seed=6).draw(*args)[0])
    water.reset(torch.tensor([2]))
    changed = (water.draw(*args)[0] != first).flatten(1).any(1)
    assert changed.tolist() == [False, False, True, False]
    pinned = FastWater(n, FastWaterCfg(clouds=(0.4, 0.4), sun_height=(30.0, 30.0)))
    assert torch.allclose(pinned.look[:, 2], torch.tensor(0.4)) and torch.allclose(pinned.look[:, 0], torch.tensor(30.0))


@pytest.mark.parametrize("roll", [0.0, 0.3])
def test_the_horizon_is_where_the_lens_says(roll):
    sea = FlatWater(1)
    quat = quat_from_euler(torch.tensor([roll]), torch.tensor([DOWN]), torch.zeros(1))
    rgb, depth = torch.zeros(1, H, W, 3, dtype=torch.uint8), torch.full((1, H, W), math.inf)
    far = FastWater(1).draw(rgb, depth, torch.tensor([[0.0, 0.0, 1.5]]), quat, K, sea, 0.0)[1]
    below = rays(quat)[0, :, 2].reshape(H, W) < 0
    assert (torch.isfinite(far[0]) != below).float().mean() < 0.001
    drop = -rays(quat)[0, :, 2].reshape(H, W)
    ok = drop > 0.05
    assert float((far[0] * drop - 1.5)[ok].abs().max()) < 0.02                                # flat water: a plane


def test_steep_crests_are_white_and_only_they():
    n, t = 6, 3.0
    sea = sea_of(n, 4)
    args = (*scene(n, sea, t, height=6.0), K, sea, t)
    look = dict(clouds=(1.0, 1.0), sun_height=(50.0, 50.0), light=(1.0, 1.0), warmth=(0.0, 0.0), roughness=(1.0, 1.0))
    bare, foamy = (FastWater(n, FastWaterCfg(foam=(v, v), **look)).draw(*args) for v in (-9.0, 1.0))
    s = foamy[1].reshape(n, -1)
    more = (foamy[0].float() - bare[0].float()).mean(-1).reshape(n, -1)
    water = torch.isfinite(s) & (s < 60.0)
    white = water & (more > 40)
    assert 0.0005 < float(white.sum() / water.sum()) < 0.10
    hit = args[2][:, None] + rays(args[3]) * torch.where(water, s, torch.zeros_like(s))[..., None]
    w = sea.waves
    fall = torch.stack([(w.amp[:, None] * w.k[:, None] * torch.sin(sea._phase(hit[..., :2], t - a))).sum(-1) for a in (0.0, 0.6, 1.3)]).amax(0)
    assert float(fall[white].mean()) > 2.0 * float(fall[water].mean()) and float(fall[white].min()) > 0.1


def test_a_small_picture_changes_no_more_than_the_same_one_drawn_finer():
    n, sea = 3, sea_of(3)
    pos, quat = scene(n, sea, 5.0)[2:]
    water, seen = FastWater(n, seed=1), {}
    for k in (1, 4):                                                        # 4 times finer, then averaged: what the small one should show
        lens = [[k * F, 0.0, k * W / 2], [0.0, k * F, k * H / 2], [0.0, 0.0, 1.0]]
        empty = torch.zeros(n, k * H, k * W, 3, dtype=torch.uint8), torch.full((n, k * H, k * W), math.inf)
        seen[k] = [torch.nn.functional.avg_pool2d(water.draw(*empty, pos, quat, lens, sea, 5.0 + i / 30)[0].float().mean(-1), k) for i in range(3)]
    change = {k: (v[1] - v[0]).abs().mean() + (v[2] - v[1]).abs().mean() for k, v in seen.items()}
    assert change[1] < 1.15 * change[4] and (seen[1][0] - seen[4][0]).abs().mean() < 12.0


def test_dark_floor_changes_the_colour_of_the_floor_only():
    scene = SimpleNamespace(backdrop=SimpleNamespace(spawn=SimpleNamespace(size=(1, 2), visual_material=SimpleNamespace(diffuse_color=(0.03, 0.18, 0.3)))), sky=1)
    dark_floor(scene)
    assert scene.backdrop.spawn.visual_material.diffuse_color == FLOOR and max(FLOOR) < 0.05 and (scene.backdrop.spawn.size, scene.sky) == ((1, 2), 1)


def test_only_the_boat_view_uses_it():
    lab = Path(__file__).resolve().parents[1] / "usv_lab"
    users = [p.name for p in lab.rglob("*.py") if p.name != "water_fast.py" and "water_fast" in p.read_text()]
    assert users == ["boat_view.py"]
