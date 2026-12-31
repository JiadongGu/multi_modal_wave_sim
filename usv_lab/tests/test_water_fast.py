"""Fast water (tasks/water_fast.py): where it stands is the physics' sea, objects stay, boats do not mix, and only the boat's camera uses it.

Needs Warp; runs on the processor.     python3 -m pytest usv_lab/tests/test_water_fast.py
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

wp = pytest.importorskip("warp")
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
    off = (out[:, 20:80, 30:60].int() - rgb[:, 20:80, 30:60].int()).abs()
    assert off.max() <= 16 and off.float().mean() < 1.5                                       # up to 150 m of clear air before colours no thing has
    near = depth.clone()
    near[:, 20:80, 30:60] = 1.0                                                               # the water is at least 1.5 m off
    off = (water.draw(rgb, near, pos, quat, K, sea, t)[0][:, 20:80, 30:60].int() - rgb[:, 20:80, 30:60].int()).abs()
    assert off.max() <= 4 and (off == 0).float().mean() > 0.98 and torch.equal(seen[:, 20:80, 30:60], board[:, 20:80, 30:60])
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


def test_foam_close_to_a_fine_camera_has_holes_and_froth_and_small_pictures_are_as_before(monkeypatch):
    """The same white water drawn with and without the finer foam (CLOSE = 0): close by many more edges and less even white, about as much white in all."""
    from usv_lab.tasks import water_fast
    n, t, look = 8, 3.0, dict(clouds=(1.0, 1.0), sun_height=(50.0, 50.0), light=(1.0, 1.0), warmth=(0.0, 0.0), roughness=(1.0, 1.0), foam=(4.0, 4.0))
    sea = sea_of(n, 4)
    _, _, pos, quat = scene(n, sea, t, height=2.0)
    got = {}
    for close in (water_fast.CLOSE, 0.0):
        monkeypatch.setattr(water_fast, "CLOSE", close)
        wp.get_module(water_fast.__name__).mark_modified()
        water = FastWater(n, FastWaterCfg(**look))
        for size, f in ((96, F), (240, 10 * F)):                                                # the training picture; a piece of one 1280 wide
            k = [[f, 0.0, size / 2], [0.0, f, 0.0 if size > 200 else size / 2], [0.0, 0.0, 1.0]]
            rgb, far = water.draw(torch.zeros(n, size, size, 3, dtype=torch.uint8), torch.full((n, size, size), math.inf), pos, quat, k, sea, t)
            got[close, size] = rgb.float().mean(-1), far
    monkeypatch.undo()
    wp.get_module(water_fast.__name__).mark_modified()
    (new, far), (old, _) = got[water_fast.CLOSE, 240], got[0.0, 240]
    assert torch.equal(got[water_fast.CLOSE, 96][0], got[0.0, 96][0])
    white = (old > 200) & (far < 8.0)
    assert float(white.float().mean()) > 0.02
    edges = lambda p: (p[:, 1:] - p[:, :-1]).abs()[white[:, 1:] & white[:, :-1]].mean()
    assert float(edges(new)) > 3 * float(edges(old)), (float(edges(new)), float(edges(old)))
    assert float(new[white].mean()) > 0.75 * float(old[white].mean())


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


CLEAR = dict(clouds=(0.0, 0.0), light=(1.0, 1.0), warmth=(0.0, 0.0), depth_tone=(0.0, 0.0), murk=(1.0, 1.0), roughness=(1.0, 1.0), foam=(1.0, 1.0))


def towards(sun, wind=8.0, turn=0.0, **cfg):
    """What a camera sees that looks `turn` deg beside a sun `sun` deg up, on a windy sea: (water, function of its light)."""
    sea = SineWaveField(SeaCfg(hs=(0.05 * wind,) * 2, tp=(2.8, 2.8)), 1, seed=3)
    empty = torch.zeros(1, H, W, 3, dtype=torch.uint8), torch.full((1, H, W), math.inf)
    water = FastWater(1, FastWaterCfg(sun_height=(sun, sun), sun_from=(turn, turn), **{**CLEAR, **cfg}))
    pos, quat = torch.tensor([[0.0, 0.0, 1.6]]), quat_from_euler(torch.zeros(1), torch.tensor([DOWN]), torch.zeros(1))
    return water, lambda t=5.0, **kw: water.light(*empty, pos, quat, K, sea, t, **kw)


def test_the_picture_of_isaac_comes_back_from_light_as_it_was():
    """All of it bit for bit but for the dark side of glowing colours, 255 beside 0, which half floats miss by a few steps."""
    every = torch.stack(torch.meshgrid(*[torch.arange(0, 256, 5)] * 3, indexing="ij"), -1).reshape(1, 52, -1, 3).to(torch.uint8)
    dull = every.amin(-1).float() > 0.25 * every.amax(-1).float()
    d, h, w = torch.full((1, *every.shape[1:3]), 0.5), *every.shape[1:3]
    pos, quat = torch.tensor([[0.0, 0.0, 5.0]]), quat_from_euler(*torch.zeros(3, 1))
    lens = [[1e5, 0.0, w / 2], [0.0, 1e5, h / 2], [0.0, 0.0, 1.0]]
    for seed in range(3):                                                                     # other exposures and tints
        water = FastWater(1, seed=seed)
        off = (water.draw(every, d, pos, quat, lens, FlatWater(1), 0.0)[0].int() - every.int()).abs().amax(-1)
        assert dull.float().mean() > 0.4 and off[dull].max() <= 1 and (off[dull] == 0).float().mean() > 0.99 and off.max() <= 5


def test_the_path_of_the_sun_is_sparks_with_the_light_of_the_smooth_one(monkeypatch):
    from usv_lab.tasks import water_fast
    water, look = towards(14.0)
    path = lambda L: L[0, 40:, 50:78].float().mean(-1)                                         # under the horizon, towards the sun
    sparks = torch.stack([path(look(5.0 + 1.3 * i)[0]) for i in range(12)])
    monkeypatch.setattr(water_fast, "SHARP", 1.0)                                              # nothing is looked up: the smooth formula
    fresh = water_fast.wp.get_module(water_fast.__name__)
    fresh.mark_modified()
    try:
        smooth = torch.stack([path(look(5.0 + 1.3 * i)[0]) for i in range(12)])
    finally:
        monkeypatch.undo()
        fresh.mark_modified()
    assert abs(float(sparks.mean() / smooth.mean()) - 1) < 0.08
    assert float(smooth.mean()) > 0.5 and float((sparks - smooth).std()) > 0.1 * float(smooth.mean())


def test_the_glare_ends_when_the_boat_turns_away_and_is_wide_in_wind():
    path = lambda turn, wind=8.0: torch.stack([towards(14.0, wind, turn)[1](5.0 + 2 * i)[0][0, 40:].float().mean(-1) for i in range(4)])
    white = lambda turn: float((path(turn) > 1.0).float().mean())

    def width(wind):
        across = path(0, wind).mean((0, 1))
        return int((across > (across.min() + across.max()) / 2).sum())
    assert white(0) > 0.08 and white(75) < 0.004 and white(180) < 0.004
    assert width(3.0) < 0.8 * width(14.0)


def test_the_sun_is_white_when_up_and_orange_when_low():
    for height, low, high in ((14.0, 0.9, 1.0), (1.0, 0.0, 0.6)):
        way, light = towards(height)[0].sun()
        assert low < float(light[0, 2] / light[0, 0]) < high and float(way[0, 2]) == pytest.approx(math.sin(math.radians(height)))
    L = towards(4.0)[1]()[0][0].float()                                                        # the disc is in the picture, with all its light
    out = L.mean(-1)
    v, u = divmod(int(out.argmax()), W)
    assert abs(u + 0.5 - W / 2) < 2 and abs(H / 2 - v - 0.5 - F * math.tan(DOWN + math.radians(4.0))) < 2
    assert float(L[v - 6:v + 7, u - 6:u + 7].sum((0, 1))[1]) / F ** 2 == pytest.approx(float(towards(4.0)[0].sun()[1][0, 1]), rel=0.25)


@pytest.mark.parametrize("see", [5.0, 1.0, 0.2])
def test_haze_takes_what_its_formula_says(see):
    """A grey wall 60 m off: its light x exp(-3.9 d / visibility) and that of the air for the rest."""
    water, look = towards(30.0, turn=120.0)
    air = lambda wall: water.light(torch.full((1, H, W, 3), wall, dtype=torch.uint8), torch.full((1, H, W), 60.0), torch.tensor([[0.0, 0.0, 300.0]]),
                                   quat_from_euler(*torch.zeros(3, 1)), K, FlatWater(1), 0.0)[0][0].float()
    water.sight[:] = 50.0
    contrast = air(200) - air(20)
    water.sight[:] = see
    way = 60.0 * rays(quat_from_euler(*torch.zeros(3, 1)))[0].norm(dim=-1).reshape(H, W, 1)
    lost = torch.exp(-3.9 * way / (1000 * see)) / torch.exp(-3.9 * way / 50000)
    assert ((air(200) - air(20)) / contrast - lost).abs().max() < 0.01
    gone = 1 - torch.exp(-3.9 * way / (1000 * see))
    assert torch.allclose(water.hazed(torch.full((1, H, W), 60.0), torch.tensor([300.0]), torch.tensor(K))[0], gone[..., 0], atol=1e-5)
    line = {}
    for water.sight[0] in (50.0, see):                                                         # and the sea runs into the sky: rows 17 to 20, 24 to 27
        L = look()[0][0].float()
        line[round(float(water.sight), 3)] = float((L[17:20].mean() - L[24:27].mean()) / L[17:20].mean())
    assert line[50.0] > 0.4 and line[see] < {5.0: 1.0, 1.0: 0.75, 0.2: 0.4}[see] * line[50.0]


def test_haze_dims_the_sun_and_its_path_and_50_km_is_the_clear_day():
    water, look = towards(14.0)
    way, clear = water.sun()
    path = [float(look()[0][0, 40:, 50:78].float().mean())]
    light = [float(clear.mean())]
    for see, rain in ((5.0, 0.0), (1.0, 0.0), (50.0, 20.0), (50.0, 3.0)):
        water.sight[:], water.rain[:] = see, rain
        light.append(float(water.sun()[1].mean()))
        path.append(float(look()[0][0, 40:, 50:78].float().mean()))
    assert light[1] < 0.2 * light[0] and light[2] < 0.01 * light[0] and light[3] < 0.2 * light[0] and 0.4 < light[4] / light[0] < 0.8 and path[2] < 0.6 * path[0]
    from usv_lab.tasks.water_fast import direct_share
    assert float(direct_share(torch.tensor([14.0]), torch.tensor([50.0]), torch.tensor([0.0]))) == 1.0


def test_drops_cover_a_share_of_the_pixel_and_the_last_stage_ends_softly():
    water, look = towards(40.0, turn=180.0)
    drops = torch.zeros(1, H, W)
    drops[0, 70, 20:30] = 0.25
    dry, wet = look()[0].float(), look(drops=drops)[0].float()
    same = torch.ones(H, W, dtype=torch.bool)
    same[70, 20:30] = False
    assert torch.equal(dry[0, same], wet[0, same])
    whole = (wet - 0.75 * dry)[0, 70, 20:30] / 0.25                                            # the light of the drops: one for all
    assert whole.std(0).max() < 0.02 and 0.2 < float(whole.mean()) < 1.5
    steps = torch.tensor([0.0, 0.5, 1.0, 2.0, 4.0, 9.0, 1e4])[None, None, :, None].expand(1, 1, 7, 3).half()
    shown = water.develop(steps)[0, 0, :, 1].tolist()
    assert shown[0] == 0 and shown[-1] == 255 and all(a < b for a, b in zip(shown, shown[1:-1])) and shown[2] < 225 and shown[5] >= 254
    assert water.develop(steps, torch.tensor([0.5]))[0, 0, 3, 1] == shown[2]                    # the meter


def test_dark_floor_changes_the_colour_of_the_floor_only():
    scene = SimpleNamespace(backdrop=SimpleNamespace(spawn=SimpleNamespace(size=(1, 2), visual_material=SimpleNamespace(diffuse_color=(0.03, 0.18, 0.3)))), sky=1)
    dark_floor(scene)
    assert scene.backdrop.spawn.visual_material.diffuse_color == FLOOR and max(FLOOR) < 0.05 and (scene.backdrop.spawn.size, scene.sky) == ((1, 2), 1)


def test_only_the_boat_view_uses_it():
    lab = Path(__file__).resolve().parents[1] / "usv_lab"
    users = [p.name for p in lab.rglob("*.py") if p.name != "water_fast.py" and "water_fast" in p.read_text()]
    assert users == ["boat_view.py"]
