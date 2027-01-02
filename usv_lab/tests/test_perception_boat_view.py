"""The boat's camera in a scenario (perception/boat_view.py): what the file says reaches the picture, and without a file nothing changes. The env's
own code runs, on stand-ins for Isaac.     python3 -m pytest usv_lab/tests/test_perception_boat_view.py
"""

import importlib
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("warp")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                              # this copy's usv_lab, not an installed one

from usv_core import quat_from_euler  # noqa: E402
from usv_core.conventions import body_to_world  # noqa: E402
from usv_core.scenario import parse, usv_bow  # noqa: E402

_spec = importlib.util.spec_from_file_location("test_asv_for_boat_view", Path(__file__).with_name("test_asv.py"))
_asv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_asv)
isaac = _asv.isaac                                       # stand-ins for Isaac Lab; the tasks package imported fresh

W, H = 128, 96
F = W / 2 / math.tan(math.radians(47 / 2))
UP = torch.tensor([[0.0, 0.0, 1.0]])


@pytest.fixture
def boats(isaac, monkeypatch):
    """boats(text of a scenario or None, number) -> an env whose own code made weather, spray and boat_view; the boats stand still at the
    middle of their plots, 3 m apart from the origin of the scene, and Isaac's picture is a grey wall that reaches 6 m far on its right side."""
    def make(text, n=3, change=lambda cfg: None, fresh=True):
        for name in [m for m in sys.modules if m.startswith("usv_lab.perception")]:
            monkeypatch.delitem(sys.modules, name)
        s = None if text is None else parse(text)
        monkeypatch.setenv("USV_BOW", "low" if s is None else usv_bow(s))
        importlib.import_module("usv_lab.tasks")
        cfgs, envs = (importlib.import_module(f"usv_lab.tasks.{m}") for m in ("usv_manager_env_cfg", "usv_manager_env"))
        cfg = cfgs.UsvFloatManagerEnvCfg()
        if s is not None:
            cfgs.with_scenario(cfg, s)
        cfg.scene.num_envs, cfg.lidar = n, None
        change(cfg)
        view = importlib.import_module("usv_lab.perception.boat_view")
        if view.wanted(cfg):
            view.prepare_scene(cfg)
        env = object.__new__(envs.UsvManagerEnv)
        t = lambda *v: SimpleNamespace(torch=torch.tensor(v).expand(n, -1).clone())
        body = MagicMock()
        body.data = SimpleNamespace(root_com_pos_w=t(3.0, 0.0, 0.1), root_link_quat_w=t(0.0, 0.0, 0.0, 1.0), root_com_lin_vel_w=t(0.0, 0.0, 0.0),
                                    root_com_ang_vel_w=t(0.0, 0.0, 0.0))
        rgb, depth = torch.full((n, H, W, 3), 90, dtype=torch.uint8), torch.full((n, H, W, 1), math.inf)
        depth[:, 30:60, 100:] = 6.0
        K = torch.tensor([[F, 0.0, W / 2], [0.0, F, H / 2], [0.0, 0.0, 1.0]]).expand(n, 3, 3)
        camera = SimpleNamespace(data=SimpleNamespace(output={"rgb": rgb, "distance_to_image_plane": depth}, intrinsic_matrices=K))
        env.cfg, env.num_envs, env.device, env.step_dt, env.reset_count, env.water = cfg, n, "cpu", 1 / 30, 0, None
        env.timer, env.sim = importlib.import_module("usv_lab.tasks.timing").StepTimer(), SimpleNamespace(is_rendering=True, render=lambda: None)
        env.scene = MagicMock(env_origins=torch.tensor([3.0, 0.0, 0.0]).expand(n, 3), sensors={"top_cam": camera})
        env.scene.__getitem__.return_value = body
        env._init_usv()
        if fresh:
            env.resample_sea(torch.arange(n))
        return env
    return make


def run(env, seconds):
    for _ in range(round(seconds / env.step_dt)):
        env.sim_time += env.step_dt
        env.update_spray()
    return env


RAIN = "air: {rain_mm_h: 8}\nsky: {clouds_share: 0.9}\nboat: {camera: training}\n"


@pytest.mark.parametrize("camera", ["training", "video"])
def test_rain_from_the_file_wets_the_glass_and_wind_from_behind_leaves_it_dry(boats, camera):
    text = RAIN.replace("training", camera)
    small = lambda cfg: vars(cfg.scene.top_cam).update(width=W, height=H)
    ahead, behind = (run(boats(text + f"wind: {{speed_ms: 12, from_deg: {d}}}", change=small), 4).boat_view for d in (0, 180))
    assert (ahead.wet.mean((1, 2)) > 0.05).all() and (ahead.rgb != ahead.clean).any()
    assert behind.wet.max() == 0 and torch.equal(behind.rgb, behind.clean)
    assert ahead.glass.noise == (camera == "training") and ahead.lost.max() == 0
    dry = run(boats("wind: {speed_ms: 12}\nboat: {camera: training}"), 0.2).boat_view
    assert dry.glass is None and dry.rain is None and torch.equal(dry.rgb, dry.clean) and dry.wet.max() == 0


def test_the_sun_of_the_file_moves_the_bright_side_and_isaacs_sun_with_it(boats):
    for side in (-20.0, 20.0):                                                                 # left, right
        env = boats(f"sky: {{sun_height_deg: 12, sun_from_deg: {side}}}\nboat: {{camera: training}}", 1)
        light = env.boat_view.clean[0, :, :100].float().mean(-1)                               # the wall is on the right
        assert (light[:, 50:].amax() > light[:, :28].amax() + 5) == (side > 0) and (light[60:, 50:].mean() > light[60:, :50].mean()) == (side > 0)
        sun = env.boat_view.water._day().sun.numpy()[0]
        assert torch.allclose(body_to_world(torch.tensor([env.cfg.scene.sun.init_state.rot]), UP)[0], torch.tensor(sun), atol=1e-6)
        assert sun[1] * side < 0 and math.degrees(math.asin(sun[2])) == pytest.approx(12)
    clear, grey, low = (boats(f"sky: {{clouds_share: {c}, sun_height_deg: {h}}}\nboat: {{camera: training}}", 1).cfg.scene for c, h in ((0, 40), (1, 40), (0, 5)))
    path = [boats(f"sky: {{clouds_share: {c}, sun_height_deg: 12}}\nboat: {{camera: training}}", 1).boat_view.clean[0, 45:90, :100].float().mean((0, 2)) for c in (0, 0.9)]
    clear_path, grey_path = (p[50:78].mean() - p[:28].mean() for p in path)                    # the sun mirrored in the water ahead
    assert clear_path > 20 and grey_path < 0.25 * clear_path
    assert grey.sun.spawn.intensity < 0.1 * clear.sun.spawn.intensity and low.sun.spawn.intensity < clear.sun.spawn.intensity
    assert low.sun.spawn.color[2] < clear.sun.spawn.color[2] < 1                               # redder


def test_one_sun_for_the_run_and_a_sky_and_a_rain_for_each_world(boats):
    text = "air: {rain_mm_h: [2, 9]}\nsky: {clouds_share: [0.5, 1], sun_height_deg: [10, 80], sun_from_deg: [-180, 180]}\nboat: {camera: training}\nrun: {seed: %d}"
    env, other = boats(text % 1, 6), boats(text % 2, 6)
    look = env.boat_view.water.look
    env.resample_sea(torch.tensor([0, 1]))
    assert look[:, 0].unique().numel() == look[:, 1].unique().numel() == 1 and look[0, 0] != other.boat_view.water.look[0, 0]
    assert look[:, 2].unique().numel() == 6 and look[:, 2].min() >= 0.5
    rain = env.boat_view.rain
    assert rain.unique().numel() == 6 and 2 <= rain.min() and rain.max() <= 9


def test_a_reset_of_some_worlds_leaves_the_others_alone(boats):
    env = run(boats(RAIN + "wind: {speed_ms: 12}", 4), 3)
    view = env.boat_view
    before, wet = view.rgb.clone(), view.wet.clone()
    env.resample_sea(torch.tensor([1, 3]))
    same = (view.rgb == before).flatten(1).all(1)
    assert same.tolist() == [True, False, True, False]
    assert view.wet[[1, 3]].max() == 0 and torch.equal(view.wet[[0, 2]], wet[[0, 2]])


def test_a_look_before_a_reset_does_not_leave_the_old_frame(boats):
    """Isaac draws once for each step and each sim.render: whoever looked before the reset of the same step gets a new frame after it."""
    env = boats("boat: {camera: training}", 2)
    drawn, output = [0], env.camera.data.output
    env.sim.render = lambda: drawn.__setitem__(0, drawn[0] + 1)
    env.boat_view.rgb
    output["rgb"][1] = 200                                                                     # where the boat of world 1 stands now
    env.resample_sea(torch.tensor([1]))
    assert (env.boat_view.clean[1, 32:40, 102:].float().mean() > 150) and drawn == [1]
    env.boat_view.rgb
    env.sim_time += env.step_dt
    env.resample_sea(torch.tensor([0]))                                                        # nobody had looked in this step
    env.boat_view.rgb
    assert drawn == [1]


def test_the_treadmill_does_not_show(boats):
    env = run(boats(RAIN + "wind: {speed_ms: 12}"), 3)
    env.sea_offset[:] = torch.tensor([400.0, -150.0, 0.0])
    env.boat_view._time = None
    was = {k: getattr(env.boat_view, k).clone() for k in ("rgb", "clean", "depth", "wet")}
    env.sea_offset += torch.tensor([9.7, -3.1, 0.0])
    env.boat.data.root_com_pos_w.torch -= torch.tensor([9.7, -3.1, 0.0])
    env.boat_view._time = None
    for k in ("rgb", "clean"):
        assert ((getattr(env.boat_view, k).int() - was[k].int()).abs() <= 1).float().mean() > 0.999, k
    assert torch.equal(env.boat_view.wet, was["wet"]) and ((env.boat_view.depth - was["depth"]).nan_to_num().abs() < 0.02).float().mean() > 0.999


def test_the_camera_moves_as_the_boat_carries_and_turns_it(boats):
    env = boats("boat: {camera: training}", 1)
    d, dt = env.boat.data, 1e-3
    quat = lambda t: quat_from_euler(torch.tensor([0.1 + 0.3 * t]), torch.tensor([0.05]), torch.tensor([0.8]))
    d.root_link_quat_w.torch = quat(0.0)
    d.root_com_ang_vel_w.torch = body_to_world(quat(0.0), torch.tensor([[0.3, 0.0, 0.0]]))                  # rolling at 17 deg/s
    d.root_com_lin_vel_w.torch = torch.tensor([[3.0, 0.5, -0.2]])
    pos, turned, vel = env.boat_view.eye()
    assert torch.allclose(pos - env.boat_state().pos, body_to_world(quat(0.0), torch.tensor([[1.0, 0.0, 1.65]])))
    down = body_to_world(turned, torch.tensor([[1.0, 0.0, 0.0]]))[0, 2]
    assert down < -0.1
    d.root_link_quat_w.torch = quat(dt)
    assert torch.allclose((env.boat_view.eye()[0] - pos) / dt, vel - torch.tensor([[3.0, 0.5, -0.2]]), atol=2e-3)
    assert (vel - torch.tensor([[3.0, 0.5, -0.2]])).norm() > 0.4


def test_the_glass_gets_the_wind_and_rain_of_the_env_once_a_step(boats, monkeypatch):
    env = boats(RAIN + "wind: {speed_ms: 12, from_deg: 40}\nspray: {detail: training}")
    calls = []
    step = env.boat_view.glass.step
    monkeypatch.setattr(env.boat_view.glass, "step", lambda *a: (calls.append(a), step(*a)))
    run(env, 0.1)
    cloud, pos, quat, vel, dt, wind, rain = calls[-1]
    assert len(calls) == 3 and cloud is env.spray and dt == env.step_dt and torch.equal(rain, torch.full((3,), 8.0))
    assert torch.allclose(wind, env.weather.wind.at(pos[:, None], env.sim_time, 1.55)[:, 0]) and 5 < wind.norm(dim=-1).min()
    env.boat_view.rgb, env.boat_view.wet
    env.update_spray()
    assert len(calls) == 3                                                                     # looking and asking again do not wet it twice
    first = env.boat_view.clean
    assert env.boat_view.clean is first and not torch.equal(run(env, env.step_dt).boat_view.clean, first)        # one picture a step, a new one the next


def test_spray_in_the_air_is_in_the_picture_and_its_truth_beside_it(boats):
    env = run(boats("wind: {speed_ms: 10}\nboat: {camera: training}\nspray: {detail: training}"), 0.1)
    view, cloud = env.boat_view, env.spray
    assert view.lost.max() == 0 and torch.equal(view.rgb, view.clean)
    with torch.inference_mode():
        cloud.pos[1, 0] = view.eye()[0][1] + torch.tensor([3.0, 0.0, -0.4])
        cloud.radius[1, 0], cloud.mass[1, 0], cloud.drop[1, 0], cloud.age[1, 0] = 0.4, 2.0, 3e-4, 0.3
        cloud._tick += 1
    view._time = None
    assert view.lost[1].max() > 0.2 and view.lost[[0, 2]].max() == 0 and (view.rgb[1] != view.clean[1]).any()
    assert torch.equal(view.rgb[[0, 2]], view.clean[[0, 2]])


def test_white_water_is_painted_on_the_sea_only(boats):
    env = run(boats("wind: {speed_ms: 6}\nboat: {camera: video}\nspray: {detail: video}\nsky: {sun_from_deg: 180}",
                    change=lambda cfg: vars(cfg.scene.top_cam).update(width=W, height=H)), 0.1)
    d = env.camera.data.output["distance_to_image_plane"]
    d[:, 30:60, 100:] = 5.0                                                                    # a thing that stands in the water beside the bow
    with torch.inference_mode():
        env.spray.foam[:] = 5.0
    view = env.boat_view
    view._time = None
    white = (view.rgb.int() - view.clean.int()).abs().amax(-1) > 8
    sea = view.depth[..., 0] < d[..., 0]
    assert white[sea & (view.depth[..., 0] < 8)].float().mean() > 0.3 and not white[~sea].any()


def test_objects_stay_and_the_sea_is_in_the_depth(boats):
    env = run(boats("wind: {speed_ms: 6}\nboat: {camera: training}\nsky: {sun_from_deg: 180}"), 2)
    view = env.boat_view
    wall = view.clean[:, 32:40, 102:]
    assert (wall == 90).all() and (view.depth[:, 32:40, 102:] == 6).all()
    pos, quat, _ = view.eye()                                                                  # where it is drawn is this env's sea, now
    ray = torch.stack([torch.ones(20), (W / 2 - torch.arange(20) - 0.5) / F, torch.full((20,), (H / 2 - 85.5) / F)], -1)
    at = pos[:, None] + view.depth[:, 85, :20] * torch.stack([body_to_world(q.expand(20, 4), ray) for q in quat])
    assert (at[..., 2] - env.sea.height(at[..., :2], env.sim_time)).abs().max() < 0.02
    assert torch.isfinite(view.depth[:, 70:, :90]).all() and torch.isinf(view.depth[:, :10]).all() and view.depth.shape == (3, H, W, 1)


def test_off_is_off(boats):
    lights = lambda c: (c.scene.top_cam and c.scene.top_cam.update_period, c.scene.sun.spawn.intensity, tuple(c.scene.sun.init_state.rot), c.scene.sky.spawn.intensity, tuple(c.scene.backdrop.spawn.visual_material.diffuse_color))
    plain = boats(None)
    blind = boats("wind: {speed_ms: 12}\nspray: {detail: training}")
    seeing = boats("wind: {speed_ms: 12}\nspray: {detail: training}\nboat: {camera: training}\nsky: {sun_from_deg: 40}")
    drawn = boats("boat: {camera: training}", change=lambda cfg: vars(cfg).update(draw_water_envs=2))
    assert plain.boat_view is blind.boat_view is drawn.boat_view is None and seeing.boat_view is not None
    assert lights(plain.cfg) == lights(drawn.cfg) and lights(plain.cfg)[1:] == lights(blind.cfg)[1:] and lights(plain.cfg)[:2] == (1 / 30, 3000.0)
    assert not set(lights(seeing.cfg)) & set(lights(plain.cfg)) and lights(seeing.cfg)[0] == 0.0
    point = torch.tensor([[[2.0, 1.0]]]).expand(3, 1, 2)
    for env in (blind, seeing):                                                                # the same boats fall on the same bow wave
        env.boat.data.root_com_lin_vel_w.torch[:] = torch.tensor([3.0, 0.0, -1.5])
        for i in range(12):
            env.sim_time += env.step_dt
            env.boat.data.root_com_pos_w.torch[:] = torch.tensor([3.0 + 0.1 * i, 0.0, 0.6 - 0.05 * i])
            if env is seeing and i % 2:
                assert env.boat_view.rgb is not None
            env.update_spray()
    assert blind.spray.thrown.sum() > 0
    for name in ("pos", "vel", "radius", "mass"):
        assert torch.equal(getattr(blind.spray, name), getattr(seeing.spray, name)), name
    assert torch.equal(blind.sea.height(point, 1.0), seeing.sea.height(point, 1.0))


def state(*things):
    """Everything spray and glass hold, tuples and tables of tensors too, and where their random numbers stand."""
    out = {}
    for i, x in enumerate(things):
        for k, v in vars(x).items():
            for j, w in (v.items() if isinstance(v, dict) else enumerate(v) if isinstance(v, tuple) else [("", v)]):
                if torch.is_tensor(w):
                    out[f"{type(x).__name__}.{k}.{j}"] = w.clone()
        out[f"{type(x).__name__} numbers"] = x._gen.get_state()
    return out


@pytest.mark.parametrize("camera", ["training", "video"])
def test_looking_changes_nothing_else(boats, camera):
    """As with the picture among the observations: Isaac asks for it while it builds the env, right after a reset, and at the end of every step. Two
    resets of all boats, one of some, one asked before and after."""
    text = f"wind: {{speed_ms: 14, from_deg: 20}}\nair: {{rain_mm_h: 6}}\nsky: {{clouds_share: 1}}\nspray: {{detail: {camera}}}\nboat: {{camera: {camera}}}"

    def small(cfg):
        from usv_core import LidarCfg
        vars(cfg.scene.top_cam).update(width=W, height=H)
        cfg.lidar = LidarCfg(channels=2, vertical_fov=(-15.0, -5.0), horizontal_res=10.0, noise_std=0.02)

    def life(look):
        env = boats(text, change=small, fresh=False)
        torch.manual_seed(0)
        look(env)
        env.resample_sea(torch.arange(3))
        look(env)
        scans, thrown = [], []
        env.boat.data.root_com_lin_vel_w.torch[:] = torch.tensor([3.0, 0.0, -3.9])
        for i in range(34):                                                                    # a step: spray up to now, scan, physics, resets, observations
            env.update_spray()
            env.update_lidar()
            scans.append(env.lidar_ranges.clone())
            thrown.append(env.spray.thrown.clone())
            env.sim_time += env.step_dt
            env.boat.data.root_com_pos_w.torch[:] = torch.tensor([3.0 + 0.1 * i, 0.0, 1.3 - 0.13 * (i % 12)])
            if i == 14:
                look(env)                                                                      # a reward that looks, before the reset
            if i in (7, 14):
                env.resample_sea(torch.tensor([1]))
            look(env)
            if i == 18:
                env.resample_sea(torch.arange(3))                                              # env.reset() by the user
                look(env)
        env.update_spray()
        return scans + thrown, state(env.spray, env.boat_view.glass), env

    (scans, blind, env), (looked_scans, looked, _) = life(lambda env: None), life(lambda env: env.boat_view.rgb)
    assert sum(scans[34:52]).max() > 0 and scans[-1].max() > 0 and env.boat_view.glass.landed.min() > 0
    for a, b in zip(scans, looked_scans):
        assert torch.equal(a, b)
    assert blind.keys() - {k for k in blind if "_tile" in k} <= looked.keys()
    assert [k for k in blind if not torch.equal(blind[k].nan_to_num(), looked[k].nan_to_num())] == []


def test_a_policy_can_have_the_picture(boats):
    camera_picture = importlib.import_module("usv_lab.mdp.observations").camera_picture
    env = run(boats(RAIN + "wind: {speed_ms: 9}"), 1)
    out = camera_picture(env)
    assert out.shape == (3, 3, 48, 64) and 0 <= out.min() and out.max() <= 1 and out.std() > 0.05
    assert out[0, 0, 0, 0].item() == pytest.approx(env.boat_view.rgb[0, :2, :2, 0].float().mean().item() / 255, abs=1e-5)
    with pytest.raises(ValueError, match="boat.camera"):
        camera_picture(SimpleNamespace(boat_view=None))


# ---- glare, haze and falling rain (order: light before the picture)

def grey(picture):
    return picture.float().mean(-1)


def test_the_meter_closes_towards_the_sun_and_opens_again_in_a_second_or_two(boats):
    env = boats("wind: {speed_ms: 8}\nsky: {sun_height_deg: 16}\nboat: {camera: training}", 1)
    view, d = env.boat_view, env.boat.data
    env.camera.data.output["distance_to_image_plane"][:] = math.inf
    towards = float(view.gain) if view.rgb is not None else 0
    assert 0.7 < towards < 0.9
    d.root_link_quat_w.torch = quat_from_euler(torch.zeros(1), torch.zeros(1), torch.tensor([math.radians(100)]))
    gains = []
    for _ in range(60):
        env.sim_time += env.step_dt
        view.rgb
        gains.append(float(view.gain))
    assert towards < gains[0] < towards + 0.05 and all(a <= b + 1e-6 for a, b in zip(gains, gains[1:]))
    assert gains[14] < 0.98 and gains[45] > 0.98 and gains[-1] > 0.99
    out = env.camera.data.output                                                               # a white deck in the sun behind is no glare, nor is foam
    out["rgb"][:, 60:], out["distance_to_image_plane"][:, 60:] = 255, 1.0
    view._time = None
    view.water.look[:, 8] = 3.0
    assert view.rgb is not None and (view.light[:, 24:60].float().mean(-1) > 0.7).float().mean() > 0.02 and float(view.gain) > 0.99
    env.resample_sea(torch.arange(1))
    assert view.rgb is not None and float(view.gain) > 0.99                                    # a new world: no memory of the last


def test_glare_whitens_the_drops_near_the_sun_and_not_those_far_from_it_or_turned_away(boats):
    """The same wet glass under a low sun ahead, and under the same sun 75 and 180 degrees to the side."""
    share = {}
    for side in (0, 75, 180):
        env = boats(f"air: {{rain_mm_h: 6}}\nsky: {{clouds_share: 0.5, sun_height_deg: 8, sun_from_deg: {side}}}\nwind: {{speed_ms: 10}}\nboat: {{camera: training}}", 6)
        env.camera.data.output["distance_to_image_plane"][:] = math.inf
        view = run(env, 12).boat_view
        wet, white = view.wet > 0.5, view.rgb.amin(-1) >= 245
        assert wet.float().mean() > 0.05
        near = torch.zeros(H, W, dtype=torch.bool)
        near[:36, 40:88] = True                                                               # the sun stands over the middle of the upper edge
        share[side] = [float((white & wet & part).sum() / (wet & part).sum()) for part in (near, ~near)]
    assert share[0][0] > 0.15 and share[0][1] < 0.2 * share[0][0]
    assert max(share[75] + share[180]) < 0.002


def test_haze_and_rain_hide_what_is_far_and_the_truth_says_how_much(boats):
    wall = lambda env: grey(env.boat_view.clean)[0, 7:18, 104:126]
    seen = {}
    for name, text in {"clear": "", "haze": "air: {visibility_km: 1}\n", "fog": "air: {visibility_km: 0.1}\n"}.items():
        env = boats(text + "sky: {sun_from_deg: 180}\nboat: {camera: training}", 1)
        o = env.camera.data.output
        o["rgb"][:], o["distance_to_image_plane"][:, 5:20, 100:] = 20, 60.0
        seen[name] = float(wall(env).mean())
        truth = env.boat_view.haze[0, 7:18, 104:126]
        see = {"clear": 50.0, "haze": 1.0, "fog": 0.1}[name]
        assert truth.mean().item() == pytest.approx(1 - math.exp(-3.9 * 62.5 / (1000 * see)), abs=0.02)
        assert env.boat_view.haze[0, :4].max() == 0 and float(env.boat_view.sight) == pytest.approx(see)
    assert 19 <= seen["clear"] < 40 < 75 < seen["haze"] < seen["fog"] - 40
    rain = [boats(f"air: {{rain_mm_h: {r}}}\nsky: {{clouds_share: 1}}\nboat: {{camera: training}}", 2).boat_view.haze[0, 70, 5] for r in (5, 50)]
    assert 0 < 2 * rain[0] < rain[1]


def test_falling_rain_is_drawn_and_kept_apart(boats):
    env = run(boats("air: {rain_mm_h: 40}\nsky: {clouds_share: 1}\nboat: {camera: training}\nwind: {speed_ms: 10, from_deg: 180}"), 0.1)
    view = env.boat_view                                                                       # from behind: the glass stays dry
    first, drops = view.rgb.clone(), view.drops.clone()
    assert view.wet.max() == 0 and 0 < drops.mean() < 0.02 and drops.max() < 0.7
    view._time = None
    assert torch.equal(view.rgb, first) and torch.equal(view.drops, drops)                     # the same moment again
    env.sim_time += env.step_dt
    assert not torch.equal(view.drops, drops)
    assert boats("boat: {camera: training}").boat_view.drops.max() == 0


def test_the_streaks_lean_the_way_the_wind_blows(boats):
    """Wind from the right carries the drops to the left while they fall, from the left to the right."""
    lean = {}
    for side in (90, -90):
        env, total = boats(f"air: {{rain_mm_h: 40}}\nsky: {{clouds_share: 1}}\nboat: {{camera: training}}\nwind: {{speed_ms: 14, from_deg: {side}}}", 6), 0.0
        blows = env.weather.wind.at(torch.zeros(6, 1, 3), 0.0, 1.5)[:, 0, 1].mean()                  # + to the left
        for _ in range(6):
            env.sim_time += env.step_dt
            d = env.boat_view.drops
            right, down = (d[:, 1:-1, 2:] - d[:, 1:-1, :-2]), (d[:, 2:, 1:-1] - d[:, :-2, 1:-1])
            total += float((right * down).sum())                                               # + where bright lines run from the upper right to the lower left
        lean[side] = total * float(blows.sign())
        assert abs(blows) > 5
    assert lean[90] > 0 and lean[-90] > 0, lean


def test_the_drops_on_the_glass_are_given_the_sun(boats, monkeypatch):
    """The sun stands beside the picture: only the drops can show it. They are lighter than the same drops drawn without it, most on its side."""
    env = boats("air: {rain_mm_h: 6}\nsky: {clouds_share: 0.5, sun_height_deg: 12, sun_from_deg: 30}\nwind: {speed_ms: 10}\nboat: {camera: training}", 6)
    env.camera.data.output["distance_to_image_plane"][:] = math.inf
    module, more = sys.modules[type(env.boat_view).__module__], []
    draw = module.through_spray

    def both(*a, **k):
        seen = draw(*a, **k)
        more.append((seen.rgb.float() - draw(*a, **{**k, "sun": None}).rgb.float()).mean(-1) * (seen.wet > 0.5))
        return seen
    monkeypatch.setattr(module, "through_spray", both)
    run(env, 12).boat_view.rgb
    left, right = more[-1][:, :, :W // 2].mean(), more[-1][:, :, W // 2:].mean()
    assert float(right) > 0.005 and float(right) > 5 * float(left.abs())


def test_a_clear_day_without_the_sun_in_view_is_the_picture_as_it_was(boats):
    """Mean difference under 3 of 255 against the picture before light went through the chain (its means over 16 x 16 pixels, kept here)."""
    env = run(boats("wind: {speed_ms: 8}\nsky: {sun_height_deg: 30, sun_from_deg: 180}\nboat: {camera: training}\nrun: {seed: 4}", 2), 1.0)
    now = torch.nn.functional.avg_pool2d(env.boat_view.clean.permute(0, 3, 1, 2).float(), 16).round().int()
    was = torch.tensor(BEFORE).reshape(now.shape)
    assert (now - was).abs().float().mean() < 1.0 and (now - was).abs().max() <= 4


BEFORE = [
    143, 143, 142, 142, 142, 142, 143, 143, 95, 94, 94, 94, 95, 95, 98, 100, 52, 52, 50, 48, 49, 47, 79, 90, 45, 50, 48, 47, 45, 48, 71, 79,
    48, 45, 43, 43, 47, 50, 52, 54, 31, 33, 32, 31, 30, 29, 31, 33, 157, 157, 156, 156, 156, 156, 157, 157, 110, 109, 110, 110, 110, 110,
    112, 113, 69, 69, 67, 64, 66, 64, 83, 90, 60, 65, 63, 62, 60, 63, 78, 83, 63, 60, 59, 59, 63, 66, 68, 69, 45, 47, 47, 46, 45, 43, 46,
    47, 176, 176, 176, 176, 176, 176, 176, 176, 130, 129, 129, 130, 130, 130, 130, 130, 90, 89, 86, 83, 84, 82, 87, 90, 75, 81, 78, 77, 74,
    78, 84, 87, 76, 72, 70, 71, 74, 78, 81, 83, 53, 56, 56, 54, 52, 50, 53, 56, 176, 176, 175, 175, 175, 175, 176, 176, 123, 122, 123, 124,
    124, 124, 125, 125, 70, 74, 78, 78, 78, 78, 87, 90, 71, 66, 64, 61, 61, 63, 75, 81, 58, 57, 53, 52, 52, 55, 55, 52, 44, 39, 40, 43, 40,
    41, 49, 56, 187, 187, 186, 186, 186, 186, 187, 187, 140, 138, 139, 141, 141, 140, 139, 139, 91, 95, 98, 98, 98, 98, 92, 90, 92, 87, 85,
    82, 82, 84, 83, 86, 78, 77, 73, 72, 72, 75, 74, 71, 64, 59, 59, 62, 59, 60, 67, 74, 201, 201, 201, 201, 201, 201, 201, 201, 162, 160,
    161, 162, 162, 162, 158, 157, 118, 122, 125, 124, 124, 124, 99, 90, 116, 109, 108, 104, 105, 106, 93, 91, 99, 99, 95, 92, 92, 97, 94,
    92, 81, 77, 77, 80, 77, 78, 85, 92]
