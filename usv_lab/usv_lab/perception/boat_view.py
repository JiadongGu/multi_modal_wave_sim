"""What the boat's camera shows in a scenario: the one place where Isaac's picture gets this world's sea, sky, spray and rain.

    env.boat_view                    made by the env if its scenario has a camera (and Isaac draws no water of its own), else None
    env.boat_view.rgb                [N, H, W, 3] uint8, what the camera shows
    env.boat_view.clean              the same before spray and glass, with the haze and falling rain in it
    env.boat_view.depth              [N, H, W, 1] along the lens axis with the sea in it, inf: sky. The truth: spray and drops are not in it
    env.boat_view.lost, .wet         [N, H, W] truths: share of the light that spray in the air took, share that came through water on the glass
    env.boat_view.haze, .drops       [N, H, W] truths: share of the light that haze and far rain took, share that falling drops near the camera cover
    env.boat_view.light              [N, H, W, 3] half floats: the light that reaches the boat, before spray, glass and camera; 1 is about
                                     white, the sun and its sparks lie far above: where glare will be is where this is large
    env.boat_view.gain               [N] what the camera's meter does, 1: nothing
    env.boat_view.rain, .sight       this world's rain [mm/h] (None: no rain in the file) and visibility [km]; .water.look: how its day looks (water_fast.py)

The chain, each stage reading the env's own sea, time, wind, spray and boat:

    Isaac's rgb and depth -> light -> sea, sky, haze, falling rain (tasks/water_fast.py, usv_core/interference_air.py) -> spray in the air
    -> water on the glass (usv_core/interference_camera.py) -> meter, light astray in the lens, film: 0-255

A picture is worked out when somebody asks, once per step, and always for the env's time of now. The glass goes on getting wet and dry without
being looked at: the env calls `step` after every step of the spray and `reset` with the weather. Everything is in the frame of the voyage (plot
position + treadmill offset), so the treadmill's jumps are not in the picture. The camera is where the boat carries it, not where Isaac's
sensor last was, and its speed is the boat's plus what the turning adds.

Glare is nothing by itself but light that every stage hands on uncut: the sun and its sparks on the waves are up to thousands of times white, drops
on the glass that bend the way towards them turn white, and only the last stage has an end. The camera: the lens spreads STRAY of all light
over about a tenth of the picture's width, seen only round the sun; the meter closes a little when the sun, its glow or its path are in the picture, down to LEAST,
within about 1.5 s (it follows the pictures that are asked for; after a reset it is where it wants to be).

One sun: `prepare_scene`, called before the env is built, puts Isaac's sun where the painted one stands and gives sun and sky the painted
strength and colour, so that boats, quays and buoys are lit by the same day; under clouds the share of its light that they hide comes from the
whole sky instead: weaker shadows, and at full cover none. There is one Isaac sun for all worlds, so the sun is one draw for
the run, and objects are lit as under the middle of the scenario's clouds, haze and rain; clouds, exposure and colour of the water differ from world to world.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import NamedTuple

import torch

from usv_core.conventions import body_to_world
from usv_core.interference_air import falling
from usv_core.interference_camera import CameraCfg, LensWater, through_spray
from usv_core.weather import span
from usv_lab.tasks.water_fast import FastWater, FastWaterCfg, dark_floor, direct_share, light_of

SUN, SKY = 500.0, 420.0                     # Isaac's units for the painted light: white and grey plates come out as `film` would paint them
STRAY = 0.004                               # share of the light that a dry, clean lens spreads: by eye against photos towards the sun
LEAST, SWIFT = 0.78, 0.5                    # how far the meter closes, and [s] how fast: 95 % of the way in 1.5 s
SKY_LIGHT, FULL, WHITE = 1.0, 0.025, 4.0    # light no sky has; the mean over that in a picture at which the meter is as far closed as it goes; what one spot counts at most
SHUTTER, SEEN = 1 / 300, 0.5                # [s], and how much of a falling drop's faint line outlives a camera's smoothing: by eye, no real clip shows one for sure
DROPS = {"training": 64, "video": 4000}     # falling drops drawn in one picture, at most


class Picture(NamedTuple):
    rgb: torch.Tensor
    light: torch.Tensor
    depth: torch.Tensor
    lost: torch.Tensor
    wet: torch.Tensor
    drops: torch.Tensor


def wanted(cfg) -> bool:
    """Does an env with these settings show its scenario to the boat's camera?"""
    return cfg.scenario is not None and getattr(cfg.scene, "top_cam", None) is not None and cfg.draw_water_envs <= 0


def sun_of(scenario, seed: int) -> tuple[float, float]:
    """(height, degrees to the left of +x) of the sun, one draw for all worlds."""
    u = torch.rand(2, generator=torch.Generator().manual_seed(seed + 30_000_001), dtype=torch.float64).tolist()
    (low, high), (first, last) = span(scenario.sky.sun_height_deg), span(scenario.sky.sun_from_deg)
    return low + (high - low) * u[0], -(first + (last - first) * u[1])


def prepare_scene(cfg) -> None:
    """Isaac's floor, sun, sky and camera for this scenario, in the settings of an env that is not built yet."""
    dark_floor(cfg.scene)
    cfg.scene.top_cam.update_period = 0.0                                        # a picture whenever asked: at 1/30 s Isaac skips every other one after 64 s (float32)
    height, side = sun_of(cfg.scenario, cfg.sea_seed)
    clouds = sum(span(cfg.scenario.sky.clouds_share)) / 2
    sun, sunlight, _, _, ambient = light_of(torch.tensor([height]), torch.tensor([side]), torch.tensor([clouds]))
    air = cfg.scenario.air
    clear = float(direct_share(torch.tensor([height]), *(torch.tensor([sum(span(v)) / 2]) for v in (air.visibility_km, air.rain_mm_h))))
    hidden = clouds + (1 - clouds) * (1 - clear) * 0.6                                           # what clouds take from the sun comes from the whole sky, of what haze takes a part
    around = ambient + hidden * sunlight * sun[:, 2:] / math.pi
    for lamp, light, unit in ((cfg.scene.sun, ((1 - clouds) * clear * sunlight + 1e-3)[0], SUN), (cfg.scene.sky, around[0], SKY)):
        strength = float(light.max())
        lamp.spawn.intensity, lamp.spawn.color = unit * strength, tuple((light / strength).tolist())
    lean, turn = torch.deg2rad(torch.tensor([90.0 - height, side], dtype=torch.float64)) / 2     # it shines along its -Z: lean it, then turn it
    cfg.scene.sun.init_state.rot = tuple(float(v) for v in (-turn.sin() * lean.sin(), turn.cos() * lean.sin(), turn.sin() * lean.cos(),
                                                            turn.cos() * lean.cos()))


def keep(*things) -> list:
    """Spray cloud and glass (or None) as they are now, random numbers too, for `put_back`."""
    return [(x, {k: v.clone() if torch.is_tensor(v) else v for k, v in vars(x).items()}, x._gen.get_state()) for x in things if x is not None]


def put_back(kept: list) -> None:
    for x, was, numbers in kept:
        vars(x).update(was)
        x._gen.set_state(numbers)
        if hasattr(x, "_last_balls"):
            x._last_balls = None


def _plain(v):
    return v.torch if hasattr(v, "torch") else v


def _times(a, b):
    """Quaternions (x, y, z, w): b first, then a."""
    (ax, ay, az, aw), (bx, by, bz, bw) = a.unbind(-1), b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


class BoatView:
    def __init__(self, env):
        s, cam, n, dev, seed = env.cfg.scenario, env.cfg.scene.top_cam, env.num_envs, env.device, env.cfg.sea_seed
        self.env, self.num_envs, self.device = env, n, dev
        self._mount = tuple(torch.tensor(v, dtype=torch.float32, device=dev).expand(n, -1) for v in (cam.offset.pos, cam.offset.rot))
        self.height = cam.offset.pos[2] + env.cfg.hull.com[2]                    # over the water the boat floats on
        self.K = _plain(env.camera.data.intrinsic_matrices)[0].float().cpu()
        height, side = sun_of(s, seed)
        self.water = FastWater(n, FastWaterCfg(sun_height=(height, height), sun_from=(side, side), clouds=span(s.sky.clouds_share)), dev, seed)
        self._rain, self._gen = span(s.air.rain_mm_h), torch.Generator().manual_seed(seed + 40_000_003)
        self.rain = torch.zeros(n, device=dev) if self._rain[1] > 0 else None
        self._sight, self._sight_gen = span(s.air.visibility_km), torch.Generator().manual_seed(seed + 50_000_017)
        self._drop_gen, self._seed, self._most = torch.Generator(device=dev), seed, DROPS[s.boat.camera]
        self.gain, self._metered = torch.ones(n, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
        self.glass = None
        if self.rain is not None or env.spray is not None:
            drops = "tracked" if s.boat.camera == "video" else "noise"
            self.glass = LensWater(n, self.K, (cam.width, cam.height), CameraCfg.weather(drops), dev, seed)
        self._last, self._time, self._redraw = 0.0, None, False
        none = torch.zeros(n, 1, 3, device=dev)
        self._no_spray = SimpleNamespace(pos=none, vel=none, radius=none[..., 0], drop=none[..., 0] + 1e-3, depth=lambda: none[..., 0])
        self.reset()

    @torch.inference_mode()
    def reset(self, ids=None) -> None:
        """These worlds start again (None: all): another day, another rain, a dry glass."""
        ids = torch.arange(self.num_envs, device=self.device) if ids is None else torch.as_tensor(ids, device=self.device)
        self.water.reset(ids)
        if self.rain is not None:
            low, high = self._rain
            self.rain[ids] = (low + (high - low) * torch.rand(len(ids), generator=self._gen)).to(self.device)
            self.water.rain[ids] = self.rain[ids]
        low, high = self._sight
        self.water.sight[ids] = (low + (high - low) * torch.rand(len(ids), generator=self._sight_gen)).to(self.device)
        self._metered[ids] = False
        if self.glass is not None:
            self.glass.reset(ids)
        self._redraw = self._redraw or self._time == self.env.sim_time          # Isaac draws once a step: it has done so, with the boats where they were
        self._time = None                                                       # what was seen is out of date

    @property
    def sight(self) -> torch.Tensor:
        return self.water.sight

    def eye(self):
        """Place, direction (x ahead, z up) and velocity of the camera in the frame of the voyage."""
        s, (place, turn) = self.env.boat_state(), self._mount
        arm = body_to_world(s.quat, place)
        return s.pos + arm, _times(s.quat, turn), s.lin_vel + torch.linalg.cross(s.ang_vel, arm)

    @property
    def _cloud(self):
        return self._no_spray if self.env.spray is None else self.env.spray

    @torch.inference_mode()
    def step(self) -> None:
        """One step of the env has passed, ending now: what landed on the glass, ran off and dried. The env calls it, looked at or not."""
        if self.glass is None:
            return
        env, (pos, quat, vel) = self.env, self.eye()
        wind = self._wind(pos)
        self.glass.step(self._cloud, pos, quat, vel, env.step_dt, wind, self.rain)

    def _wind(self, pos):
        wind, env = self.env.weather.wind, self.env
        return None if wind is None else wind.at(pos[:, None], env.sim_time, self.height)[:, 0]

    def _meter(self, small, dt: float) -> None:
        """The camera's meter: `small` is the light of the picture in large squares."""
        bright = (small.mean(-1) - SKY_LIGHT).clamp(0, WHITE).mean((1, 2))        # what is brighter than any sky: the sun, its glow, its path; no single spot counts for much
        want = 1 - (1 - LEAST) * (bright / FULL).clamp(max=1)
        self.gain = torch.where(self._metered, want + (self.gain - want) * math.exp(-max(dt, 0.0) / SWIFT), want)
        self._metered[:] = True

    @torch.inference_mode()
    def _look(self) -> Picture:
        env = self.env
        if self._time == env.sim_time:
            return self._picture
        env.update_spray(looking=True)                                          # spray and glass up to now
        if self._redraw:
            env.sim.render()
            self._redraw = False
        with env.timer("picture_isaac"):
            out = env.camera.data.output                                        # asking is what draws it
            rgb, depth = _plain(out["rgb"]), _plain(out["distance_to_image_plane"])
        pos, quat, vel = self.eye()
        drops = None
        if self.rain is not None:
            with env.timer("picture_rain"):
                wind = self._wind(pos)
                wind = torch.zeros_like(vel) if wind is None else torch.nn.functional.pad(wind, (0, 3 - wind.shape[-1]))
                self._drop_gen.manual_seed(self._seed + round(1000 * env.sim_time))                  # the same drops if one looks again
                drops = falling(self.rain, wind, vel, quat, self.K, depth, pos[:, 2], SHUTTER, most=self._most, gen=self._drop_gen) * SEEN
        with env.timer("picture_water"):
            things = depth.reshape(rgb.shape[:3])
            light, depth = self.water.light(rgb, depth, pos, quat, self.K, env.sea, env.sim_time, drops)
        none = torch.zeros(light.shape[:3], device=self.device)
        seen, lost, wet = light, none, none
        if self.glass is not None:
            with env.timer("picture_spray_glass"):
                seen, lost, wet = through_spray(light, depth, pos, quat, self.K, self._cloud, vel, glass=self.glass, light=True,
                                                sun=self.water.sun(), sea=depth.reshape(things.shape) < things)
        with env.timer("picture_film"):
            small = self.water.small(light)
            self._meter(small, env.sim_time - self._last)
            self._astray, self._last = _spread(small), env.sim_time
            picture = self.water.develop(seen, self.gain, self._astray, STRAY)
        self._picture, self._time, self._clean = Picture(picture, light, depth, lost, wet, none if drops is None else drops), env.sim_time, None
        return self._picture

    rgb, light, depth, lost, wet, drops = (property(lambda self, name=name: getattr(self._look(), name)) for name in Picture._fields)

    @property
    @torch.inference_mode()
    def clean(self) -> torch.Tensor:
        light = self._look().light
        if self._clean is None:
            self._clean = self.water.develop(light, self.gain, self._astray, STRAY)
        return self._clean

    @property
    @torch.inference_mode()
    def haze(self) -> torch.Tensor:
        far = self._look().depth.reshape(self.num_envs, *self._picture.wet.shape[1:])
        return self.water.hazed(far, self.eye()[0][:, 2], self.K)


def _spread(small: torch.Tensor) -> torch.Tensor:
    """[N, h, w, 3] blurred over a few squares."""
    x, line = small.permute(0, 3, 1, 2), small.new_tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16
    for shape, pad in (((1, 1, 5, 1), (0, 0, 2, 2)), ((1, 1, 1, 5), (2, 2, 0, 0))) * 2:
        x = torch.nn.functional.conv2d(torch.nn.functional.pad(x, pad, mode="replicate"), line.view(shape).expand(3, 1, *shape[2:]), groups=3)
    return x.permute(0, 2, 3, 1)
