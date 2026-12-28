"""The weather of a scenario (scenario.py), for many worlds at once: the wind with its gusts, the sea it raises, the current.

    weather = Weather(scenario, num_worlds, device=dev)
    weather.sea                                        # waves.py: what every other sea is to the rest of the simulator
    weather.wind.at(points, t)                         # [N, M, 3] m/s at points [N, M, 3]; weather.wind is None without wind
    weather.resample(ids)                              # new weather for these worlds

Effects, not a weather model: one formula each.

Sea      `fetch_sea`: the waves a steady wind raises over `fetch` of open water. JONSWAP growth, g Hs / U^2 = 1.6e-3 X^0.5 and
         fp U / g = 3.5 X^-0.33 with X = g fetch / U^2 (Hasselmann et al. 1973, eq. 2.4.7 as 4 sqrt(energy) and 2.4.3). It stops growing
         at X = 2.2e4, where both lines meet a full-grown sea (Hs = 0.24 U^2 / g). `wind_speed` is the same law backwards.
Height   the wind slows down towards the water: U(z) = U10 ln(z / Z0) / ln(10 / Z0), with Z0 = 0.2 mm, the usual class for open water
         (Davenport's roughness classes). At 0.54 m, the middle of our boat's side, that is 0.73 of U10.
Gusts    eight sines per world, 30 to 600 m long, one drawn in each eighth of that span (evenly in the logarithm), of equal strength
         and up to 30 degrees off the wind. They stand still in air that moves with U10 (Taylor's frozen turbulence), so a gust
         passes bow and stern in turn. The same sines, with other phases, swing the wind sideways, 0.75 as much. No up and down.
         `gust_share` is the standard deviation along the wind over U10, the same at every height.
Angles   as in the scenario: clockwise from the way the boat points at the start, which is +x (y is to the left).
"""

from __future__ import annotations

import math

import torch

from .spectrum import SeaCfg
from .waves import DriftingSea, FlatWater, SineWaveField

GRAVITY = 9.81
FULL_GROWN = 2.2e4                                                      # [-] fetch g / U^2 beyond which a sea grows no more
Z0 = 2e-4                                                               # [m] roughness of open water
LOWEST = 0.1                                                            # [m] the profile is not used closer to the water
GUSTS, GUST_LENGTHS, GUST_ANGLE, SIDEWAYS = 8, (30.0, 600.0), math.radians(30), 0.75


def fetch_sea(wind: torch.Tensor, fetch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(significant height [m], peak period [s]) of the sea that a wind of `wind` m/s at 10 m raises over `fetch` metres."""
    x = (GRAVITY * fetch / wind**2).clamp(max=FULL_GROWN)
    return 1.6e-3 * x**0.5 * wind**2 / GRAVITY, wind / (3.5 * GRAVITY) * x**0.33


def wind_speed(hs: torch.Tensor, tp: torch.Tensor) -> torch.Tensor:
    """Wind at 10 m [m/s] that raises a fetch-limited sea of height hs [m] and peak period tp [s]."""
    return ((GRAVITY * hs / 1.6e-3) ** 0.66 / (3.5 * GRAVITY * tp)) ** (1.0 / 0.32)


def period_of(hs: torch.Tensor, wind: torch.Tensor) -> torch.Tensor:
    """Peak period [s] at which a wind of `wind` m/s has raised its sea to hs [m]: the same law, without the fetch."""
    return (GRAVITY * hs / 1.6e-3) ** 0.66 / (3.5 * GRAVITY * wind**0.32)


def profile(z: torch.Tensor) -> torch.Tensor:
    """Wind at z metres over the water / wind at 10 m."""
    return torch.log(z.clamp_min(LOWEST) / Z0) / math.log(10.0 / Z0)


def span(value) -> tuple[float, float]:
    """A setting as (low, high)."""
    return tuple(value) if isinstance(value, tuple) else (value, value)


class Wind:
    """Wind and gusts of a scenario in each world. speed, share [N]; toward [N, 2]: unit vector along the mean wind."""

    def __init__(self, scenario, num_worlds: int = 1, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32,
                 seed: int | None = None) -> None:
        self.cfg, self.num_worlds, self.device, self.dtype = scenario.wind, num_worlds, torch.device(device), dtype
        seed = scenario.run.seed if seed is None else seed
        self._gen = torch.Generator(device=self.device).manual_seed(seed + 20_000_003)      # its own numbers: the sea's stay as they are
        kw = {"device": self.device, "dtype": dtype}
        self.speed, self.share, self.from_deg = (torch.zeros(num_worlds, **kw) for _ in range(3))
        self.toward = torch.zeros(num_worlds, 2, **kw)
        self._k = torch.zeros(num_worlds, GUSTS, 2, **kw)                                   # [rad/m]
        self._phase = torch.zeros(num_worlds, GUSTS, 2, device=self.device, dtype=torch.float64)      # along, across
        self.resample()

    def _draw(self, value, n):
        lo, hi = span(value)
        return lo + (hi - lo) * torch.rand(n, generator=self._gen, device=self.device, dtype=self.dtype)

    def resample(self, ids: torch.Tensor | None = None) -> None:
        """New wind and gusts for these worlds (None: all)."""
        ids = torch.arange(self.num_worlds, device=self.device) if ids is None else torch.as_tensor(ids, device=self.device)
        n = ids.numel()
        if n == 0:
            return
        kw = {"generator": self._gen, "device": self.device, "dtype": self.dtype}
        self.speed[ids], self.share[ids] = self._draw(self.cfg.speed_ms, n), self._draw(self.cfg.gust_share, n)
        self.from_deg[ids] = self._draw(self.cfg.from_deg, n)
        toward = towards(self.from_deg[ids] + 180.0)
        self.toward[ids] = toward
        lo, hi = (math.log(v) for v in GUST_LENGTHS)
        length = torch.exp(lo + (hi - lo) * (torch.arange(GUSTS, device=self.device) + torch.rand(n, GUSTS, **kw)) / GUSTS)
        off = GUST_ANGLE * (2 * torch.rand(n, GUSTS, **kw) - 1)
        left = torch.stack([-toward[:, 1], toward[:, 0]], -1)
        self._k[ids] = (2 * math.pi / length)[..., None] * (torch.cos(off)[..., None] * toward[:, None] + torch.sin(off)[..., None] * left[:, None])
        self._phase[ids] = 2 * math.pi * torch.rand(n, GUSTS, 2, **kw).double()
        self._prepare()

    def _prepare(self) -> None:
        """What `at` needs every time and only a new wind changes: it is asked four times a step."""
        self._rate = ((self._k.double() * self.toward[:, None]).sum(-1) * self.speed[:, None])[..., None]                  # [N, K, 1] rad/s
        self._kt = self._k.transpose(1, 2)
        self._swing = (self.share * self.speed * math.sqrt(2.0 / GUSTS))[:, None, None]
        self._x, self._y = self.toward[:, None, 0], self.toward[:, None, 1]
        self._factor = {}                                                                                                   # wind at a height / at 10 m

    def at(self, points: torch.Tensor, t, height: float | None = None) -> torch.Tensor:
        """[N, M, 3] wind [m/s] at points [N, M, 3] at time t (a number or [N]). height: metres over the water there, instead of
        the points' own z over the mean water level: for something that floats up and down with it."""
        points = points.to(self.dtype)
        if height is None:
            mean = self.speed[:, None] * profile(points[..., 2])
        else:
            if height not in self._factor:
                self._factor[height] = self.speed[:, None] * profile(torch.tensor(height, device=self.device, dtype=self.dtype))
            mean = self._factor[height]
        t = t.double()[:, None, None] if torch.is_tensor(t) and t.dim() == 1 else t
        carried = torch.remainder(self._phase - self._rate * t, 2 * math.pi).to(self.dtype)                 # double: t may be hours
        swing = torch.sin((points[..., :2] @ self._kt)[..., None] + carried[:, None]).sum(2) * self._swing               # [N, M, 2]
        along, across = mean + swing[..., 0], SIDEWAYS * swing[..., 1]
        return torch.stack([along * self._x - across * self._y, along * self._y + across * self._x, torch.zeros_like(along)], -1)


def towards(deg: torch.Tensor) -> torch.Tensor:
    """[N, 2] unit vector of an angle in degrees, clockwise from +x."""
    a = torch.deg2rad(deg)
    return torch.stack([torch.cos(a), -torch.sin(a)], -1)


class Weather:
    """Wind, sea and current of a scenario, world by world. wind is None when the scenario has none, and then nothing here changes a sea
    that was asked for by hand: the same numbers as SineWaveField(SeaCfg(...)) with the same seed."""

    def __init__(self, scenario, num_worlds: int = 1, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32,
                 seed: int | None = None) -> None:
        s, seed = scenario, scenario.run.seed if seed is None else seed
        self.scenario, self.num_worlds, self.device, self.dtype = s, num_worlds, torch.device(device), dtype
        self._gen = torch.Generator(device=self.device).manual_seed(seed + 10_000_019)
        self.wind = Wind(s, num_worlds, device, dtype, seed) if span(s.wind.speed_ms)[1] > 0 else None
        waves = self.wind is not None if s.sea.height_m == "from_wind" else span(s.sea.height_m)[1] > 0
        moving = span(s.water.current_ms)[1] > 0
        kw = {"device": self.device, "dtype": dtype}
        every = torch.arange(num_worlds, device=self.device)
        if moving:
            self.sea = DriftingSea(self._sea_cfg(every), num_worlds, seed=seed, current=self._current(num_worlds), **kw)
        elif waves:
            self.sea = SineWaveField(self._sea_cfg(every), num_worlds, seed=seed, **kw)
        else:
            self.sea = FlatWater(num_worlds, **kw)

    def _draw(self, value, n):
        lo, hi = span(value)
        return lo + (hi - lo) * torch.rand(n, generator=self._gen, device=self.device, dtype=self.dtype)

    def _current(self, n):
        return self._draw(self.scenario.water.current_ms, n)[:, None] * towards(self._draw(self.scenario.water.current_to_deg, n))

    def _sea_cfg(self, ids) -> SeaCfg:
        """The seas of these worlds as a SeaCfg whose "ranges" are one value per world."""
        c, n = self.scenario.sea, ids.numel()
        calm = torch.full((n,), 0.5, device=self.device, dtype=self.dtype)                  # [m/s] so that no wind means mm of waves
        wind = calm if self.wind is None else self.wind.speed[ids].clamp_min(0.5)
        if c.height_m == "from_wind":
            hs, tp = fetch_sea(wind, 1000.0 * self._draw(c.fetch_km, n))
            if self.wind is None:
                hs = torch.full_like(hs, 1e-6)
        else:
            hs = self._draw(c.height_m, n).clamp_min(1e-6)
            tp = period_of(hs, wind) if c.period_s == "from_wind" else self._draw(c.period_s, n)
        tp = torch.where(hs > 1e-3, tp, tp.clamp_min(1.0))                                  # flat water stays flat: no slope from tiny ripples
        if c.from_deg != "with_wind":
            source = self._draw(c.from_deg, n)
        elif self.wind is not None:
            source = self.wind.from_deg[ids]
        else:
            source = self._draw(self.scenario.wind.from_deg, n)
        heading = torch.deg2rad(180.0 - source)                                             # to where, anticlockwise from +x
        kind = dict(spread_s=(20.0, 20.0)) if c.swell else dict(num_waves=48, band_hi=5.0)  # long and even, or short and choppy (seastate.py)
        return SeaCfg(hs=(hs, hs), tp=(tp, tp), heading=(heading, heading), **kind)

    def resample(self, ids: torch.Tensor | None = None) -> None:
        """New weather for these worlds (None: all)."""
        ids = torch.arange(self.num_worlds, device=self.device) if ids is None else torch.as_tensor(ids, device=self.device)
        if ids.numel() == 0:
            return
        if self.wind is not None:
            self.wind.resample(ids)
        if isinstance(self.sea, FlatWater):
            return
        if isinstance(self.sea, DriftingSea):
            self.sea.current[ids] = self._current(ids.numel())
        self.sea.cfg = self._sea_cfg(ids)
        self.sea.resample(ids)
