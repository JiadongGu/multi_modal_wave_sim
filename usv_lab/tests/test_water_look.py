"""Roughness and foam threshold from a sea, checked against our own wave field. No Isaac Sim needed.

    PYTHONPATH=usv_core python3 -m pytest usv_lab/tests/test_water_look.py
"""

import importlib.util
from pathlib import Path

import pytest
import torch

from usv_core import FlatWater, SeaCfg, SineWaveField, sea_state

_spec = importlib.util.spec_from_file_location(
    "water_look", Path(__file__).resolve().parents[1] / "usv_lab" / "tasks" / "water_look.py")
look = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(look)                  # by path: the tasks package itself imports Isaac Lab


def foam_share(sea, threshold, points=150, times=25, dt=0.005):
    """[N] share of (point, time) samples where the surface accelerates downward faster than threshold [g], from
    heights alone: the second difference in time of the sea's own height()."""
    g = torch.Generator().manual_seed(0)
    hits = torch.zeros(sea.num_envs, dtype=torch.float64)
    for t in torch.rand(times, generator=g).mul(3600.0).tolist():
        xy = (torch.rand(sea.num_envs, points, 2, generator=g, dtype=torch.float64) - 0.5) * 2000.0
        up = (sea.height(xy, t + dt) - 2.0 * sea.height(xy, t) + sea.height(xy, t - dt)) / dt ** 2
        hits += (-up / 9.81 > threshold[:, None]).double().mean(-1)
    return hits / times


@pytest.mark.parametrize("code", [2, 3, 4])
def test_sampled_foam_matches_the_whitecap_fit(code):
    sea = SineWaveField(sea_state(code, period="wind"), 128, dtype=torch.float64, seed=code)
    _, threshold = look.water_look(sea.waves)
    wind = look.wind_speed(sea.waves.hs, sea.waves.tp)
    fit = float((3.84e-6 * wind.clamp(max=17.0) ** 3.41).mean())                 # the fit's data end near 17 m/s
    got = float(foam_share(sea, threshold).mean())
    print(f"SS{code}: wind {float(wind.mean()):.1f} m/s, foam sampled {100 * got:.2f} %, fit {100 * fit:.2f} %")
    assert abs(got / fit - 1.0) < 0.25


def test_roughness_never_falls_with_sea_state_and_stays_in_range():
    # the same seed draws the same steepness for world i at every sea state, so worlds compare one to one
    rough = [look.water_look(SineWaveField(sea_state(c, period="wind"), 512, seed=1).waves)[0] for c in (2, 3, 4, 5)]
    print("roughness SS2-5:", [round(float(r.mean()), 3) for r in rough])
    for r in rough:
        assert float(r.min()) >= 0.05 and float(r.max()) <= 0.6
    for lower, higher in zip(rough, rough[1:]):
        assert bool((higher >= lower - 1e-4).all())


def test_wind_is_the_one_the_jonswap_growth_curves_were_given():
    wind, fetch = torch.tensor([5.0, 10.0, 20.0]), torch.tensor([5e3, 20e3, 80e3])
    x = 9.81 * fetch / wind ** 2
    hs, tp = 1.6e-3 * x ** 0.5 * wind ** 2 / 9.81, wind / (9.81 * 3.5 * x ** -0.33)
    assert torch.allclose(look.wind_speed(hs, tp), wind, rtol=1e-3)


def test_swell_and_flat_water_get_no_foam_and_storms_stay_finite():
    for cfg in (SeaCfg(hs=(0.3, 0.3), tp=(12.0, 12.0)), sea_state(0), sea_state(9, period="wind")):
        rough, threshold = look.water_look(SineWaveField(cfg, 16, seed=0).waves)
        assert bool(torch.isfinite(rough).all() and torch.isfinite(threshold).all() and (threshold >= 0).all())
        assert 0.05 <= float(rough.min()) and float(rough.max()) <= 0.6
    swell = SineWaveField(SeaCfg(hs=(0.3, 0.3), tp=(12.0, 12.0)), 16, dtype=torch.float64, seed=0)
    assert float(foam_share(swell, look.water_look(swell.waves)[1]).max()) == 0.0


def test_foam_cover_for_the_lidar_grows_then_holds_and_is_zero_on_flat_water():
    cover = [float(look.foam_cover(s.hs, s.tp).mean()) for s in
             (SineWaveField(sea_state(c, period="wind"), 256, seed=1).waves for c in (2, 3, 4, 5))]
    print("foam cover SS2-5 [%]:", [round(100 * c, 2) for c in cover])
    assert 0.0 < cover[0] < cover[1] < cover[2] <= cover[3] <= 0.061
    flat = FlatWater(4).sea_state()
    assert look.foam_cover(flat["hs"], flat["tp"]).tolist() == [0.0] * 4
