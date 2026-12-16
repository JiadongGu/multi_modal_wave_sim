"""Sea-state presets: WMO heights, NATO periods, ranges for curricula, Froude scaling, steepness checks."""

import math

import pytest
import torch

from usv_core import SEA_STATES, SeaCfg, SineWaveField, check_steepness, code_of, sea_state, steepness


@pytest.mark.parametrize("code", [2, 3, 4, 5, 6, 7, 8])
def test_drawn_heights_and_periods_stay_inside_each_sea_state(code):
    sea = SineWaveField(sea_state(code), 2000, seed=code)
    row = SEA_STATES[code]
    hs, tp = sea.waves.hs, sea.waves.tp
    assert hs.min() >= row.hs[0] - 1e-6 and hs.max() <= row.hs[1] + 1e-6
    assert tp.min() >= row.tp[0] - 1e-6 and tp.max() <= row.tp[1] + 1e-6
    assert torch.allclose(sea.waves.significant_height(), hs, rtol=1e-4)    # the drawn waves really have that Hs
    assert (code_of(hs) == code).float().mean() > 0.99                        # and label back to the same code


def test_table_values_match_the_sources():
    assert SEA_STATES[5].hs == (2.5, 4.0) and SEA_STATES[5].tp == (8.3, 15.5) and SEA_STATES[5].tp_most_probable == 9.7
    assert SEA_STATES[6].hs == (4.0, 6.0) and SEA_STATES[6].tp_most_probable == 12.4
    assert [SEA_STATES[c].hs[1] for c in range(1, 9)] == [0.1, 0.5, 1.25, 2.5, 4.0, 6.0, 9.0, 14.0]


def test_most_probable_period_and_own_period():
    cfg = sea_state(5, period="most_probable")
    assert cfg.tp == (9.7, 9.7)
    assert sea_state(4, period=(7.0, 9.0)).tp == (7.0, 9.0)


def test_a_span_of_sea_states_for_curricula():
    cfg = sea_state((3, 6))
    assert cfg.hs == (0.5, 6.0) and cfg.tp == (5.0, 16.2)
    hs = SineWaveField(cfg, 4000, seed=1).waves.hs
    codes = set(code_of(hs).tolist())
    assert codes == {3, 4, 5, 6}
    with pytest.raises(ValueError):
        sea_state((6, 3))
    with pytest.raises(ValueError):
        sea_state(10)


def test_code_boundaries():
    assert code_of([0.0, 0.05, 0.1, 0.49, 0.5, 1.25, 2.49, 2.5, 3.99, 4.0, 13.9, 14.0, 30.0]).tolist() == \
        [0, 1, 2, 2, 3, 4, 4, 5, 5, 6, 8, 9, 9]


def test_froude_scaling_keeps_the_steepness():
    full = SineWaveField(sea_state(5), 200, seed=7)
    model = SineWaveField(sea_state(5, scale=16.0), 200, seed=7)
    assert torch.allclose(model.waves.hs, full.waves.hs / 16.0, rtol=1e-5)
    assert torch.allclose(model.waves.tp, full.waves.tp / 4.0, rtol=1e-5)
    a, b = steepness(full), steepness(model)
    assert torch.allclose(a["spectral_steepness"], b["spectral_steepness"], rtol=1e-4)
    assert torch.allclose(a["max_ka"], b["max_ka"], rtol=1e-3)                # same wave shapes, smaller


def test_flat_and_ripple_codes():
    calm = SineWaveField(sea_state(0), 10, seed=0)
    assert calm.waves.hs.max() <= 1e-5
    assert code_of(SineWaveField(sea_state(1), 500, seed=0).waves.hs).max() <= 1


def test_steepness_warning():
    for code in range(2, 10):                                                  # no preset is steep enough to warn
        with warnings_caught() as caught:
            assert check_steepness(SineWaveField(sea_state(code), 2000, seed=code)) == 0.0
        assert not caught
    corner = SeaCfg(hs=(14.0, 14.0), tp=(14.2, 14.2))                           # sea state 8's steepest corner
    assert steepness(SineWaveField(corner, 1, seed=0))["spectral_steepness"].item() < 1 / 15
    steep = SineWaveField(SeaCfg(hs=(6.0, 6.0), tp=(4.0, 4.0)), 50, seed=0)    # 6 m waves every 4 s: far too steep
    with pytest.warns(UserWarning):
        assert check_steepness(steep) > 0.9


class warnings_caught:
    def __enter__(self):
        import warnings
        self._cm = warnings.catch_warnings(record=True)
        self.log = self._cm.__enter__()
        warnings.simplefilter("always")
        return self.log

    def __exit__(self, *exc):
        return self._cm.__exit__(*exc)


def _eckv_sea(u10, fetch):
    """(Hs, Tp) of the extension's ECKV spectrum (asv_wave_sim's) for a wind and fetch; None if it can't be imported."""
    import importlib.util
    import math
    import sys
    from pathlib import Path
    ext = Path(__file__).resolve().parents[2] / "exts" / "mmws.wave_sim"
    if importlib.util.find_spec("numpy") is None or not ext.exists():
        return None
    sys.path.insert(0, str(ext))
    try:
        import numpy as np
        from mmws.wave_sim.spectra.eckv import Eckv
    except Exception:
        return None
    finally:
        sys.path.remove(str(ext))
    x = 9.81 * fetch / u10**2
    oc = 0.84 * math.tanh((x / 2.2e4) ** 0.4) ** -0.75                   # Elfouhaily et al. 1997, eq. 37
    w = np.linspace(0.05, 30.0, 200_000)
    s = Eckv(u10=u10, omega_c=oc, fetch=fetch).energy(w)
    return 4.0 * math.sqrt(np.trapezoid(s, w)), 2.0 * math.pi / w[np.argmax(s)]


def test_wind_sea_periods_match_eckv_for_the_same_height():
    """A "wind" sea state's period for a given Hs is what ECKV gives for a wind and fetch producing that Hs."""
    import math
    import pytest
    from usv_core.seastate import WIND_STEEPNESS
    checked = 0
    for fetch in (2e3, 10e3, 25e3, 100e3):
        for u10 in (5.0, 8.0, 11.0, 14.0, 18.0, 22.0):
            got = _eckv_sea(u10, fetch)
            if got is None:
                pytest.skip("extension spectra (numpy) not importable")
            hs, tp = got
            lo = math.sqrt(2 * math.pi * hs / (9.81 * WIND_STEEPNESS[1]))       # steepest -> shortest period
            hi = math.sqrt(2 * math.pi * hs / (9.81 * WIND_STEEPNESS[0]))
            assert 0.93 * lo <= tp <= 1.07 * hi, (u10, fetch, hs, tp, lo, hi)
            checked += 1
    assert checked == 24


def test_wind_sea_state_4_is_short_chop_not_swell():
    import math
    import torch
    from usv_core import SineWaveField, sea_state
    from usv_core.seastate import steepness
    wind = SineWaveField(sea_state(4, period="wind"), 256, seed=0)
    swell = SineWaveField(sea_state(4), 256, seed=0)
    w, s = wind.sea_state(), swell.sea_state()
    assert bool((w["hs"] >= 1.25).all() and (w["hs"] <= 2.5).all())
    assert 3.5 < float(w["tp"].min()) and float(w["tp"].max()) < 7.5          # ECKV: 4.4-6.3 s for these heights
    assert float(s["tp"].mean()) > 9.0                                         # the open-ocean table: swell
    st = steepness(wind)["spectral_steepness"]
    assert bool((st > 1 / 31).all() and (st < 1 / 18.5).all())
    shortest = 2 * math.pi * 9.81 / (wind.waves.omega.amax(-1) ** 2)          # [m] shortest component
    assert float(shortest.median()) < 3.0                                      # chop a 6 m hull feels
    assert wind.waves.omega.shape[-1] == 48
