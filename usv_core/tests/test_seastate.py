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
