"""The non-finite guard (usv_lab/tasks/guard.py): one bad world is cleaned and counted, the rest untouched.

    PYTHONPATH=usv_core python3 -m pytest usv_lab/tests/test_guard.py -q
"""

import importlib.util
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location("guard", Path(__file__).resolve().parents[1] / "usv_lab" / "tasks" / "guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_one_bad_world_is_cleaned_and_flagged():
    rew = torch.tensor([1.0, float("nan"), -2.0, float("inf")])
    obs = {"policy": torch.ones(4, 3), "critic": torch.ones(4, 5)}
    obs["policy"][2, 1] = float("nan")
    obs["critic"][3, 0] = float("-inf")
    before = obs["policy"].clone()
    obs, rew, bad_r, bad_o = guard.sanitize_step(obs, rew, reward_fill=-100.0)
    assert rew.tolist() == [1.0, -100.0, -2.0, -100.0]
    assert bad_r.tolist() == [False, True, False, True] and bad_o.tolist() == [False, False, True, True]
    assert bool(torch.isfinite(obs["policy"]).all()) and bool(torch.isfinite(obs["critic"]).all())
    assert torch.equal(obs["policy"][[0, 1, 3]], before[[0, 1, 3]])       # good values untouched


def test_all_finite_is_a_no_op():
    rew, obs = torch.tensor([0.5, -0.5]), torch.randn(2, 7)
    o2, r2, bad_r, bad_o = guard.sanitize_step(obs.clone(), rew.clone())
    assert torch.equal(o2, obs) and torch.equal(r2, rew) and not bool(bad_r.any() | bad_o.any())


def test_huge_finite_values_count_as_bad():
    """A diverging world hands out huge but finite numbers before NaN; the observation scaler would square them."""
    obs = {"policy": torch.tensor([[1.0, 2.0], [3e20, 0.0]]), "critic": torch.ones(2, 3)}
    rew = torch.tensor([0.5, -2e7])
    obs, rew, bad_r, bad_o = guard.sanitize_step(obs, rew, reward_fill=-100.0)
    assert bad_r.tolist() == [False, True] and bad_o.tolist() == [False, True]
    assert rew.tolist() == [0.5, -100.0] and obs["policy"][1].tolist() == [0.0, 0.0]
