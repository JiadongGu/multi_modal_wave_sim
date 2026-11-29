"""Seas named by sea state: WMO sea-state codes turned into SeaCfg presets.

    sea_state(5)              Hs drawn within sea state 5, wave periods typical of it
    sea_state((3, 6))         anything from sea state 3 to 6 (for curricula)
    sea_state(5, scale=8)     the same sea Froude-scaled for a model 8 times smaller
    code_of(hs)               which sea state a significant wave height falls in
    steepness(sea)            how steep the drawn sea is; check_steepness warns where linear theory gets doubtful

Sources
-------
Significant wave height ranges: WMO sea-state code (code table 3700), in metres.
Modal (peak) wave periods: NATO sea state numeral table for the open ocean North Atlantic, as reproduced in
US Naval Academy EN400, Chapter 8 "Seakeeping", Table 8.1 (from Bales' North Atlantic hindcast work). That table
gives each sea state a range of modal periods and a most probable one; its heights are in feet and agree
with the WMO metric ranges to rounding. Codes 0-1 have no period in the table (see SEA_STATES notes), and code 9
has no upper height (capped here at 20 m, an assumption).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch

from .spectrum import GRAVITY, SeaCfg


@dataclass(frozen=True)
class SeaStateRow:
    code: int
    name: str
    hs: tuple[float, float]              # significant wave height range [m] (WMO)
    tp: tuple[float, float]              # modal period range [s] (NATO table)
    tp_most_probable: float              # [s] (NATO table)
    note: str = ""


SEA_STATES: dict[int, SeaStateRow] = {r.code: r for r in [
    SeaStateRow(0, "calm (glassy)", (0.0, 0.0), (5.0, 5.0), 5.0, "no waves; period is a placeholder"),
    SeaStateRow(1, "calm (rippled)", (0.0, 0.1), (3.3, 12.8), 7.5, "period not in the table; sea state 2's used"),
    SeaStateRow(2, "smooth (wavelets)", (0.1, 0.5), (3.3, 12.8), 7.5),
    SeaStateRow(3, "slight", (0.5, 1.25), (5.0, 14.8), 7.5),
    SeaStateRow(4, "moderate", (1.25, 2.5), (6.1, 15.2), 8.8),
    SeaStateRow(5, "rough", (2.5, 4.0), (8.3, 15.5), 9.7),
    SeaStateRow(6, "very rough", (4.0, 6.0), (9.8, 16.2), 12.4),
    SeaStateRow(7, "high", (6.0, 9.0), (11.8, 18.5), 15.0),
    SeaStateRow(8, "very high", (9.0, 14.0), (14.2, 18.6), 16.4),
    SeaStateRow(9, "phenomenal", (14.0, 20.0), (15.7, 23.7), 20.0, "no upper height in WMO; 20 m assumed"),
]}


def sea_state(code, period: str | tuple[float, float] = "range", heading=(-math.pi, math.pi), spread_s=(5.0, 5.0),
              gamma: float = 3.3, scale: float = 1.0, num_waves: int = 32) -> SeaCfg:
    """A SeaCfg for a sea state (int) or a span of them ((lo, hi)).

    period: "range" draws the modal period across the table's range, "most_probable" pins it to the table's
    most probable value, or give (lo, hi) seconds yourself. scale: Froude scaling for a model `scale` times
    smaller than full size (heights / scale, periods / sqrt(scale)); 1 = full scale.
    """
    lo, hi = (code, code) if isinstance(code, int) else tuple(code)
    for c in (lo, hi):
        if c not in SEA_STATES:
            raise ValueError(f"sea state codes run 0..9, got {c}")
    if lo > hi:
        raise ValueError("give the lower sea state first")
    a, b = SEA_STATES[lo], SEA_STATES[hi]
    hs = (a.hs[0], b.hs[1])
    if period == "range":
        tp = (min(a.tp[0], b.tp[0]), max(a.tp[1], b.tp[1]))
    elif period == "most_probable":
        tp = (a.tp_most_probable, b.tp_most_probable)
    else:
        tp = tuple(float(x) for x in period)
    if scale <= 0:
        raise ValueError("scale must be positive")
    hs = (max(hs[0] / scale, 1e-6), max(hs[1] / scale, 1e-6))        # code 0: an effectively flat sea
    tp = (tp[0] / math.sqrt(scale), tp[1] / math.sqrt(scale))
    return SeaCfg(hs=hs, tp=tp, heading=tuple(heading), spread_s=tuple(spread_s), gamma=gamma, num_waves=num_waves)


def code_of(hs) -> torch.Tensor:
    """WMO sea-state code for significant wave heights [m] (a lower bound belongs to the higher state: 2.5 m is 5)."""
    hs = torch.as_tensor(hs, dtype=torch.float32)
    edges = torch.tensor([SEA_STATES[c].hs[0] for c in range(2, 10)])          # 0.1, 0.5, 1.25, 2.5, 4, 6, 9, 14
    code = 1 + torch.bucketize(hs, edges, right=True)
    return torch.where(hs <= 0.0, torch.zeros_like(code), code)


def steepness(sea) -> dict[str, torch.Tensor]:
    """How steep a SineWaveField's sea is, per world:
        spectral_steepness   2 pi Hs / (g Tp^2): the sea's overall steepness (unchanged by Froude scaling)
        rms_slope            root-mean-square surface slope, sqrt(sum (k a)^2 / 2)
        max_ka               the steepest single component (small: steepness is shared across components)"""
    w = sea.waves
    ka = w.k * w.amp
    return {"spectral_steepness": 2.0 * math.pi * w.hs / (GRAVITY * w.tp.clamp_min(1e-6) ** 2),
            "rms_slope": torch.sqrt((ka * ka).sum(-1) / 2.0),
            "max_ka": ka.amax(-1)}


def check_steepness(sea, limit: float = 1.0 / 15.0) -> float:
    """Fraction of worlds whose spectral steepness exceeds `limit`, warning if any.

    The sea is linear wave theory: no breaking, less accurate for steep seas. 1/15 is this code's default rule of
    thumb for a very steep wind sea, not a value taken from a standard; change it if a source says otherwise.
    Every preset's extreme corner (highest Hs with the shortest period) stays below it, so a warning means a
    hand-made sea. Breaking still happens in real rough seas (sea state 6 and up) below this limit."""
    frac = float((steepness(sea)["spectral_steepness"] > limit).float().mean())
    if frac > 0:
        warnings.warn(f"{100 * frac:.1f}% of seas are steeper than 2 pi Hs / (g Tp^2) = {limit:.3f}: beyond what "
                      "linear waves describe well (no breaking is modelled)", stacklevel=2)
    return frac
