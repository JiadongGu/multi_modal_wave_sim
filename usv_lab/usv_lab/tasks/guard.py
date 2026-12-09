"""A guard against non-finite numbers leaving the environment (plain torch; no Isaac imports, so it is Mac-testable).

One world whose physics blows up (NaN or inf in its state) gives a NaN reward and NaN observations on that step; PPO
mixes every world into one batch, so a single NaN turns every network weight into NaN within an update (corridor PPO
seed 1 and GPPH seed 2, 7-8 Dec). The world itself is ended and reset by the not_finite termination; this replaces
what it hands out on that step with finite values and counts how often it happens.
"""

from __future__ import annotations

import torch


# Values beyond this count as bad too: a world whose physics is diverging hands out huge but finite numbers first, and the
# running observation scaler squares them (float32 overflows past ~1.8e19), turning every weight into NaN. Nothing real
# in these tasks comes near 1e6 (corridor PPO, 8 Dec: every world NaN at once after ~18.7k steps).
LIMIT = 1.0e6


def _clean(t: torch.Tensor, fill: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(t with non-finite or |x| > LIMIT entries replaced by `fill`, [N] rows that had any)."""
    bad = ~torch.isfinite(t) | (t.abs() > LIMIT)
    rows = bad.reshape(bad.shape[0], -1).any(-1) if t.dim() > 1 else bad
    return torch.where(bad, torch.full_like(t, fill), t), rows


def sanitize_step(obs, reward: torch.Tensor, reward_fill: float = 0.0, obs_fill: float = 0.0):
    """Clean one step's outputs in place where possible. obs: a tensor or a (nested) dict of tensors [N, ...].
    Returns (obs, reward, bad_reward_rows [N] bool, bad_obs_rows [N] bool)."""
    reward, bad_r = _clean(reward, reward_fill)
    bad_o = torch.zeros_like(bad_r)

    def walk(x):
        nonlocal bad_o
        if isinstance(x, torch.Tensor):
            y, rows = _clean(x, obs_fill)
            bad_o = bad_o | rows
            return y
        if isinstance(x, dict):
            for k in list(x.keys()):
                x[k] = walk(x[k])
            return x
        return x

    obs = walk(obs)
    return obs, reward, bad_r, bad_o
