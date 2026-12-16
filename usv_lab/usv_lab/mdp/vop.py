"""Safe-speed maps (VOP-Nav, arXiv 2607.15036) in the corridor: the exact labels from usv_core.safe_speed as a policy
input and as the paper's velocity-obstacle reward (Eq. 12-15). Study C, 10 Dec 2026.

Settings: env.cfg.vop (VopCfg, tasks/corridor_cfg.py). The map is the bow-relative grid (frame "body") of
`directions` headings x `speeds` speeds: a cell is safe when sailing that velocity, with the hull's acceleration limit,
keeps `margin` m off every wall, obstacle and traffic hull (traffic holding course) for `horizon` s. Wave-aware maps
grow every shape by `wave_k * sqrt(Hs)` m (Hs: this world's significant wave height): the typical push of wind chop
over ~5 s on this hull (tools/analysis/drift_wind.py, 10 Dec: mean drift after 5 s ~1.9 sqrt(Hs)).
The map costs ~440 ms for 2,048 worlds on the lab GPU, so it is rebuilt every `period` s for every world; between
rebuilds the policy sees the last one (like a sensor at 2 Hz), and a world reset in between sees a neutral map
(every speed allowed) until the next rebuild.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..tasks.usv_manager_env import UsvManagerEnv


def _sea_hs(env) -> torch.Tensor:
    waves = getattr(env.sea, "waves", None)
    if waves is None or not hasattr(waves, "hs"):
        return torch.zeros(env.num_envs, device=env.device)
    return waves.hs.to(env.device).float()


def vop_labels(env: "UsvManagerEnv") -> dict:
    """{lo, hi, angles} [N, D] of each world's current map (lo/hi nan where no speed is safe), rebuilt as above."""
    from usv_core import SafeSpeedCfg, safe_speeds
    c = env.cfg.vop
    n, dev = env.num_envs, env.device
    cache = getattr(env, "_vop", None)
    step = int(env.common_step_counter)
    period = max(1, int(round(c.period / env.step_dt)))
    if cache is None:
        g = env.geo.cfg
        lab = SafeSpeedCfg(directions=c.directions, speeds=c.speeds, v_max=c.v_max, horizon=c.horizon, margin=c.margin,
                           accel=c.accel, frame="body", ego_radius=0.5 * math.hypot(g.length, g.beam))
        nan = torch.full((n, c.directions), float("nan"), device=dev)
        cache = env._vop = {"cfg": lab, "lo": nan.clone(), "hi": nan.clone(), "angles": torch.zeros(n, c.directions, device=dev),
                            "built": -10**9, "dirty": torch.ones(n, dtype=torch.bool, device=dev), "seen": -1}
    if cache["seen"] == step:
        return cache
    cache["seen"] = step
    if step - cache["built"] >= period:
        rows = torch.arange(n, device=dev)
        cache["built"] = step
    else:
        # A world reset since the last rebuild gets a neutral map (every speed allowed: no penalty, no false alarm)
        # until the next scheduled one, at most `period` later. Rebuilding those few worlds at once on every step cost
        # far more than their share: paired Study C trainings fell from ~5 to ~2 it/s (11 Dec).
        d = cache["dirty"]
        if bool(d.any()):
            cache["lo"][d], cache["hi"][d] = 0.0, c.v_max
        rows = torch.zeros(0, dtype=torch.long, device=dev)
    if rows.numel():
        s = env.boat_state()
        q = s.quat[rows]
        yaw = torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
        margin = c.wave_k * _sea_hs(env)[rows].clamp_min(0).sqrt() if c.wave_k > 0 else None
        ss = safe_speeds(cache["cfg"], s.pos[rows, :2], s.lin_vel[rows, :2], yaw, objects=env.objects,
                         traffic=env.traffic, rows=rows, margin=margin)
        cache["lo"][rows], cache["hi"][rows], cache["angles"][rows] = ss.lo.float(), ss.hi.float(), ss.angles.float()
        cache["dirty"][rows] = False
    return cache


def vop_mark_reset(env: "UsvManagerEnv", ids: torch.Tensor) -> None:
    """Worlds just reset: they see a neutral map until the next scheduled rebuild (called by mdp.place_corridor)."""
    cache = getattr(env, "_vop", None)
    if cache is not None:
        cache["dirty"][ids] = True


def vop_map(env: "UsvManagerEnv") -> torch.Tensor:
    """[N, 2D] the map as the policy sees it: (lowest, highest) safe speed / v_max per bow-relative direction;
    -1 for both where no speed is safe."""
    cache = vop_labels(env)
    v = env.cfg.vop.v_max
    lo, hi = cache["lo"], cache["hi"]
    none = torch.isnan(lo)
    return torch.cat([torch.where(none, -torch.ones_like(lo), lo / v), torch.where(none, -torch.ones_like(hi), hi / v)], -1)


def vop_reward(env: "UsvManagerEnv") -> torch.Tensor:
    """[N] the paper's velocity-obstacle reward: 0 while the boat's speed is inside the safe range for its direction of
    travel (from the k = 5 nearest map directions), otherwise minus how far outside it [m/s]; nothing safe nearby:
    minus max(speed, 1). Negative; weight it in the reward config."""
    from usv_core.safe_speed import SafeSpeeds, vo_penalty
    cache = vop_labels(env)
    ss = SafeSpeeds(contact=None, reachable=None, safe=None, lo=cache["lo"], hi=cache["hi"], angles=cache["angles"],
                    speeds=None)
    return vo_penalty(ss, env.boat_state().lin_vel[:, :2].float())
