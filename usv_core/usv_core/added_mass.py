"""The water a hull carries with it: added mass, the waves it makes, and the slam when it drops into the sea.

Buoyancy and drag alone let a boat bounce as if the water around it weighed nothing. This model wraps the others and
adds, by strip theory along the hull (Salvesen, Tuck & Faltinsen 1970; slams as von Karman 1929), per section:

    -D/Dt (m v)      m the water moving with the section, v the section's speed through the water along the hull's own
                     vertical. Written out: -m dv/dt, the slam +m'(h) v^2 while the section enters, and U d(m v)/dx at
                     forward speed U
    -damping x v     the energy the hull sends off as waves
    -rho g b fade    the pressure of a wave fades with depth, and the buoyancy columns use the surface height alone; taken
                     at the section's mean depth, as is v (its area over its breadth, the usual strip-theory choice)

    m      high-frequency added mass rho pi/8 b^2 of a section of breadth b, less water at the ends than strip theory says
           (3D): matched to Lamb's exact heave and pitch added mass of the ellipsoid with the hull's length, beam and draft
    m(h)   grows with the wetted breadth while a section enters; water piles up at the sides, `pile_up`
    waves  `section_coefficients`: Frank's 2D pulsating sources at the hull's own heave frequency. At that frequency both
           added mass and damping are theirs; away from it the force follows v with one time lag per section, which keeps
           the high-frequency added mass right for slams.

Choices
-------
Leaving the water   no slam term: it would suck the hull down.
Buoyancy            use ColumnBuoyancy(slanted=True) with it: a bow pushed under must come back up.
No box drag         damping.py's heave and pitch drag imitates the same water, so switch it off with
                    `without_heave_pitch`. Nothing quadratic replaces it: the heave damping measured on Wigley hulls is
                    the same at 25 and 50 mm (Journee 1992, TU Delft report 909, tables 2-III and 2-IV).
Deck under water    the terms above are for a hull that cuts the surface. Below it: the waves it makes fade as
                    e^(-2 k d), d the depth of the deck (amplitude falls as e^(-k d)); the sharp deck edges drag like a plate,
                    1/2 rho b v^2 (Cd 1, as damping.py); and the flow leaves those edges, so the narrowing stern does
                    not get the momentum back that the widening bow gave the water (slender wings, R. T. Jones 1946).
                    Without this a boat that buried its bow was held under and turned on its nose.
Acceleration        forces that need it are solved, not lagged: (M + A) a = everything else, then the wrench is what makes
                    an engine that only knows M accelerate by a. Gravity goes into the solve and is taken out again.
                    Stable when the water weighs more than the boat.
At speed            U in U d(m v)/dx stops growing at Froude 0.4 (3.1 m/s for the 6.1 m boat), the fastest it was
                    checked at. Strip theory is for slow ships: left to grow, the term tips a boat that surfs at
                    6-7 m/s nose first under the sea.
Left out            added mass in surge, sway, roll and yaw, and full diffraction.

It remembers the lagged wave force, so call it once per physics step, and reset() boats that restart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from .conventions import BodyState, Wrench, quat_to_matrix
from .damping import DampingCfg, derived_coefficients
from .hull import HullGeometry
from .model import HullModel, ModelContext


@dataclass
class AddedMassCfg:
    """stations  sections along the hull"""

    stations: int = 12


def without_heave_pitch(geometry: HullGeometry, cfg: DampingCfg) -> DampingCfg:
    """The same drag without its heave and pitch parts: AddedMass has its own."""
    lin, quad = derived_coefficients(geometry, cfg)
    off = lambda c: tuple(0.0 if i in (2, 4) else v for i, v in enumerate(c))
    return replace(cfg, linear=off(lin), quadratic=off(quad))


def pile_up(deadrise: np.ndarray) -> np.ndarray:
    """How much wider the wet part of an entering wedge is than still water would make it. From the slamming coefficient
    k2 tan(b) = 1.585 b^2 - 6.856 b + 7.764 of Wen et al. (arXiv 2201.00959, CFD, 15-45 deg), which is pi times its
    square. pi/2 for a flat bottom (Wagner), 1 from 47 deg up. `deadrise` in radians."""
    return np.sqrt(np.maximum(1.585 * deadrise**2 - 6.856 * deadrise + 7.764, math.pi) / math.pi)


def ellipsoid_ratios(length: float, beam: float, draft: float) -> tuple[float, float]:
    """(heave, pitch) added mass of an ellipsoid over strip theory's, half under water, high frequency: Lamb,
    Hydrodynamics, art. 114-115."""
    a, b, c = length / 2, beam / 2, draft
    lam = a * a * np.exp(np.arange(-45, 45, 0.02))                              # Lamb's integrals over 0 < lambda < inf
    root = np.sqrt((a * a + lam) * (b * b + lam) * (c * c + lam))
    alpha, gamma = (float((a * b * c * lam * 0.02 / ((p * p + lam) * root)).sum()) for p in (a, c))
    heave = gamma / (2 - gamma) * c / b
    pitch = (a * a - c * c) ** 2 * (gamma - alpha) / (2 * (a * a - c * c) + (a * a + c * c) * (alpha - gamma)) * c / (b * a * a)
    return heave, pitch


def section_coefficients(y: np.ndarray, z: np.ndarray, omega: float, density: float, gravity: float) -> tuple[float, float]:
    """(added mass [kg/m], damping [N s/m^2]) of a 2D section heaving at `omega` in deep water.

    Half section from the keel (0, -T) to the waterline (b/2, 0). Pulsating sources on straight panels that meet the
    free-surface condition (Frank 1967, NSRDC report 2375), one control point per panel."""
    nu = omega * omega / gravity
    pts = np.r_[-y[::-1] + 1j * z[::-1], y[1:] + 1j * z[1:]]
    a, b = pts[:-1], pts[1:]
    ds = np.abs(b - a)
    t = (b - a) / ds
    n = -1j * t                                                                 # out of the hull, into the water
    mid = (a + b) / 2

    def panel(a, t):                                                            # ln r summed over a panel, its gradient
        q = (mid[:, None] - a) / t
        r1, r2 = np.abs(q), np.abs(q - ds)
        turn = np.arctan2(q.imag, q.real - ds) - np.arctan2(q.imag, q.real)
        return q.real * np.log(r1) - (q.real - ds) * np.log(r2) - ds + q.imag * turn, (np.log(r1 / r2) + 1j * turn) * t

    pot, grad = panel(a, t)
    np.fill_diagonal(pot, ds * (np.log(ds / 2) - 1))
    np.fill_diagonal(grad, math.pi * n)
    image, image_grad = panel(np.conj(b), (np.conj(a) - np.conj(b)) / ds)
    pot, normal = (pot - image).astype(complex), ((grad - image_grad) * np.conj(n)[:, None]).real.astype(complex)
    for side in (-0.5 / math.sqrt(3), 0.5 / math.sqrt(3)):                      # the waves, by two Gauss points a panel
        d = mid[:, None] - np.conj(mid + side * ds * t)
        w = -d.imag + 1j * d.real                                               # PV int e^(-k w) / (k - nu) dk = f
        x = -nu * w
        e1, term = -np.euler_gamma - np.log(x), np.ones_like(x)                 # exponential integral E1(x), |x| < 15
        for k in range(1, 70):
            term = -term * x / k
            e1 = e1 - term / k
        f = np.exp(x) * (e1 - 1j * math.pi * np.where(d.real >= 0, 1, -1))
        df, wave = -1 / w - nu * f, np.exp(x)
        pot += ds / 2 * (-2 * f.real - 2j * math.pi * wave.real)
        dx = -2 * (1j * df).real - 2j * math.pi * (-1j * nu * wave).real
        dy = 2 * df.real - 2j * math.pi * (nu * wave).real
        normal += ds / 2 * (dx * n.real[:, None] + dy * n.imag[:, None])
    phi = np.einsum("ij,j->i", pot, np.linalg.solve(normal, n.imag.astype(complex)))
    force = -density * (phi * n.imag * ds).sum()
    return float(force.real), float(omega * force.imag)


class AddedMass(HullModel):
    """`model` (buoyancy, drag, thrust, ...) with the water's inertia, wave making and slams added. See the module text.

    mass, pitch_inertia   what the engine integrates with, if not the geometry's own."""

    def __init__(self, geometry: HullGeometry, model: HullModel, cfg: AddedMassCfg | None = None,
                 mass: float | None = None, pitch_inertia: float | None = None):
        c, self.cfg = geometry.cfg, cfg or AddedMassCfg()
        if c.shape == "box":
            raise ValueError("AddedMass needs a hull whose bottom rises to the sides: a flat bottom hits the water all at once")
        self.geo, self.model = geometry, model
        self.fastest = 0.4 * math.sqrt(c.gravity * c.length)
        self.mass = geometry.mass if mass is None else mass
        self.inertia = geometry.inertia()[1] if pitch_inertia is None else pitch_inertia
        n, L, T, rho = self.cfg.stations, c.length, c.draft, c.density
        edges = np.linspace(-1, 1, n + 1)
        x, dx = (edges[1:] + edges[:-1]) / 2, L / n
        wedge = c.shape == "wedge"
        b = c.breadth(x * L / 2) * np.ones(n)
        # 3D: share of the strip's water kept at x, p + r x^2, with p and r such that an ellipsoid (b^2 ~ 1 - x^2) gets
        # both its heave and its pitch added mass right. A wedge is a 2D section: all of it.
        heave, pitch = (1.0, 1.0) if wedge else ellipsoid_ratios(L, c.beam, T)
        r = (pitch - heave) * 35 / 8
        keep = np.maximum(heave - r / 5 + r * x * x, 0.0)
        m = rho * math.pi / 8 * b**2 * keep * dx

        # waves, at the frequency the boat heaves with, the water it carries included
        u = np.cos(np.linspace(0, math.pi / 2, 25))                                              # depth / T, keel first
        half = 1 - u if wedge else 1 - u * u
        stiffness, omega, done = rho * c.gravity * geometry.waterplane_area, math.sqrt(c.gravity / T), {}
        for _ in range(40):
            for width in set(np.round(b, 9)):
                done[width] = section_coefficients(width / 2 * half, -u * T, omega, rho, c.gravity)
            slow, waves = (np.array([done[w][i] for w in np.round(b, 9)]) * dx for i in (0, 1))
            slow = slow * keep
            last, omega = omega, math.sqrt(stiffness / (self.mass + slow.sum()))
            if abs(omega / last - 1) < 1e-4:
                break
        lag = np.maximum(m - slow, 0.0) / waves                                                  # [s]
        self.heave_period, self.wave_number = 2 * math.pi / omega, omega * omega / c.gravity
        deadrise = np.arctan((2 if wedge else 1) * T / b)                                        # at the keel
        ends = np.r_[0.0, (slow[1:] + slow[:-1]) / 2, 0.0]
        self.full = 0.5 if wedge else 2 / 3                                                      # section area / (b T)
        self._k = {"x": x * L / 2 - c.com[0], "m": m, "slow": slow, "dslow": np.diff(ends) / dx,
                   "waves": waves * (1 + (omega * lag) ** 2), "lag": lag, "lift": rho * c.gravity * b * dx,
                   "gamma": pile_up(deadrise), "plate": rho / 2 * b * dx,
                   "deck": T + c.freeboard + np.asarray(c.bow_rise(torch.as_tensor(x * L / 2))) * np.ones(n)}
        self._k["point"] = np.stack([self._k["x"], 0 * x, 0 * x - self.full * T - c.com[2]], -1)  # where the water is asked
        self._keel = -T * (1 - self.full)                                                        # the keel below that point
        self._cache: dict = {}
        self._waves_now: torch.Tensor | None = None                                              # [N, S] lagged wave force

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.model.reset(env_ids)
        if self._waves_now is not None:
            self._waves_now = self._waves_now.clone()                                            # may be an inference tensor
            self._waves_now[slice(None) if env_ids is None else env_ids] = 0.0

    def parts(self, state: BodyState, ctx: ModelContext) -> dict[str, Wrench]:
        """The wrapped models' own contributions (Composite.parts); leaves the memory alone."""
        return self.model.parts(state, ctx)

    def _constants(self, dev, dtype) -> dict:
        if (dev, dtype) not in self._cache:
            self._cache[(dev, dtype)] = {k: torch.as_tensor(v, dtype=dtype, device=dev) for k, v in self._k.items()}
        return self._cache[(dev, dtype)]

    def wet(self, h: torch.Tensor, k: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For each section under water to height h above the keel: (share of its added mass, how fast that grows with h,
        share of its breadth in still water)."""
        s = h / self.geo.cfg.draft
        p = (k["gamma"] * s).clamp(max=1.0)                                      # water piled up at the sides
        s = s.clamp(max=1.0)
        if self.geo.cfg.shape == "wedge":
            c, dc, still = p, torch.ones_like(p), s
        else:                                                                    # half breadth 1 - (1 - h/T)^2
            c, dc, still = p * (2 - p), 2 - 2 * p, s * (2 - s)
        return c * c, 2 * c * dc * (p < 1) * k["gamma"] / self.geo.cfg.draft, still

    def wrench(self, state: BodyState, ctx: ModelContext) -> Wrench:
        dt, k, w = ctx.dt, self._constants(state.device, state.pos.dtype), self.model.wrench(state, ctx)
        R, x = quat_to_matrix(state.quat), k["x"]                                                # [N, 3, 3] body to world
        pitch_axis, up = R[..., 1], R[..., 2]                                                    # [N, 3] the hull's vertical
        point = state.pos[:, None, :] + k["point"] @ R.transpose(-1, -2)                         # [N, S, 3]
        if ctx.sea is None:
            flow = flow_rate = torch.zeros_like(point)
            eta = felt = flow[..., 0]
        else:
            eta, felt, flow, flow_rate = ctx.sea.motion(point, ctx.t)
        flow_rate = (flow_rate @ up[..., None])[..., 0]                                          # [N, S] along `up`
        deep = ((eta - point[..., 2]) / up[:, 2:3].clamp_min(0.2) - self._keel).clamp_min(0.0)    # along the hull's axis
        h = torch.minimum(deep, k["deck"])
        share, growth, breadth = self.wet(h, k)

        # the hull's speed through the water at each section, in its own axes: ahead U, to port, up v [N, S]
        (p, q), through = (state.ang_vel[:, None, :] @ R)[:, 0, :2, None].unbind(1), (state.lin_vel[:, None, :] - flow) @ R
        ahead, aside, v = through[..., 0], through[..., 1], through[..., 2] - q * x
        U = ahead.clamp(-self.fastest, self.fastest)
        m = k["m"] * share
        rate = k["m"] * growth * (-v).clamp_min(0.0) + k["plate"] * (h >= k["deck"]) * v.abs()   # slam: entering only
        over = deep - h                                                                          # water above the deck
        wave = k["waves"] * share * v * torch.exp(-2 * self.wave_number * over)                  # follows v after `lag`
        if dt > 0:
            old = self._waves_now
            old = torch.zeros_like(v) if old is None or old.shape != v.shape else old.to(v)
            wave = old + (wave - old) * -torch.expm1(-dt / k["lag"].clamp_min(1e-9))
            self._waves_now = wave
        # force on each section = known - heavy (a - x dq/dt): the slam uses the speed at the end of the step, so
        # it can stop a section but never throw it back
        heavy = m + rate * dt
        along = torch.gradient(v, spacing=self.geo.cfg.length / x.numel(), dim=1)[0]             # dv/dx
        shed = U * k["dslow"]
        shed = torch.where((over > 0) & (shed > 0), 0.0, shed)                                   # see "Deck under water"
        known = (-m * (q * ahead + q * U - p * aside - flow_rate) - rate * v - wave * (h > 0)
                 + share * (shed * v - U * (k["m"] - k["slow"]) * along) + k["lift"] * breadth * (felt - eta)
                 * h / deep.clamp_min(1e-6))                                     # deck under: only its own height's worth

        force = (w.force * up).sum(-1) - self.mass * self.geo.cfg.gravity * up[:, 2] + known.sum(-1)
        torque = (w.torque * pitch_axis).sum(-1) - (x * known).sum(-1)
        a11, a12, a22 = self.mass + heavy.sum(-1), -(heavy * x).sum(-1), self.inertia + (heavy * x * x).sum(-1)
        det = a11 * a22 - a12 * a12
        acc, turn = (a22 * force - a12 * torque) / det, (a11 * torque - a12 * force) / det
        f = known - heavy * (acc[:, None] - x * turn[:, None])                                   # [N, S]
        return Wrench(w.force + f.sum(-1, keepdim=True) * up, w.torque - (x * f).sum(-1, keepdim=True) * pitch_axis)
