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
                    6-7 m/s nose first under the sea. With `planing` the measured lift takes over instead.
Cut-off stern       ("planing" hulls) the flow leaves its edge at any speed, so it gets no momentum back there: the end
                    term of Salvesen, Tuck & Faltinsen.
Planing             `AddedMassCfg(planing=PlaningCfg())`: planing.py. Only for "planing" hulls.
Two hulls           (from a model, hull_mesh.py) each makes its own water and waves; what they do to each other is left out.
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
from .hull import ColumnBuoyancy, HullGeometry
from .model import Composite, HullModel, ModelContext
from .planing import PlaningCfg, PlaningLift


@dataclass
class AddedMassCfg:
    """stations  sections along the hull
    planing   the lift of a fast hull with a cut-off stern (planing.py); None: off"""

    stations: int = 12
    planing: PlaningCfg | None = None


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


def _v_section(half: float, chine: float, depth: float) -> tuple[np.ndarray, np.ndarray]:
    """Outline of a V bottom with upright sides from the keel up to the waterline, `depth` above the keel."""
    z = np.linspace(0, min(depth, chine), 13)
    y = half * z / chine
    if depth > chine:
        side = np.linspace(chine, depth, 13)[1:]
        y, z = np.r_[y, half + 0 * side], np.r_[z, side]
    return y, z - depth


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
        wedge, planing = c.shape == "wedge", c.shape == "planing"
        hulls = getattr(c, "hulls", 1)                                            # side by side: each for itself, all pushing together
        b = (c.chine if planing else c.breadth)(x * L / 2) * np.ones(n) / hulls
        # 3D: share of the strip's water kept at x, p + r x^2, with p and r such that an ellipsoid (b^2 ~ 1 - x^2) gets
        # both its heave and its pitch added mass right. A wedge is a 2D section: all of it.
        heave, pitch = (1.0, 1.0) if wedge else ellipsoid_ratios(L, c.drag_widths[0] / hulls if c.shape == "mesh" else c.beam, T)
        r = (pitch - heave) * 35 / 8
        keep = np.maximum(heave - r / 5 + r * x * x, 0.0)
        m = rho * math.pi / 8 * b**2 * keep * dx * hulls

        # waves, at the frequency the boat heaves with, the water it carries included
        u = np.cos(np.linspace(0, math.pi / 2, 25))                                              # depth / T, keel first
        half = 1 - u if wedge else 1 - u * u
        stiffness, omega, done = rho * c.gravity * geometry.waterplane_area, math.sqrt(c.gravity / T), {}
        if planing:                                                                              # each section its own depth
            tan, rise = math.tan(math.radians(c.deadrise)), c.keel_rise(x * L / 2)
            chine, own = np.maximum(b / 2 * tan, 0.005 * b), np.maximum(T - rise, 0.0)           # flat: a hair
            wet = np.minimum(pile_up(np.full(n, math.radians(c.deadrise))) * own / chine, 1.0)   # as `wet()` has it at rest
        for _ in range(40):
            if planing:
                done = {j: section_coefficients(*_v_section(b[j] / 2, chine[j], own[j]), omega, rho, c.gravity)
                        if wet[j] > 0.02 else (0.0, 0.0) for j in range(n)}
            else:
                for width in set(np.round(b, 9)):
                    done[width] = section_coefficients(width / 2 * half, -u * T, omega, rho, c.gravity)
            slow, waves = (np.array([done[w][i] for w in (range(n) if planing else np.round(b, 9))]) * dx * hulls for i in (0, 1))
            slow = slow * keep
            last, omega = omega, math.sqrt(stiffness / (self.mass + slow.sum()))
            if abs(omega / last - 1) < 1e-4:
                break
        if planing:                                                      # for the whole breadth, as m: `wet()` takes its share
            taper = np.diff(np.r_[slow[0], (slow[1:] + slow[:-1]) / 2, 0.0]) / dx                # nothing ends at the stern
            dry = wet <= 0.02
            slow, waves = (np.where(dry, f, v / np.maximum(wet, 0.02) ** 2) for f, v in ((m, slow), (0.0, waves)))
        lag = np.maximum(m - slow, 0.0) / (np.where(waves > 0, waves, 1.0) if planing else waves)  # [s]
        self.heave_period, self.wave_number = 2 * math.pi / omega, omega * omega / c.gravity
        deadrise = np.arctan((2 if wedge else 1) * T / b)                                        # at the keel
        ends = np.r_[0.0, (slow[1:] + slow[:-1]) / 2, 0.0]
        if c.shape == "mesh":                                                                    # a stern cut off, wholly or partly
            ends[0] = slow[0] * min(float(c.breadth(-L / 2)) / hulls / max(b[0], 1e-9), 1.0) ** 2
        self.full = 0.5 if wedge else 2 / 3                                                      # section area / (b T)
        self._k = {"x": x * L / 2 - c.com[0], "m": m, "slow": slow, "dslow": np.diff(ends) / dx,
                   "waves": waves * (1 + (omega * lag) ** 2), "lag": lag, "lift": rho * c.gravity * b * dx * hulls,
                   "gamma": pile_up(deadrise), "plate": rho / 2 * b * dx * hulls,
                   "deck": T + c.freeboard + np.asarray(c.bow_rise(torch.as_tensor(x * L / 2))) * np.ones(n)}
        self._k["point"] = np.stack([self._k["x"], 0 * x, 0 * x - self.full * T - c.com[2]], -1)  # where the water is asked
        self._keel = -T * (1 - self.full)                                                        # the keel below that point
        self.planing = None if self.cfg.planing is None else PlaningLift(geometry, self.cfg.planing, self._k["x"], dx)
        if planing:
            mean = np.where(own > chine, own - chine / 2, own / 2)                               # depth, on average, at rest
            self._k["point"][:, 2] = rise - T + own - mean - c.com[2]
            slope = (c.draft + c.freeboard) * np.gradient(1 - b / c.beam, dx)                    # of the keel, in the bow
            self._k |= {"dslow": taper, "deck": self._k["deck"] - rise, "keel": mean - own, "chine_height": chine, "rise": rise,
                        "gamma": pile_up(np.full(n, math.radians(c.deadrise))), "rest": np.maximum(own, 0.1 * T),
                        "wide": b / c.beam, "slope": np.minimum(slope, 1.0)}
        if self.planing is not None:
            found = [m for m in model.models.values() if type(m) is ColumnBuoyancy] if type(model) is Composite else []
            if len(found) != 1:
                raise ValueError("planing changes the buoyancy, so AddedMass must wrap a Composite with one ColumnBuoyancy")
            self._lifts = next(name for name, m in model.models.items() if m is found[0])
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
        if self.geo.cfg.shape == "planing":
            s = h / k["chine_height"]
            p = (k["gamma"] * s).clamp(max=1.0)
            return p * p, 2 * p * (p < 1) * k["gamma"] / k["chine_height"], s.clamp(max=1.0)
        s = h / self.geo.cfg.draft
        p = (k["gamma"] * s).clamp(max=1.0)                                      # water piled up at the sides
        s = s.clamp(max=1.0)
        if self.geo.cfg.shape == "wedge":
            c, dc, still = p, torch.ones_like(p), s
        else:                                                                    # half breadth 1 - (1 - h/T)^2
            c, dc, still = p * (2 - p), 2 - 2 * p, s * (2 - s)
        return c * c, 2 * c * dc * (p < 1) * k["gamma"] / self.geo.cfg.draft, still

    def wrench(self, state: BodyState, ctx: ModelContext) -> Wrench:
        dt, k = ctx.dt, self._constants(state.device, state.pos.dtype)
        if self.planing is None:
            w = self.model.wrench(state, ctx)
        else:
            parts = {name: m.wrench(state, ctx) for name, m in self.model.models.items()}
            w = sum(parts.values(), Wrench.zeros(state.num_envs, state.device, state.pos.dtype))
        R, x = quat_to_matrix(state.quat), k["x"]                                                # [N, 3, 3] body to world
        pitch_axis, up = R[..., 1], R[..., 2]                                                    # [N, 3] the hull's vertical
        point = state.pos[:, None, :] + k["point"] @ R.transpose(-1, -2)                         # [N, S, 3]
        if ctx.sea is None:
            flow = flow_rate = torch.zeros_like(point)
            eta = felt = flow[..., 0]
        else:
            eta, felt, flow, flow_rate = ctx.sea.motion(point, ctx.t)
        flow_rate = (flow_rate @ up[..., None])[..., 0]                                          # [N, S] along `up`
        deep = (eta - point[..., 2]) / up[:, 2:3].clamp_min(0.2) - k.get("keel", self._keel)      # along the hull's axis
        line, deep = deep, deep.clamp_min(0.0)
        h = torch.minimum(deep, k["deck"])
        share, growth, breadth = self.wet(h, k)
        if self.geo.cfg.shape == "planing":                              # a trimmed V may get wet to the chines within one section
            step = self.geo.cfg.length / x.numel()
            along_keel = torch.gradient(line, spacing=step, dim=1)[0]
            d = (along_keel.abs() * step / 2).clamp_min(1e-3 * self.geo.cfg.beam)
            growth = (self.wet((h + d).clamp_min(0.0), k)[0] - self.wet((h - d).clamp_min(0.0), k)[0]) / (2 * d)

        # the hull's speed through the water at each section, in its own axes: ahead U, to port, up v [N, S]
        (p, q), through = (state.ang_vel[:, None, :] @ R)[:, 0, :2, None].unbind(1), (state.lin_vel[:, None, :] - flow) @ R
        ahead, aside, v = through[..., 0], through[..., 1], through[..., 2] - q * x
        U = ahead.clamp(-self.fastest, self.fastest)
        m = k["m"] * share
        fast, left = 0.0, 1.0                                                                    # planing's share; buoyancy left
        if self.planing is not None:
            fast = self.planing.share(ahead, deep - h)
            bottom = v - ahead * k["slope"]                                                      # the bow's keel is not level
            extra, left = self.planing(fast, k, h, ahead, bottom, p, dt, parts[self._lifts], R)
            w, U = w + extra, U + fast * (ahead - U)
        rate = k["m"] * growth * (-v).clamp_min(0.0) + k["plate"] * (h >= k["deck"]) * v.abs()   # slam: entering only
        slam = 0.0
        if self.planing is not None:                                     # only what is not the hull's steady passage
            grows = ahead * (along_keel + k["slope"]) - v
            steep = fast * k["m"] * growth * grows.clamp_min(0.0) * (bottom < 0)
            rate, slam = (1 - fast) * rate + steep, steep * (bottom - v)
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
        passing, fade = share * (shed * v - U * (k["m"] - k["slow"]) * along), k["lift"] * breadth * (felt - eta)
        if self.geo.cfg.shape == "planing":                                      # the taper is that of the hull at rest
            passing = (h / k["rest"]).clamp(max=1.0) * shed * v - share * U * (k["m"] - k["slow"]) * along
        if self.planing is not None:
            passing, wave, fade = (1 - fast) * passing, (1 - fast) * wave, left * fade
        known = (-m * (q * ahead + q * U - p * aside - flow_rate) - rate * v - slam - wave * (h > 0)
                 + passing + fade * h / deep.clamp_min(1e-6))                    # deck under: only its own height's worth

        force = (w.force * up).sum(-1) - self.mass * self.geo.cfg.gravity * up[:, 2] + known.sum(-1)
        torque = (w.torque * pitch_axis).sum(-1) - (x * known).sum(-1)
        a11, a12, a22 = self.mass + heavy.sum(-1), -(heavy * x).sum(-1), self.inertia + (heavy * x * x).sum(-1)
        det = a11 * a22 - a12 * a12
        acc, turn = (a22 * force - a12 * torque) / det, (a11 * torque - a12 * force) / det
        f = known - heavy * (acc[:, None] - x * turn[:, None])                                   # [N, S]
        return Wrench(w.force + f.sum(-1, keepdim=True) * up, w.torque - (x * f).sum(-1, keepdim=True) * pitch_axis)
