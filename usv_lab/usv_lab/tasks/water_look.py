"""How rough and how foamy to draw a sea: the wind that raised it, then two ocean-optics fits. Nothing uses this yet.

    roughness, foam_accel = water_look(sea.waves)        # [N] material roughness, [N] foam threshold [g]

1. Wind from (Hs, Tp), assuming a fetch-limited sea: JONSWAP growth, g Hs / U^2 = 1.6e-3 X^0.5 and fp U / g =
   3.5 X^-0.33, X = g fetch / U^2 (Hasselmann et al. 1973, eq. 2.4.7 as 4 sqrt(energy) and 2.4.3), solved for U.
   Why not the fully developed sea (U from Hs alone)? Our wind seas are steeper (Hs / wavelength 1/30 to 1/19) than a
   fully developed one (~1/39, from memory), and they take that steepness from the ECKV spectrum. Asked which wind makes such seas
   (fetch 5-100 km, U 5-22 m/s), ECKV agrees with this inversion to within 30 %; the other gives 0.3-1 of the wind.
   A long swell comes out as little wind: smooth and free of foam.
2. Slope variance from wind: Cox & Munk 1954, 3.16e-3 U + (3e-3 + 1.92e-3 U), measured at 1-14 m/s (quoted in
   arXiv 2210.05456, eq. 12); held at 14 above. The drawn waves already carry part of it; the material gets the rest, and
   never less than the calm-air 3e-3. Roughness = (slope variance)^(1/4): Beckmann alpha = sqrt(variance) and
   UsdPreviewSurface alpha = roughness^2 (both from memory; how closely the renderer follows them is not checked).
3. Foam cover from wind: Monahan & O'Muircheartaigh 1980, 3.84e-6 U^3.41 (quoted in Albert et al. 2016, Atmos. Chem.
   Phys. 16, 13725, eq. 3, which puts most of its data below 12 m/s and the last 10 % below 17 m/s). Our sea state 4 is
   mostly windier than that, so its foam is an extrapolation.
   The threshold is the downward acceleration that this share of the surface exceeds. The surface is close to Gaussian,
   and in deep water (omega^2 = g k) its acceleration in g has the same variance as its slope.
   This is the share breaking at one instant. water_kernel also keeps old foam while it fades and whitens over a span
   above the threshold, so what it draws covers a different share: measure that before connecting the two.
"""

from __future__ import annotations

import torch

GRAVITY = 9.81
CALM_SLOPE_VARIANCE = 3e-3
COX_MUNK_MAX_WIND = 14.0


def wind_speed(hs: torch.Tensor, tp: torch.Tensor) -> torch.Tensor:
    """Wind at 10 m [m/s] that raises a fetch-limited sea of height hs [m] and peak period tp [s]."""
    return ((GRAVITY * hs / 1.6e-3) ** 0.66 / (3.5 * GRAVITY * tp)) ** (1.0 / 0.32)


def slope_variance(wind: torch.Tensor) -> torch.Tensor:
    """Total (upwind + crosswind) slope variance of a clean sea surface, Cox & Munk."""
    return CALM_SLOPE_VARIANCE + 5.08e-3 * wind.clamp(max=COX_MUNK_MAX_WIND)


def whitecap_cover(wind: torch.Tensor) -> torch.Tensor:
    """Share of the surface under whitecaps (0-1), Monahan & O'Muircheartaigh. Passes 1 near 39 m/s."""
    return 3.84e-6 * wind ** 3.41


def water_look(waves) -> tuple[torch.Tensor, torch.Tensor]:
    """(roughness [N], foam threshold [N] in g) for N seas. waves: usv_core WaveComponents."""
    wind = wind_speed(waves.hs, waves.tp)
    drawn = ((waves.amp * waves.k) ** 2).sum(-1) / 2.0                       # slope variance our waves already carry
    roughness = (slope_variance(wind) - drawn).clamp_min(CALM_SLOPE_VARIANCE) ** 0.25
    cover = whitecap_cover(wind).clamp(1e-12, 0.5)                           # finite threshold, never below 0 g
    return roughness, -torch.special.ndtri(cover) * drawn.sqrt()
