"""How rough and how foamy should the drawn sea be? Our wind seas against two ocean-optics fits (19 Dec; FIDELITY_PLAN.md).

    PYTHONPATH=usv_core python3 tools/analysis/water_optics.py

Slope variance: Cox & Munk 1954 (sun-glitter photographs), total 0.003 + 0.00512 U, measured for U 1-14 m/s (held at 14
above). What our waves do not resolve has to come from the material: Beckmann alpha = sqrt(slope variance), and
UsdPreviewSurface roughness = sqrt(alpha). Whitecap cover: Monahan & O'Muircheartaigh 1980, 3.84e-6 U^3.41.
Both fits are quoted from memory: check them against the papers before citing. Wind is inferred from each sea's Hs and
Tp two ways (fully developed sea: light wind; JONSWAP short fetch: strong wind), so every answer is a range.
"""
import math, torch
from usv_core import sea_state, SineWaveField
G = 9.81
def wind_jonswap(hs, tp):
    """U10 from (Hs, Tp), JONSWAP fetch growth: gHs/U^2 = 1.6e-3 X^0.5 and fp U/g = 3.5 X^-0.33, solved for U."""
    return ((1 / tp / G) * (G * hs / 1.6e-3) ** 0.66 / 3.5) ** (1 / 0.32)
for ss in (2, 3, 4, 5):
    f = SineWaveField(sea_state(ss, period="wind"), 512, seed=1)
    w = f.waves
    om = w.omega
    k = om ** 2 / G
    mss = (w.amp ** 2 * k ** 2 / 2).sum(-1)
    m4 = (w.amp ** 2 * om ** 4 / 2).sum(-1)
    m = lambda x: float(x.mean())
    out = []
    for name, U in (("long fetch", (w.hs * G / 0.21).sqrt()), ("short fetch", wind_jonswap(w.hs, w.tp))):
        cm = 0.003 + 0.00512 * U.clamp(max=14.0)            # Cox & Munk measured 1-14 m/s: not extrapolated
        rough = (cm - mss).clamp_min(0).sqrt().sqrt()
        W = 100 * 3.84e-6 * U ** 3.41
        out.append(f"{name} U10 {m(U):4.1f} m/s: Cox-Munk {m(cm):.3f}, roughness {m(rough):.2f}, whitecaps {m(W):.2f} %")
    P = lambda g: 100 * 0.5 * torch.erfc(g * G / m4.sqrt() / math.sqrt(2))
    print(f"SS{ss} Hs {m(w.hs):.2f} m Tp {m(w.tp):.1f} s | our waves' slope variance {m(mss):.4f} | foam ours {m(P(0.45)):.2f} % | " + " | ".join(out))
print(f"our glossy material: roughness 0.06 -> slope variance {0.06 ** 4:.1e} (calm air, U = 0, is already 3e-3)")
