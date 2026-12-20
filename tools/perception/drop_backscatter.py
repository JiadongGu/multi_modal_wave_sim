"""Lidar ratio of water drops at 905 nm: light a drop takes out of a beam / light it throws straight back, per sr (LidarCfg.drop_ratio).

    python3 tools/perception/drop_backscatter.py          # numpy only, half a minute

Mie theory for a sphere (the usual series: logarithmic derivative by downward recurrence), averaged over drops of 25 % spread in size,
straight back and a few thousandths of a radian beside it: the receiver sits beside the laser, and on the narrow bright spot straight
back small drops and large ones differ most. Check: for cloud drops the published value is 18.75 sr (median diameter 5-50 um, as in
O'Connor et al. 2004); this gives 17.5-20. Real drops over 1 mm wobble and are not spheres, which can only widen that spot.
"""

import numpy as np

WAVE, INDEX = 0.905e-6, complex(1.327, 5.6e-7)           # [m], refractive index of water there
BESIDE = np.array([0, 1, 3, 5, 10]) * 1e-3               # [rad] away from straight back


def coefficients(x):
    """a_n, b_n of a sphere of size parameter x = pi d / WAVE."""
    last, mx = int(x + 4.05 * x ** (1 / 3) + 10), INDEX * x
    deep = int(max(last, abs(mx)) + 60)
    D = np.zeros(deep + 1, complex)
    for n in range(deep, 0, -1):
        D[n - 1] = n / mx - 1 / (D[n] + n / mx)
    psi0, psi1, chi0, chi1 = np.cos(x), np.sin(x), -np.sin(x), np.cos(x)
    a, b = np.zeros(last, complex), np.zeros(last, complex)
    for n in range(1, last + 1):
        psi, chi = (2 * n - 1) / x * psi1 - psi0, (2 * n - 1) / x * chi1 - chi0
        xi, xi1 = complex(psi, -chi), complex(psi1, -chi1)
        p, q = D[n] / INDEX + n / x, D[n] * INDEX + n / x
        a[n - 1], b[n - 1] = (p * psi - psi1) / (p * xi - xi1), (q * psi - psi1) / (q * xi - xi1)
        psi0, psi1, chi0, chi1 = psi1, psi, chi1, chi
    return a, b


def scattered(a, b, beside):
    """Intensity (|S1|^2 + |S2|^2) / 2 at these angles from straight back."""
    mu = -np.cos(beside)
    p0, p1, s1, s2 = np.zeros_like(mu), np.ones_like(mu), np.zeros(len(mu), complex), np.zeros(len(mu), complex)
    for n in range(1, len(a) + 1):
        tau, f = n * mu * p1 - (n + 1) * p0, (2 * n + 1) / (n * (n + 1))
        s1 += f * (a[n - 1] * p1 + b[n - 1] * tau)
        s2 += f * (a[n - 1] * tau + b[n - 1] * p1)
        p0, p1 = p1, ((2 * n + 1) * mu * p1 - (n + 1) * p0) / n
    return (abs(s1) ** 2 + abs(s2) ** 2) / 2


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("drop [um]  extinction / cross-section   ratio [sr] at " + " / ".join(f"{1e3 * t:.0f}" for t in BESIDE) + " mrad from straight back")
    for d, count in ((14, 400), (30, 400), (50, 400), (100, 400), (200, 200), (300, 200), (600, 120), (1000, 80), (2000, 40), (4000, 16)):
        out, back, size = 0.0, np.zeros(len(BESIDE)), 0.0
        for D in d * 1e-6 * np.exp(0.25 * rng.standard_normal(count)):
            a, b = coefficients(np.pi * D / WAVE)
            n, k = np.arange(1, len(a) + 1), 2 * np.pi / WAVE
            out += 2 * np.pi / k ** 2 * ((2 * n + 1) * (a + b).real).sum()
            back += scattered(a, b, BESIDE) / k ** 2
            size += np.pi / 4 * D ** 2
        print(f"{d:7d}  {out / size:14.2f}             " + " / ".join(f"{v:5.1f}" for v in out / back), flush=True)
