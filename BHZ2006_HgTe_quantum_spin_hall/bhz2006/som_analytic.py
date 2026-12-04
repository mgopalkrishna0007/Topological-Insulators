r"""Literal implementation of the analytic k=0 solutions of the BHZ SOM.

Six-band Kane model (no split-off band), growth axis z, in units where
hbar^2/2m0 is written explicitly (e0).

H1 (heavy-hole) level  -- SOM Eqs. (12)-(15), exact for the HH sector:

    1 / (g_B beta)  =  cot(kappa d/2) / (g_W kappa),
    beta^2 = (E - Ev_B) / (e0 g_B),   kappa^2 = (Ev_W - E) / (e0 g_W),
    g = gamma1 - 2 gamma2.

E1 level  -- SOM Eqs. (6)-(11): single-exponential ansatz
f1 ~ cosh(delta z), f4 ~ sinh(delta z) in the well and f1, f4 ~ exp(-alpha|z|)
in the barrier, where alpha(E), delta(E) solve the 2x2 bulk secular equation

    (Ec - A q^2 - E)(Ev + e0 (g1+2g2) q^2 - E) + (2/3) P^2 q^2 = 0     (q = alpha, delta)

and E follows from continuity of f1 and f4 only (SOM Eq. 11):

    (Ec_B - A_B alpha^2 - E)/alpha = -tanh(delta d/2) (Ec_W - A_W delta^2 - E)/delta.

``A`` is the coefficient of the Gamma6 kinetic term, A = hbar^2/2m* in the SOM.
Three choices are supported:

* ``A_mode="kane"``  : A = 0 (pure two-band Kane coupling; then the ansatz is
  exact up to the boundary conditions),
* ``A_mode="remote"``: A = (1+2F) hbar^2/2m0 (the value consistent with the
  8-band parameters of Novik et al.),
* a float           : A in eV A^2 for both materials.

With A != 0 the quadratic in q^2 has two roots; following the SOM ansatz we
keep the one with the smaller |q^2| (the slowly varying, physical branch).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .constants import E0
from .materials import Material, HGTE, BARRIER


# --------------------------------------------------------------------- H1
def h1_equation(E: float, d: float, well=HGTE, barrier=BARRIER) -> float:
    gB = barrier.g1 - 2 * barrier.g2
    gW = well.g1 - 2 * well.g2
    beta = np.sqrt((E - barrier.Ev) / (E0 * gB))
    kap = np.sqrt((well.Ev - E) / (E0 * gW))
    # g_W kappa tan(kappa d/2) - g_B beta = 0   (regular form of SOM Eq. 15)
    return gW * kap * np.tan(kap * d / 2) - gB * beta


def h1_energy(d: float, well=HGTE, barrier=BARRIER) -> float:
    """Ground heavy-hole subband energy at k=0 (SOM Eq. 15)."""
    gW = well.g1 - 2 * well.g2
    # first branch: kappa d/2 in (0, pi/2)
    Emin = max(barrier.Ev, well.Ev - E0 * gW * (np.pi / d) ** 2) + 1e-12
    Emax = well.Ev - 1e-12
    return brentq(h1_equation, Emin, Emax, args=(d, well, barrier), xtol=1e-14)


# --------------------------------------------------------------------- E1
def _A(mat: Material, A_mode):
    if A_mode == "kane":
        return 0.0
    if A_mode == "remote":
        return mat.Aprime
    return float(A_mode)


def q2_root(E: float, mat: Material, A_mode="kane") -> float:
    """Physical root x = q^2 of the 2x2 secular equation at energy E.

    Here q is the *real* exponent of exp(q z); x < 0 means oscillatory.
    """
    A = _A(mat, A_mode)
    g = E0 * (mat.g1 + 2 * mat.g2)
    P2 = mat.EP * E0
    a, b = mat.Ec - E, mat.Ev - E
    # (a - A x)(b + g x) + (2/3) P2 x = 0
    c2 = -A * g
    c1 = a * g - A * b + 2 * P2 / 3
    c0 = a * b
    if abs(c2) < 1e-15:
        return -c0 / c1
    roots = np.roots([c2, c1, c0])
    roots = roots[np.abs(roots.imag) < 1e-12].real
    return roots[np.argmin(np.abs(roots))]


def _tanh_over(x: float, d: float) -> float:
    """tanh(q d/2)/q for q^2 = x (real for either sign of x)."""
    if x > 0:
        q = np.sqrt(x)
        return np.tanh(q * d / 2) / q
    if x < 0:
        q = np.sqrt(-x)
        return np.tan(q * d / 2) / q
    return d / 2


def e1_equation(E: float, d: float, well=HGTE, barrier=BARRIER, A_mode="kane") -> float:
    xa = q2_root(E, barrier, A_mode)
    xd = q2_root(E, well, A_mode)
    alpha = np.sqrt(xa)
    lhs = (barrier.Ec - _A(barrier, A_mode) * xa - E) / alpha
    rhs = -_tanh_over(xd, d) * (well.Ec - _A(well, A_mode) * xd - E)
    return lhs - rhs


def e1_energy(d: float, well=HGTE, barrier=BARRIER, A_mode="kane",
              window=(-0.25, 0.25), n=2001) -> float:
    """E1 energy from SOM Eq. (11): root closest to the gap with a bound alpha>0."""
    Es = np.linspace(*window, n)
    vals = []
    for E in Es:
        try:
            xa = q2_root(E, barrier, A_mode)
            vals.append(e1_equation(E, d, well, barrier, A_mode) if xa > 0 else np.nan)
        except (FloatingPointError, ValueError):
            vals.append(np.nan)
    vals = np.array(vals)
    roots = []
    for i in range(n - 1):
        v0, v1 = vals[i], vals[i + 1]
        if np.isfinite(v0) and np.isfinite(v1) and v0 * v1 < 0 and abs(v0 - v1) < 50:
            roots.append(brentq(e1_equation, Es[i], Es[i + 1],
                                args=(d, well, barrier, A_mode), xtol=1e-14))
    if not roots:
        return np.nan
    # E1 is the conduction-like root: the highest root below the barrier Ec
    return max(roots)
