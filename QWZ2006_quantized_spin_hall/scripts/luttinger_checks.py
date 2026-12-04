"""
Algebraic content of Sec. III, verified numerically for the J = 3/2 Luttinger
model:

  Eq. (10)  sum_a d_a Gamma^a reproduces (S.k)^2 - only with the minus sign,
            i.e. H = (gamma1 + 5/2 gamma2) k^2/2m - (gamma2/m)(S.k)^2
  Eq. (11)  doubly degenerate eigenvalues (gamma1 +/- 2 gamma2) k^2 / 2m
  Clifford  {Gamma^a, Gamma^b} = 2 delta_ab
  Eq. (13)  [Gamma^12, Gamma^alpha] = 0 for alpha = 3,4,5 -> [Gamma^12, H_2D] = 0
  Eq. (14)  existence of the unitary U giving Gamma^12 = diag(I,-I) and
            Gamma^alpha = diag(sigma, -sigma)
  Eq. (15)  block-diagonal 2D Hamiltonian, two time-reversed QAH copies
  Sz        S_z = -Gamma^12/2 - Gamma^34
  TR        Gamma^a even, Gamma^12 odd under Theta = exp(-i pi S_y) K
  Eq. (23)  {Gamma^12, H_a} = 0
and the (non-)quantisation of the *continuum* 2D model (12), which motivates
the lattice regularisation (18).

Paper:  X.-L. Qi, Y.-S. Wu and S.-C. Zhang, Phys. Rev. B 74, 085308 (2006),
        doi:10.1103/PhysRevB.74.085308
Units:  e = hbar = a = 1, so 2*pi*sigma = 1 is one conductance quantum e^2/h;
        energies in units of the hopping t.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from qwz import plotting as P  # noqa: E402
from qwz.matrices import (G12, G34, GAMMA, Sx32, Sy32, Sz32, acomm,  # noqa: E402
                          block_diagonalising_unitary, clifford_violation, comm,
                          gamma_product, s0, sx, sy, sz, time_reversal_operator_spin32)
from qwz.models import QSHModel, luttinger_2d_continuum_dvec, luttinger_continuum  # noqa: E402

P.setup()
rng = np.random.default_rng(1)
res = {}

# Step 1: Clifford algebra of the five Gamma matrices.
# Clifford algebra and product
res["clifford_max_violation"] = clifford_violation()
res["G1G2G3G4G5"] = float(np.real(gamma_product()[0, 0]))

# Step 2: Eqs. (9)-(11) on 200 random k - fixes the sign of (S.k)^2.
# Eq. (10)/(11) and the sign of (S.k)^2
err_gamma_vs_spin = 0.0
err_eq11 = 0.0
err_plus_sign = 0.0
for _ in range(200):
    k = rng.normal(size=3)
    g1, g2 = rng.uniform(0.5, 3.0, 2)
    Hg = luttinger_continuum(k, g1, g2, form="gamma")
    Hs = luttinger_continuum(k, g1, g2, form="spin")
    err_gamma_vs_spin = max(err_gamma_vs_spin, np.max(np.abs(Hg - Hs)))
    k2 = k @ k
    E = np.linalg.eigvalsh(Hg)
    target = np.sort([(g1 - 2 * g2) * k2 / 2] * 2 + [(g1 + 2 * g2) * k2 / 2] * 2)
    err_eq11 = max(err_eq11, np.max(np.abs(E - target)))
    # the sign as printed in Eq. (9): + (gamma2/m)(S.k)^2
    Sk = k[0] * Sx32 + k[1] * Sy32 + k[2] * Sz32
    Hplus = (g1 + 2.5 * g2) * k2 / 2 * np.eye(4) + g2 * Sk @ Sk
    Eplus = np.linalg.eigvalsh(Hplus)
    err_plus_sign = max(err_plus_sign, np.max(np.abs(Eplus - target)))
res["max|H_Gamma - H_Luttinger(minus sign)|"] = err_gamma_vs_spin
res["max|eig - Eq.(11)|"] = err_eq11
res["max|eig(H with + sign as printed in Eq.9) - Eq.(11)|"] = err_plus_sign

# Step 3: Gamma^12 commutes with H_2D (Eq. 13), anticommutes with Eq. (23).
# Eq. (13)
res["max|[G12, G_alpha]|, alpha=3,4,5"] = max(np.max(np.abs(comm(G12, GAMMA[a]))) for a in (2, 3, 4))
res["max|{G12, G_a}|, a=1,2 (Eq. 23)"] = max(np.max(np.abs(acomm(G12, GAMMA[a]))) for a in (0, 1))
m = QSHModel(es=0.5)
Hk = m.h(*rng.uniform(-np.pi, np.pi, 2))
res["|[G12, H_2D(k)]| (random k)"] = float(np.max(np.abs(comm(G12, Hk))))

# Step 4: explicit unitary of Eq. (14) and block form of Eq. (15).
# Eq. (14)/(15)
U = block_diagonalising_unitary()
Z = np.zeros((2, 2))
res["Eq14_G12"] = float(np.max(np.abs(U.conj().T @ G12 @ U - np.block([[s0, Z], [Z, -s0]]))))
res["Eq14_Galpha"] = float(max(
    np.max(np.abs(U.conj().T @ GAMMA[a] @ U - np.block([[s, Z], [Z, -s]])))
    for a, s in zip((2, 3, 4), (sx, sy, sz))))
mb = QSHModel(es=0.5, basis="block")
kk = rng.uniform(-np.pi, np.pi, (20, 2))
Hb = mb.h(kk[:, 0], kk[:, 1])
res["max offdiag block of H_2D in Eq.(15) basis"] = float(np.max(np.abs(Hb[:, :2, 2:])))
Hp = mb.sector_model(+1).h(kk[:, 0], kk[:, 1])
Hm = mb.sector_model(-1).h(kk[:, 0], kk[:, 1])
res["max|upper block - (eps + V d.sigma)|"] = float(np.max(np.abs(Hb[:, :2, :2] - Hp)))
res["max|lower block - (eps - V d.sigma)|"] = float(np.max(np.abs(Hb[:, 2:, 2:] - Hm)))
res["U"] = {"real": np.real(U), "imag": np.imag(U)}

# Step 5: S_z decomposition and time-reversal properties.
# Sz relation and time reversal
res["max|Sz + G12/2 + G34|"] = float(np.max(np.abs(Sz32 + 0.5 * G12 + G34)))
Th = time_reversal_operator_spin32()
tr = lambda M: Th @ M.conj() @ Th.conj().T  # noqa: E731
res["TR: max|Theta G_a Theta^-1 - G_a|"] = float(max(np.max(np.abs(tr(g) - g)) for g in GAMMA))
res["TR: max|Theta G12 Theta^-1 + G12|"] = float(np.max(np.abs(tr(G12) + G12)))
res["Theta^2"] = float(np.real((Th @ Th.conj())[0, 0]))
# The lattice model is time-reversal invariant: Theta H(k) Theta^-1 = H(-k)
k0 = rng.uniform(-np.pi, np.pi, 2)
res["TR of H_2D: max|Theta H(k) Theta^-1 - H(-k)|"] = float(np.max(np.abs(tr(m.h(*k0)) - m.h(*(-k0)))))
mm = QSHModel(es=0.5, c_mirror=0.2)
res["TR of H_2D + H_a(Eq.23): max|Theta H(k) Theta^-1 - H(-k)|"] = float(
    np.max(np.abs(tr(mm.h(*k0)) - mm.h(*(-k0)))))
ml = QSHModel(es=0.5, lam_tr=0.5)
res["TR of H_2D + lam*G1: max|Theta H(k) Theta^-1 - H(-k)|"] = float(
    np.max(np.abs(tr(ml.h(*k0)) - ml.h(*(-k0)))))


# Step 6: continuum model (12) is NOT quantised -> lattice model (18) needed.
# Continuum 2D model (12): skyrmion number on a large disk (not quantised)
def continuum_skyrmion(es, K=400.0, nr=4000, nth=256):
    # polar grid, k = K * s^2 (s in (0,1]) to resolve the core
    s = (np.arange(nr) + 0.5) / nr
    r = K * s ** 2
    dr = K * 2 * s / nr
    th = 2 * np.pi * (np.arange(nth) + 0.5) / nth
    R, TH = np.meshgrid(r, th, indexing="ij")
    kx, ky = R * np.cos(TH), R * np.sin(TH)
    h = 1e-5
    d = luttinger_2d_continuum_dvec(kx, ky, es)
    dx = (luttinger_2d_continuum_dvec(kx + h, ky, es) - luttinger_2d_continuum_dvec(kx - h, ky, es)) / (2 * h)
    dy = (luttinger_2d_continuum_dvec(kx, ky + h, es) - luttinger_2d_continuum_dvec(kx, ky - h, es)) / (2 * h)
    n = np.linalg.norm(d, axis=-1, keepdims=True)
    dh = d / n
    dhx = (dx - dh * np.sum(dh * dx, -1, keepdims=True)) / n
    dhy = (dy - dh * np.sum(dh * dy, -1, keepdims=True)) / n
    dens = np.sum(dh * np.cross(dhx, dhy), -1)
    return float(np.sum(dens * R * dr[:, None] * (2 * np.pi / nth)) / (4 * np.pi))


res["continuum_Eq12_skyrmion_number"] = {
    str(es): continuum_skyrmion(es) for es in (-1.0, -0.5, 0.5, 1.0, 2.0)
}
res["continuum_note"] = ("For e_s>0 the continuum texture covers the cap -1 < dhat_z < 1/2 twice "
                         "(n -> 3/2); for e_s<0 the cap 1/2 < dhat_z < 1 twice (n -> -1/2). "
                         "Only the lattice regularisation (18) compactifies k-space and gives integers.")
P.save_json(res, "luttinger_checks")
for k, v in res.items():
    if k != "U":
        print(f"{k}: {v}")
