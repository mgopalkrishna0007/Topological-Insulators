"""
Eq. (17)/(19) - quantised Gamma^{12} spin Hall conductivity of the lattice
Luttinger model (18), V = 4t, versus e_s.

Computed in the physical J = 3/2 basis with the Kubo formula and the
conserved spin current J^Gamma_x = {Gamma^12, J_x}/2 (= J^+_x - J^-_x, Eq. 16),
and cross-checked with the FHS Chern numbers of the two Gamma^12 sectors.
For comparison we also evaluate
  * the charge Hall conductivity (must vanish: time reversal),
  * the conventional S_z spin Hall conductivity with J^{Sz}_x = {S_z, J_x}/2,
    which is *not* quantised (S_z is not conserved; S_z = -Gamma12/2 - Gamma34).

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
from qwz.models import QSHModel  # noqa: E402
from qwz.topology import indirect_gap, kubo_sigma_xy, spin_chern_sectors  # noqa: E402

P.setup()
import matplotlib.pyplot as plt  # noqa: E402

# Step 1: e_s scan of four Kubo responses of the QSH model (18):
#         Gamma^12 spin Hall (conserved), charge Hall, S_z and Gamma^34.
es_fine = np.linspace(-1, 5, 181)
sG, sC, sSz, sG34 = [], [], [], []
for e in es_fine:
    m = QSHModel(es=e)
    sG.append(np.pi * kubo_sigma_xy(m.h, 80, nocc=2, spin_op=m.Gamma12))
    sC.append(2 * np.pi * kubo_sigma_xy(m.h, 80, nocc=2))
    sSz.append(np.pi * kubo_sigma_xy(m.h, 80, nocc=2, spin_op=m.Sz))
    sG34.append(np.pi * kubo_sigma_xy(m.h, 80, nocc=2, spin_op=m.Gamma34))
sG, sC, sSz, sG34 = map(np.array, (sG, sC, sSz, sG34))

# Step 2: table at selected e_s, cross-checked by the FHS Chern numbers
#         C_+ and C_- of the two Gamma^12 sectors (block basis, Eq. 15).
rows = []
for e in (-0.5, 0.5, 1.0, 2.0, 3.0, 3.5, 4.5):
    m = QSHModel(es=e)
    mb = QSHModel(es=e, basis="block")
    ch = spin_chern_sectors(mb, 96)
    rows.append(dict(
        es=e,
        pi_sigmaG_kubo=np.pi * kubo_sigma_xy(m.h, 128, nocc=2, spin_op=m.Gamma12),
        C_plus=ch[+1], C_minus=ch[-1],
        pi_sigmaG_from_C=-(ch[+1] - ch[-1]) / 2.0,  # sigma^G = -(C+ - C-)/2pi
        two_pi_sigma_charge=2 * np.pi * kubo_sigma_xy(m.h, 128, nocc=2),
        pi_sigma_Sz=np.pi * kubo_sigma_xy(m.h, 128, nocc=2, spin_op=m.Sz),
        pi_sigma_G34=np.pi * kubo_sigma_xy(m.h, 128, nocc=2, spin_op=m.Gamma34),
        gap=indirect_gap(m.h, 128, nocc=2),
    ))

# Step 3: erratum check for the Fig. 3 caption (t/V vs V/t).
# Fig. 3 caption check: with t/V = 4 literally (V = t/4) the bulk is a metal
gap_caption_literal = indirect_gap(QSHModel(es=0.5, V=0.25).h, 128, nocc=2)
gap_V4 = indirect_gap(QSHModel(es=0.5, V=4.0).h, 128, nocc=2)

# Step 4: plot (a) quantised sigma^Gamma, (b) non-quantised sigma^{S_z}.
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
ax = axs[0]
ax.plot(es_fine, sG, color=P.BLUE, lw=1.5, label=r"$\pi\sigma^{\Gamma}_{xy}$ (Kubo)")
ax.plot([r["es"] for r in rows], [r["pi_sigmaG_from_C"] for r in rows], "o", mfc="none",
        mec=P.ORANGE, mew=1.2, ms=5, label=r"$-(C_+-C_-)/2$ (FHS)")
ax.plot(es_fine, sC, color=P.INK2, lw=1.0, ls="--", label=r"$2\pi\sigma_{xy}$ (charge)")
for x0 in (0, 4):
    ax.axvline(x0, color=P.GRID, lw=0.8, zorder=0)
ax.set_xlabel(r"$e_s$")
ax.set_ylabel("Hall response (quantised units)")
ax.set_ylim(-2.6, 0.6)
ax.set_xlim(-1, 5)
ax.legend(loc="center", bbox_to_anchor=(0.5, 0.56), fontsize=7)
ax.text(2.0, -2.35, r"plateau $\pi\sigma^\Gamma_{xy}=-2$", ha="center", fontsize=7.5, color=P.INK)
P.panel_label(ax, "(a)", x=-0.17)

ax = axs[1]
ax.plot(es_fine, sSz, color=P.AQUA, lw=1.5, label=r"$\pi\sigma^{S_z}_{xy}$")
ax.plot(es_fine, -0.5 * sG, color=P.BLUE, lw=1.2, ls="--",
        label=r"$-\frac{1}{2}\pi\sigma^{\Gamma}_{xy}$ (conserved part)")
ax.plot(es_fine, -sG34, color=P.ORANGE, lw=1.2, ls=":",
        label=r"$-\pi\sigma^{\Gamma^{34}}_{xy}$ (non-conserved)")
for x0 in (0, 4):
    ax.axvline(x0, color=P.GRID, lw=0.8, zorder=0)
ax.set_xlabel(r"$e_s$")
ax.set_ylabel(r"$\pi\times$ spin Hall conductivity")
ax.set_xlim(-1, 5)
ax.legend(loc="upper right", fontsize=7)
P.panel_label(ax, "(b)", x=-0.17)
fig.tight_layout()
P.save(fig, "eq19_spin_hall")

# Step 5: save figure and data.
P.save_json({"table": rows, "es_fine": es_fine, "pi_sigmaG": sG, "two_pi_sigma_charge": sC,
             "pi_sigma_Sz": sSz, "pi_sigma_G34": sG34,
             "indirect_gap_es0.5_V0.25_caption_literal": gap_caption_literal,
             "indirect_gap_es0.5_V4": gap_V4}, "eq19_spin_hall")
print(f"{'es':>5} {'pi*sG':>10} {'C+':>6} {'C-':>6} {'2pi*s':>9} {'pi*sSz':>8} {'pi*sG34':>8} {'gap':>6}")
for r in rows:
    print(f"{r['es']:5.1f} {r['pi_sigmaG_kubo']:10.6f} {r['C_plus']:6.2f} {r['C_minus']:6.2f} "
          f"{r['two_pi_sigma_charge']:9.2e} {r['pi_sigma_Sz']:8.4f} {r['pi_sigma_G34']:8.4f} {r['gap']:6.3f}")
print(f"indirect gap at t/V=4 (caption as printed): {gap_caption_literal:.3f};  at V/t=4: {gap_V4:.3f}")
