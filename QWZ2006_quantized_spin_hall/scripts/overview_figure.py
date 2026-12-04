"""
overview_figure.py - one-glance summary of the paper's four main results
=======================================================================

Paper:  Qi, Wu & Zhang, Phys. Rev. B 74, 085308 (2006).

A 2 x 2 panel figure used at the top of the README:

  (a) QAH model, Eq. (7): Hall conductivity 2πσ_xy vs e_s (Kubo formula),
      showing the quantised plateaus of Eq. (8).
  (b) QSH model, Eq. (18): ribbon spectrum with the helical edge states,
      coloured by the conserved pseudospin Γ¹² (Fig. 3 of the paper).
  (c) QSH model: quantised Γ¹² spin Hall conductivity πσ^Γ_xy vs e_s
      (Eq. 19), with the non-quantised conventional S_z response.
  (d) Laughlin-Halperin flux insertion (Eq. 22), simulated in real time:
      Γ¹² moves between the edges while no charge is pumped.

Panels (a), (c), (d) are read from results/data/*.json (run the individual
scripts first, or scripts/run_all.py); panel (b) is computed here (~5 s).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from qwz import plotting as P  # noqa: E402
from qwz.models import QSHModel  # noqa: E402
from qwz.strip import classify_states, ribbon_bands  # noqa: E402

P.setup()
import matplotlib.pyplot as plt  # noqa: E402

# ------------------------------------------------------------------------
# Step 1: load the pre-computed data written by the figure scripts.
# ------------------------------------------------------------------------
e8 = P.load_json("eq8_qah_phase")
e19 = P.load_json("eq19_spin_hall")
fi = P.load_json("flux_insertion")

fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))

# ------------------------------------------------------------------------
# Step 2 - panel (a): quantum anomalous Hall plateaus, Eq. (8).
# ------------------------------------------------------------------------
ax = axs[0, 0]
es, kubo = np.array(e8["es_fine"]), np.array(e8["kubo_fine"])
for lo, hi, col in ((0, 2, P.ORANGE), (2, 4, P.BLUE)):
    ax.axvspan(lo, hi, color=col, alpha=0.08, lw=0)
# Eq. (8) as a step line; Kubo values as markers.  Points within 0.08 of a
# gap closing (e_s = 0, 2, 4) are dropped: there the gap is smaller than the
# k-grid resolution and the finite-grid Kubo sum is not converged.
step = np.where((es > 0) & (es < 2), 1.0, np.where((es > 2) & (es < 4), -1.0, 0.0))
ax.plot(es, step, color=P.INK2, lw=1.0, ls="--", label="Eq. (8)")
far = np.min(np.abs(es[:, None] - np.array([0, 2, 4])[None, :]), axis=1) > 0.08
ax.plot(es[far][::3], kubo[far][::3], "o", ms=3, color=P.INK, label="Kubo formula")
ax.legend(loc="lower left", fontsize=6.5)
ax.axhline(0, color=P.GRID, lw=0.8, zorder=0)
ax.text(1, 0.55, r"$n=-1$", ha="center", fontsize=8, color=P.ORANGE)
ax.text(3, -0.6, r"$n=+1$", ha="center", fontsize=8, color=P.BLUE)
ax.set_xlim(-1, 5)
ax.set_ylim(-1.4, 1.4)
ax.set_yticks([-1, 0, 1])
ax.set_xlabel(r"$e_s$")
ax.set_ylabel(r"$2\pi\sigma_{xy}$  ($e^2/h$)")
ax.set_title("QAH model, Eq. (7): quantised Hall conductance", fontsize=8.5)
P.panel_label(ax, "(a)", x=-0.2)

# ------------------------------------------------------------------------
# Step 3 - panel (b): QSH ribbon spectrum, edge states resolved by Γ¹².
#   Γ¹² is conserved, so we diagonalise the two 2x2 sectors of Eq. (15)
#   separately on a 40-site ribbon.  Every edge branch is doubly degenerate
#   (Γ¹²=+1 on the left ≡ Γ¹²=−1 on the right), so we colour only the
#   LEFT-edge states: they show the two counter-propagating (helical) sectors.
# ------------------------------------------------------------------------
ax = axs[0, 1]
mb = QSHModel(es=0.5, V=4.0, basis="block")
Lx = 40
kys = np.linspace(-np.pi, np.pi, 401)
x = kys / (2 * np.pi)
for s, col, ls in ((+1, P.C_PLUS, "-"), (-1, P.C_MINUS, "--")):
    E, V = ribbon_bands(mb.sector_model(s).h, Lx, kys, return_vectors=True)
    lab = np.array([classify_states(E[i], V[i], Lx, 2) for i in range(len(kys))])
    for b in range(E.shape[1]):
        ax.plot(x, E[:, b], color=P.BULK, lw=0.25, zorder=1)
    for b in range(E.shape[1]):
        y = np.where(lab[:, b] == "L", E[:, b], np.nan)
        if not np.all(np.isnan(y)):
            ax.plot(x, y, color=col, ls=ls, lw=1.5, zorder=3)
ax.axhline(-4.2, color=P.INK2, ls=":", lw=0.9)
ax.plot([], [], color=P.C_PLUS, lw=1.5, label=r"left edge, $\Gamma^{12}=+1$")
ax.plot([], [], color=P.C_MINUS, lw=1.5, ls="--", label=r"left edge, $\Gamma^{12}=-1$")
ax.set_xlim(-0.5, 0.5)
ax.set_ylim(-16, 20)
ax.set_xlabel(r"$k_y$ (units of $2\pi$)")
ax.set_ylabel(r"energy ($t$)")
ax.set_title("QSH ribbon: helical edge states (Fig. 3)", fontsize=8.5)
ax.legend(loc="upper center", ncol=2, fontsize=7)
P.panel_label(ax, "(b)", x=-0.2)

# ------------------------------------------------------------------------
# Step 4 - panel (c): quantised Γ¹² spin Hall conductivity, Eq. (19).
# ------------------------------------------------------------------------
ax = axs[1, 0]
es = np.array(e19["es_fine"])
ax.axvspan(0, 4, color=P.BLUE, alpha=0.08, lw=0)
ax.plot(es, e19["pi_sigmaG"], color=P.BLUE, lw=1.6, label=r"$\pi\sigma^{\Gamma}_{xy}$ (conserved $\Gamma^{12}$)")
ax.plot(es, e19["pi_sigma_Sz"], color=P.AQUA, lw=1.3, ls="--", label=r"$\pi\sigma^{S_z}_{xy}$ (not conserved)")
ax.plot(es, e19["two_pi_sigma_charge"], color=P.INK2, lw=1.0, ls=":", label=r"$2\pi\sigma_{xy}$ (charge)")
ax.set_xlim(-1, 5)
ax.set_ylim(-2.5, 1.6)
ax.set_yticks([-2, -1, 0, 1])
ax.set_xlabel(r"$e_s$")
ax.set_ylabel("Hall response")
ax.set_title(r"QSH model: $|\sigma^{\Gamma}_{xy}| = 2/\pi$ (Eq. 19)", fontsize=8.5)
ax.legend(loc="center", fontsize=6.5, bbox_to_anchor=(0.5, 0.42))
P.panel_label(ax, "(c)", x=-0.2)

# ------------------------------------------------------------------------
# Step 5 - panel (d): real-time flux insertion, Eq. (22).
# ------------------------------------------------------------------------
ax = axs[1, 1]
ts = fi["QSH_timeseries"]
phi = np.array(ts["phi_over_2pi"])
d = {k: np.array(v) - np.array(v)[0] for k, v in ts.items() if k != "phi_over_2pi"}
ax.plot(phi, d["G12_L"], color=P.ORANGE, lw=1.7, label=r"$\Delta\Gamma^{12}$, left half")
ax.plot(phi, d["G12_R"], color=P.BLUE, lw=1.7, ls="--", label=r"$\Delta\Gamma^{12}$, right half")
ax.plot(phi, d["n_L"], color=P.INK, lw=1.0, label=r"$\Delta N$ (charge)")
for yv in (4, -4):
    ax.axhline(yv, color=P.GRID, lw=0.8, zorder=0)
ax.set_xlim(0, 1)
ax.set_ylim(-5, 5.8)
ax.set_yticks([-4, -2, 0, 2, 4])
ax.set_xlabel(r"inserted flux $\Phi/2\pi$")
ax.set_ylabel("pumped quantity")
ax.set_title(r"flux insertion: $2n=4$ units of $\Gamma^{12}$ per $\Phi_0$", fontsize=8.5)
ax.legend(loc="upper left", fontsize=6.5)
P.panel_label(ax, "(d)", x=-0.2)

fig.tight_layout()
P.save(fig, "overview")
print("overview figure written to results/figures/overview.{pdf,png}")
