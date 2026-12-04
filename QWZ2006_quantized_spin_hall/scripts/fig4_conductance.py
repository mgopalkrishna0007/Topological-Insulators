"""
Fig. 4 / Eq. (24) - two-terminal ballistic conductance G(mu) of a QSH
ribbon: in the bulk gap the four pairs of edge channels give the residual
plateau G_res = 4 e^2/h.

(a) clean ribbon: exact Landauer staircase (one e^2/h per propagating mode)
    and the same curve thermally smeared,  G(mu) = int dE (-df/dE) G_0(E),
    which reproduces the smooth schematic of the paper; the RGF
    transmission is overlaid as an independent check.
(b) robustness (beyond the paper's Fig. 4, supporting its statement that
    the effect "is not significantly dependent on the mobility"):
    disorder-averaged conductance at mu = -4.2t versus disorder strength for
    (i) on-site potential disorder (conserves Gamma^12 and time reversal) and
    (ii) random lambda_i Gamma^1 (time-reversal symmetric, mixes Gamma^12).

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
from qwz.models import QAHModel, QSHModel  # noqa: E402
from qwz.transport import mode_count, rgf_transmission  # noqa: E402
from qwz.topology import bands_on_grid  # noqa: E402

P.setup()
import matplotlib.pyplot as plt  # noqa: E402

# Step 1: QSH ribbon (Lx = 20) and its bulk-gap window.
FAST = os.environ.get("QWZ_FAST", "0") == "1"
m = QSHModel(es=0.5)
Lx = 20
_, _, Eb, _ = bands_on_grid(m.h, 200)
lo, hi = float(Eb[..., 1].max()), float(Eb[..., 2].min())

# Step 2: clean Landauer staircase (one e^2/h per right-moving mode),
#         thermal smearing, and independent RGF transmission check.
# (a) clean staircase on a fine grid (offset so that E = -3t, the exact
# opposite-edge crossing energy discussed in the report, is not sampled)
mus = np.linspace(-9.0, 2.0, 1101) + 0.005  # half a step: keeps every mu >= 0.005t away from -3t
G0 = mode_count(m.h, Lx, mus, nk=8001) / 4.0  # units of 4e^2/h
kT = 0.35
dm = mus[1] - mus[0]
kern_x = np.arange(-40, 41) * dm
kern = 1.0 / (4 * kT * np.cosh(kern_x / (2 * kT)) ** 2)
kern /= kern.sum()
Gs = np.convolve(np.pad(G0, 40, mode="edge"), kern, mode="valid")
mu_rgf = np.array([-8.0, -6.5, -5.0, -4.2, -3.5, -2.5, -1.0, 1.0]) + 1.234e-4
G_rgf = np.array([rgf_transmission(m.h, Lx, 3, e) for e in mu_rgf]) / 4.0
G0_rgf_check = mode_count(m.h, Lx, mu_rgf, nk=4001) / 4.0
qah = QAHModel(es=0.5)
G_qah_gap = int(mode_count(qah.h, Lx, [-4.1])[0])

# Step 3: disorder-averaged RGF conductance in the gap (beyond the paper).
# (b) disorder averages at mu = -4.2
Lx_d, Ly_d = 16, 120
Ws = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0])
nsamp = 6 if FAST else 24
rng = np.random.default_rng(2006)
res_pot, res_g1 = [], []
for W in Ws:
    a = [rgf_transmission(m.h, Lx_d, Ly_d, -4.2, W=W, rng=rng) for _ in range(nsamp)]
    b = [rgf_transmission(m.h, Lx_d, Ly_d, -4.2, rng=rng, disorder_terms=[(W, m.Gamma[0])])
         for _ in range(nsamp)]
    res_pot.append((np.mean(a), np.std(a) / np.sqrt(nsamp)))
    res_g1.append((np.mean(b), np.std(b) / np.sqrt(nsamp)))
    print(f"W={W:4.1f}: potential G={res_pot[-1][0]:.4f}+-{res_pot[-1][1]:.4f}   "
          f"Gamma1 G={res_g1[-1][0]:.4f}+-{res_g1[-1][1]:.4f}  (e^2/h)")

# Step 4: figure - (a) G(mu) with 4e^2/h plateau, (b) robustness to disorder.
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
ax = axs[0]
ax.axvspan(lo, hi, color=P.GRID, alpha=0.6, lw=0, zorder=0)
ax.plot(mus, G0, color=P.INK2, lw=0.8, drawstyle="steps-mid", label="clean, $T=0$ (mode count)")
ax.plot(mus, Gs, color=P.ORANGE, lw=1.8, label=rf"thermally smeared, $k_BT={kT}t$")
ax.plot(mu_rgf, G_rgf, "o", ms=4.5, mfc="none", mec=P.BLUE, mew=1.2, label="RGF transmission")
ax.axhline(1.0, color=P.INK2, ls=":", lw=0.9)
ax.annotate(r"$G_{\rm res}=4e^2/h$", xy=(-3.6, 1.0), xytext=(-3.0, 3.0), fontsize=7.5,
            arrowprops=dict(arrowstyle="-|>", color=P.INK2, lw=0.8))
ax.annotate("", xy=(lo, 0.45), xytext=(hi, 0.45), arrowprops=dict(arrowstyle="<->", color=P.INK, lw=0.8))
ax.text(0.5 * (lo + hi), 0.15, r"$E_g$", ha="center", fontsize=7.5)
ax.set_xlim(mus[0], mus[-1])
ax.set_ylim(0, None)
ax.set_xlabel(r"Fermi level $\mu$ (units of $t$)")
ax.set_ylabel(r"$G$ (units of $4e^2/h$)")
ax.legend(fontsize=6.5, loc="upper left")
P.panel_label(ax, "(a)", x=-0.17)

ax = axs[1]
rp, rg = np.array(res_pot), np.array(res_g1)
ax.errorbar(Ws, rp[:, 0], yerr=rp[:, 1], fmt="o-", color=P.BLUE, ms=4, lw=1.4, capsize=2,
            label=r"on-site potential ($[\Gamma^{12},H]=0$, TR)")
ax.errorbar(Ws, rg[:, 0], yerr=rg[:, 1], fmt="s--", color=P.ORANGE, ms=4, lw=1.4, capsize=2,
            label=r"random $\lambda_i\Gamma^1$ (TR, mixes $\Gamma^{12}$)")
ax.axhline(4.0, color=P.INK2, ls=":", lw=0.9)
ax.set_xlabel(r"disorder strength $W$ (units of $t$)")
ax.set_ylabel(r"$\langle G\rangle$ at $\mu=-4.2t$ ($e^2/h$)")
ax.set_ylim(0, 4.6)
ax.legend(fontsize=6.5, loc="lower left")
P.panel_label(ax, "(b)", x=-0.17)
fig.tight_layout()
P.save(fig, "fig4_conductance")

# Step 5: save figure and data.
P.save_json({
    "Lx": Lx, "bulk_gap_window": [lo, hi], "kT": kT,
    "mu": mus, "G_clean_4e2h": G0, "G_smeared_4e2h": Gs,
    "mu_rgf": mu_rgf, "G_rgf_4e2h": G_rgf, "G_modecount_at_rgf_4e2h": G0_rgf_check,
    "G_in_gap_4e2h": float(np.median(G0[(mus > lo + 0.1) & (mus < hi - 0.1)])),
    "G_QAH_in_gap_e2h": G_qah_gap,
    "disorder": dict(Lx=Lx_d, Ly=Ly_d, nsamp=nsamp, W=Ws, potential=res_pot, gamma1=res_g1),
}, "fig4_conductance")
inside = G0[(mus > lo + 0.05) & (mus < hi - 0.05)]
print(f"bulk gap window [{lo:.3f}, {hi:.3f}];  G in gap (units 4e^2/h): min {inside.min()}, max {inside.max()}")
print("RGF vs mode count:", np.round(G_rgf, 8), G0_rgf_check)
print("QAH ribbon in gap: G =", G_qah_gap, "e^2/h")
