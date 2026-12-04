"""
Eq. (23) - breaking the z -> -z mirror symmetry.

An asymmetric well gives c = <k_z> != 0 and the extra term
    H_a = V [d1 Gamma^1 + d2 Gamma^2] = -sqrt3 c V (ky Gamma^1 + kx Gamma^2),
lattice-regularised here as -sqrt3 c V (sin ky Gamma^1 + sin kx Gamma^2).
Because {Gamma^12, H_a} = 0 it couples the two Gamma^12 sectors and, as
stated in the paper, opens a gap E_edge ~ c V in the edge spectrum while the
bulk stays gapped.

Beyond the paper (marked as such in the report): the same happens for a
*time-reversal-symmetric* Gamma^12-mixing term lambda Gamma^1 - the edge of
this spin-Chern-number-2 insulator is Z2-trivial (two Kramers pairs per edge).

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
from qwz.strip import classify_states, ribbon_bands  # noqa: E402
from qwz.topology import bands_on_grid, kubo_sigma_xy  # noqa: E402

P.setup()
import matplotlib.pyplot as plt  # noqa: E402

# Step 1: ribbon width, and a helper measuring the largest empty energy
#         window inside the bulk gap (= edge gap).
Lx = 40


def bulk_window(m):
    _, _, Eb, _ = bands_on_grid(m.h, 200)
    return Eb[..., 1].max(), Eb[..., 2].min()


def edge_gap(m, nk=2001):
    """Largest empty energy interval inside the bulk gap of an Lx ribbon."""
    lo, hi = bulk_window(m)
    ks = np.linspace(-np.pi, np.pi, nk)
    E = ribbon_bands(m.h, Lx, ks)
    e = np.sort(E[(E > lo) & (E < hi)])
    e = np.concatenate([[lo], e, [hi]])
    d = np.diff(e)
    i = int(np.argmax(d))
    return float(d[i]), (float(e[i]), float(e[i + 1])), (float(lo), float(hi))


# Step 2: edge gap vs mirror-breaking strength c (Eq. 23) and vs the
#         TR-symmetric Gamma^1 term lambda; fit the linear slopes; sigma^Gamma vs c.
cs = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3])
lams = np.array([0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
gc = [edge_gap(QSHModel(es=0.5, c_mirror=c)) for c in cs]
gl = [edge_gap(QSHModel(es=0.5, lam_tr=l)) for l in lams]
V = 4.0
slope_c = np.polyfit(cs[1:5] * V, [g[0] for g in gc[1:5]], 1)[0]
slope_l = np.polyfit(lams[1:5], [g[0] for g in gl[1:5]], 1)[0]
sigG_c = [np.pi * kubo_sigma_xy((m := QSHModel(es=0.5, c_mirror=c)).h, 80, nocc=2, spin_op=m.Gamma12)
          for c in cs]

# Step 3: figure - (a) gapped edge spectrum, (b) E_edge vs cV, (c) sigma^Gamma.
# ------------------------------------------------------------------ figure
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
ax = axs[0]
c_show = 0.1
m = QSHModel(es=0.5, c_mirror=c_show)
ks = np.linspace(-np.pi, np.pi, 601)
E, Vv = ribbon_bands(m.h, Lx, ks, return_vectors=True)
lab = np.array([classify_states(E[i], Vv[i], Lx, 4) for i in range(len(ks))])
x = ks / (2 * np.pi)
for b in range(E.shape[1]):
    ax.plot(x, E[:, b], color=P.BULK, lw=0.3, zorder=1)
for edge, col, ls, name in (("L", P.ORANGE, "-", "left edge"), ("R", P.BLUE, "--", "right edge")):
    first = True
    for b in range(E.shape[1]):
        y = np.where(lab[:, b] == edge, E[:, b], np.nan)
        if np.all(np.isnan(y)):
            continue
        ax.plot(x, y, color=col, ls=ls, lw=1.2, zorder=3, label=name if first else None)
        first = False
g, (a, b2), _ = edge_gap(m)
ax.axhspan(a, b2, color=P.AQUA, alpha=0.18, lw=0, zorder=0)
ax.text(0.0, 0.5 * (a + b2), r"$E_{\rm edge}$", ha="center", va="center", fontsize=7.5, color=P.INK)
ax.set_xlim(-0.5, 0.5)
ax.set_ylim(-8, 0.5)
ax.set_xlabel(r"$k_y$ (units of $2\pi$)")
ax.set_ylabel(r"energy (units of $t$)")
ax.set_title(rf"Eq. (23), $c={c_show}$", fontsize=8.5)
ax.legend(fontsize=6.5, loc="lower center", ncol=2)
P.panel_label(ax, "(a)", x=-0.2)

ax = axs[1]
ax.plot(cs * V, [g[0] for g in gc], "o-", color=P.BLUE, ms=4, lw=1.4, label=r"mirror breaking, Eq. (23)")
ax.plot(lams, [g[0] for g in gl], "s--", color=P.ORANGE, ms=4, lw=1.4, label=r"TR-symmetric $\lambda\Gamma^1$")
ax.set_xlabel(r"$cV$  or  $\lambda$  (units of $t$)")
ax.set_ylabel(r"edge gap $E_{\rm edge}$ ($t$)")
ax.legend(fontsize=6.5, loc="upper left")
P.panel_label(ax, "(b)", x=-0.25)

ax = axs[2]
ax.plot(cs, sigG_c, "o-", color=P.BLUE, ms=4, lw=1.4)
ax.axhline(-2, color=P.GRID, lw=0.8, zorder=0)
ax.set_xlabel(r"$c=\langle k_z\rangle$")
ax.set_ylabel(r"$\pi\sigma^{\Gamma}_{xy}$ (Kubo)")
ax.set_title(r"$\Gamma^{12}$ no longer conserved", fontsize=8.5)
P.panel_label(ax, "(c)", x=-0.25)
fig.tight_layout()
P.save(fig, "mirror_breaking")

# Step 4: save figure and data.
P.save_json({
    "Lx": Lx, "V": V,
    "c": cs, "edge_gap_c": [g[0] for g in gc], "edge_gap_window_c": [g[1] for g in gc],
    "bulk_window_c": [g[2] for g in gc],
    "lambda": lams, "edge_gap_lambda": [g[0] for g in gl],
    "slope_Eedge_over_cV": slope_c, "slope_Eedge_over_lambda": slope_l,
    "pi_sigmaG_vs_c": sigG_c,
}, "mirror_breaking")
print("c     E_edge   window          bulk window")
for c, g in zip(cs, gc):
    print(f"{c:5.2f} {g[0]:7.4f}  ({g[1][0]:+.3f},{g[1][1]:+.3f})  ({g[2][0]:+.3f},{g[2][1]:+.3f})")
print(f"slope E_edge/(cV) = {slope_c:.4f};  E_edge/lambda = {slope_l:.4f} (sqrt3 = {np.sqrt(3):.4f})")
print("pi*sigma^Gamma vs c:", np.round(sigG_c, 4))
