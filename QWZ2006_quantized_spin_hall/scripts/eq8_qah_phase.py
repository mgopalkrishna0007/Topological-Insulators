"""
Eq. (8) - quantised anomalous Hall conductivity of model (7) versus e_s,
evaluated four independent ways, and the insulator condition Eq. (5)
(indirect gap > 0) in the (e_s, t/V) plane.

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
from qwz.models import QAHModel  # noqa: E402
from qwz.topology import (fhs_chern, indirect_gap, kubo_sigma_xy,  # noqa: E402
                          sigma_xy_from_eq6, skyrmion_number_lattice)

P.setup()
import matplotlib.pyplot as plt  # noqa: E402


# Step 1: the paper's prediction, Eq. (8).
def eq8(es):
    if 0 < es < 2:
        return 1.0
    if 2 < es < 4:
        return -1.0
    return 0.0


# Step 2: Kubo formula (A2) on a fine e_s scan, and a table of e_s values
#         evaluated four independent ways + the analytic Dirac-point count.
es_fine = np.linspace(-1, 5, 241)
es_pts = np.array([-0.5, 0.25, 0.5, 1.0, 1.5, 1.75, 2.25, 2.5, 3.0, 3.5, 3.7, 3.75, 4.5])

kubo_fine = np.array([2 * np.pi * kubo_sigma_xy(QAHModel(es=e).h, 96) for e in es_fine])
rows = []
for e in es_pts:
    m = QAHModel(es=e)
    rows.append(dict(
        es=e,
        eq8=eq8(e),
        kubo=2 * np.pi * kubo_sigma_xy(m.h, 128),
        eq6=2 * np.pi * sigma_xy_from_eq6(m, 256),
        minus_n_lattice=-skyrmion_number_lattice(m, 96),
        minus_C_fhs=-fhs_chern(m.h, 96),
        n_analytic=m.winding_prediction(),
        gap=indirect_gap(m.h, 128),
    ))

# Step 3: insulator condition, Eq. (5): indirect gap on an (e_s, t/V) grid.
# Eq. (5): indirect gap on a (e_s, t/V) grid, V = 1 and t varied
es_g = np.linspace(-1, 5, 121)
tv_g = np.linspace(0.0, 1.0, 101)
gapmap = np.zeros((len(tv_g), len(es_g)))
for i, tv in enumerate(tv_g):
    for j, e in enumerate(es_g):
        gapmap[i, j] = indirect_gap(QAHModel(es=e, V=1.0, t=tv).h, 48)

# Step 4: panel (a) - quantised plateaus; panel (b) - where Eq. (5) holds.
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
ax = axs[0]
ax.plot(es_fine, kubo_fine, color=P.BLUE, lw=1.4, label=r"Kubo, Eq. (A2), $96\times96$ grid")
ax.step(es_fine, [eq8(e) for e in es_fine], where="mid", color=P.INK2, lw=0.9, ls="--",
        label="Eq. (8)")
ax.plot([r["es"] for r in rows], [r["minus_C_fhs"] for r in rows], "o", ms=5, mfc="none",
        mec=P.ORANGE, mew=1.2, label=r"$-C_{\rm FHS}$")
ax.plot([r["es"] for r in rows], [r["eq6"] for r in rows], "x", ms=5, color=P.INK,
        label="Eq. (6) quadrature")
for x0 in (0, 2, 4):
    ax.axvline(x0, color=P.GRID, lw=0.8, zorder=0)
ax.set_xlabel(r"$e_s$")
ax.set_ylabel(r"$2\pi\,\sigma_{xy}$  ($e^2/h$)")
ax.set_ylim(-1.35, 1.35)
ax.set_xlim(-1, 5)
ax.legend(loc="lower left", fontsize=7)
P.panel_label(ax, "(a)", x=-0.17)

ax = axs[1]
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
seq = LinearSegmentedColormap.from_list("seq", ["#eef4fc", P.BLUE, "#123a6b"])
gpos = np.where(gapmap > 1e-9, gapmap, np.nan)
ax.add_patch(plt.Rectangle((es_g[0], tv_g[0]), es_g[-1] - es_g[0], tv_g[-1] - tv_g[0],
                           color="#ecebe7", zorder=0))
im = ax.pcolormesh(es_g, tv_g, gpos, cmap=seq, shading="auto", vmin=0,
                   vmax=np.nanmax(gpos), rasterized=True, zorder=1)
# insulator boundary t_c/V(e_s): highest t/V with a positive indirect gap
tc = []
for j in range(len(es_g)):
    pos = np.where(gapmap[:, j] > 1e-9)[0]
    tc.append(tv_g[pos.max()] if len(pos) else np.nan)
ax.plot(es_g, tc, color=P.ORANGE, lw=1.6, zorder=3, label=r"boundary of Eq. (5)")
for x0 in (0, 2, 4):
    ax.axvline(x0, color=P.INK2, lw=0.7, ls=":", zorder=2)
ax.plot([0.5], [1 / 3], marker="*", color=P.ORANGE, mec=P.INK, mew=0.5, ms=10, ls="none",
        zorder=4, label=r"Fig. 2 ($t/V=1/3$)")
ax.set_xlabel(r"$e_s$")
ax.set_ylabel(r"$t/V$")
ax.set_xlim(es_g[0], es_g[-1])
ax.set_ylim(tv_g[0], tv_g[-1])
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label(r"indirect gap (units of $V$)")
ax.text(2.0, 0.83, "metal: Eq. (5) violated", ha="center", fontsize=7.5, color=P.INK)
ax.legend(loc="lower right", fontsize=7, frameon=True, facecolor="white", edgecolor="none",
          framealpha=0.9)
P.panel_label(ax, "(b)", x=-0.17)
fig.tight_layout()
P.save(fig, "eq8_qah_phase")

# Step 5: save figure, data and print the comparison table.
P.save_json({"table": rows, "es_fine": es_fine, "kubo_fine": kubo_fine,
             "tc_over_V": dict(es=es_g, tc=tc)}, "eq8_qah_phase")
print(f"{'es':>6} {'Eq8':>5} {'Kubo':>12} {'Eq6':>12} {'-n_lat':>8} {'-C':>8} {'gap':>6}")
for r in rows:
    print(f"{r['es']:6.2f} {r['eq8']:5.0f} {r['kubo']:12.8f} {r['eq6']:12.8f} "
          f"{r['minus_n_lattice']:8.4f} {r['minus_C_fhs']:8.4f} {r['gap']:6.3f}")
