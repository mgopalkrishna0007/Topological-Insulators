"""
overview_figure.py - one-glance summary of the paper's main results
==================================================================

Paper:  B. A. Bernevig, T. L. Hughes and S.-C. Zhang, Science 314, 1757 (2006),
        doi:10.1126/science.1133734

A 2 x 2 panel figure used at the top of the README:

  (a) Band inversion (paper Fig. 2A): E1 and H1 at k = 0 versus well width d
      from the exact 8-band Kane model, with the published curve; they cross
      at the critical thickness d_c.
  (b) Helical edge states (paper text): ribbon spectrum of the BHZ lattice
      model at d = 70 Å (inverted); on one edge the two blocks ("spins")
      counter-propagate.
  (c) Transport (paper Fig. 3B): two-terminal conductance G_LR versus Fermi
      energy; 2e^2/h plateau for 70 Å, zero for 58 Å.
  (d) Topology (paper Eq. 6): Hall conductance of one block and Z2 index of
      the lattice model versus M/2B.

Everything is read from results/data/ (run scripts/run_all.py first).
"""
import _common  # noqa: F401
import os

import numpy as np
import matplotlib.pyplot as plt

from bhz2006 import plotting as P


def load(name, **kw):
    return np.loadtxt(os.path.join(P.DATADIR, name), delimiter=",", **kw)


def main():
    P.setup()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8), gridspec_kw=dict(hspace=0.48, wspace=0.32))

    # --------------------------------------------------------------------
    # Step 1 - panel (a): E1/H1 versus d and the critical thickness.
    # --------------------------------------------------------------------
    ax = axs[0, 0]
    lv = load("fig2a_levels_vs_d.csv")                 # d, E1_8, H1_8, ...
    de = load("digitized/fig2a_E1.csv", skiprows=1)
    dh = load("digitized/fig2a_H1.csv", skiprows=1)
    dc = float([l.split(",")[1] for l in open(os.path.join(P.DATADIR, "critical_thickness.csv"))
                if l.startswith("exact 8-band")][0])
    ax.axvspan(40, dc, color=P.BLUE, alpha=0.06, lw=0)
    ax.axvspan(dc, 85, color=P.RED, alpha=0.06, lw=0)
    ax.plot(lv[:, 0], 1e3 * lv[:, 1], color=P.BLUE, label="E1 (8-band k·p)")
    ax.plot(lv[:, 0], 1e3 * lv[:, 2], color=P.RED, label="H1 (8-band k·p)")
    ax.plot(de[::40, 0], 1e3 * de[::40, 1], "o", ms=3, mfc="none", mec=P.INK, mew=0.7,
            label="paper Fig. 2A")
    ax.plot(dh[::40, 0], 1e3 * dh[::40, 1], "o", ms=3, mfc="none", mec=P.INK, mew=0.7)
    ax.axvline(dc, color=P.GRAY, lw=0.8, ls="--")
    ax.text(dc - 1.0, 12, rf"$d_c={dc:.1f}$ Å", fontsize=7.5, color=P.INK, rotation=90, ha="right")
    ax.text(42, -66, "normal", fontsize=8, color=P.BLUE)
    ax.text(dc + 1.5, -66, "inverted (QSH)", fontsize=8, color=P.RED)
    ax.set_xlim(40, 85)
    ax.set_ylim(-70, 65)
    ax.set_xlabel("well width $d$ (Å)")
    ax.set_ylabel(r"subband energy at $k=0$ (meV)")
    ax.set_title("band inversion in HgTe wells (Fig. 2A)", fontsize=8.5)
    ax.legend(fontsize=6.5, loc="upper right")
    P.panel_label(ax, "a", x=-0.25)

    # --------------------------------------------------------------------
    # Step 2 - panel (b): helical edge states of the 70 Å ribbon.
    #   Columns: kx, E-C, edge polarisation (top - bottom), upper-block weight.
    # --------------------------------------------------------------------
    ax = axs[0, 1]
    es = load("edge_states_70.csv")
    k, E, pol, up = 10 * es[:, 0], 1e3 * es[:, 1], es[:, 2], es[:, 3]
    bulk = np.abs(pol) < 0.6
    ax.scatter(k[bulk], E[bulk], s=1.0, color=P.LIGHTGRAY, lw=0)
    for sel, col, lab in (((pol > 0.6) & (up > 0.5), P.ORANGE, "top edge, block +"),
                          ((pol > 0.6) & (up < 0.5), P.VIOLET, "top edge, block −")):
        ax.scatter(k[sel], E[sel], s=6, color=col, lw=0, label=lab)
    ax.set_xlim(-0.12, 0.12)
    ax.set_ylim(-25, 25)
    ax.set_xlabel(r"$k_x$ (nm$^{-1}$)")
    ax.set_ylabel(r"$E-C$ (meV)")
    ax.set_title("70 Å ribbon: helical edge states", fontsize=8.5)
    ax.legend(fontsize=6.5, loc="lower left", markerscale=1.6, handletextpad=0.2, frameon=True,
              facecolor="white", edgecolor="none", framealpha=0.95)
    P.panel_label(ax, "b", x=-0.2)

    # --------------------------------------------------------------------
    # Step 3 - panel (c): two-terminal conductance (Fig. 3B).
    # --------------------------------------------------------------------
    ax = axs[1, 0]
    tt = load("fig3_two_terminal.csv")
    ax.axhline(2, color=P.LIGHTGRAY, lw=0.6, zorder=0)
    ax.plot(1e3 * tt[:, 0], tt[:, 1], color=P.BLUE, label="58 Å (normal)")
    ax.plot(1e3 * tt[:, 0], tt[:, 2], color=P.RED, label="70 Å (inverted)")
    ax.text(0, 2.35, r"$2e^2/h$", ha="center", fontsize=8, color=P.RED)
    ax.set_xlim(-25, 25)
    ax.set_ylim(-0.2, 7)
    ax.set_xlabel(r"Fermi energy $E_F-C$ (meV)")
    ax.set_ylabel(r"$G_{LR}$ ($e^2/h$)")
    ax.set_title("two-terminal conductance (Fig. 3B)", fontsize=8.5)
    ax.legend(fontsize=6.5, loc="upper center")
    P.panel_label(ax, "c", x=-0.25)

    # --------------------------------------------------------------------
    # Step 4 - panel (d): lattice phase diagram (Eq. 6).
    # --------------------------------------------------------------------
    ax = axs[1, 1]
    pd = load("phase_diagram.csv")                     # r, sigma, Eq7, Z2, ...
    for lo, hi in ((0, 2), (2, 4)):
        ax.axvspan(lo, hi, color=P.AQUA, alpha=0.07, lw=0)
    ax.step(pd[:, 0], pd[:, 1], where="mid", color=P.BLUE, label=r"$\sigma_{xy}$ of block $h(\mathbf{k})$")
    ax.step(pd[:, 0], -pd[:, 1], where="mid", color=P.ORANGE, ls="--", label=r"block $h^*(-\mathbf{k})$")
    ax.step(pd[:, 0], pd[:, 3], where="mid", color=P.AQUA, ls=":", lw=2.2, label=r"$Z_2$ index")
    ax.text(1, -1.3, "QSH", ha="center", fontsize=8, color=P.INK)
    ax.set_xlim(-1, 5)
    ax.set_ylim(-1.5, 2.4)
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(r"$M/2B$")
    ax.set_ylabel(r"invariant ($\sigma_{xy}$ in $e^2/h$)")
    ax.set_title("lattice model, Eq. (6): topology", fontsize=8.5)
    ax.legend(fontsize=6.3, loc="upper center", ncol=2, columnspacing=0.8)
    P.panel_label(ax, "d", x=-0.2)

    P.save(fig, "overview")


if __name__ == "__main__":
    main()
