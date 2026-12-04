"""Paper Fig. 1: (A) bulk bands of HgTe and CdTe near Gamma (8-band Kane model);
(B) band-edge profile of the quantum well with the E1/H1 levels in the normal
(d = 40 A) and inverted (d = 70 A) regimes.

Outputs: results/figures/fig1_bulk_bands.{pdf,png}, results/data/fig1_bulk_bands.csv

Paper:  B. A. Bernevig, T. L. Hughes and S.-C. Zhang, Science 314, 1757 (2006),
        doi:10.1126/science.1133734; arXiv:cond-mat/0611399 (with SOM)
Units:  energies in eV, lengths in Angstrom, k in 1/Angstrom, conductance in e^2/h.
"""
import _common  # noqa: F401
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from bhz2006.kane import bulk_bands, IDX_G6, IDX_G8, IDX_G7
from bhz2006.materials import HGTE, CDTE, BARRIER
from bhz2006.subbands import k0_levels
from bhz2006 import plotting as P


# Helper: plot one material's 8-band bulk dispersion along k_x, colouring each
# segment by its orbital character (blue = Gamma6, red = Gamma8, grey = Gamma7).
def band_lines(ax, mat, ks):
    kpts = np.column_stack([ks, 0 * ks, 0 * ks])
    E, V = bulk_bands(kpts, mat, return_vecs=True)
    rows = []
    for n in range(0, 8, 2):              # Kramers pairs: plot one of each
        w6 = (np.abs(V[:, IDX_G6, n]) ** 2).sum(1) + (np.abs(V[:, IDX_G6, n + 1]) ** 2).sum(1)
        w8 = (np.abs(V[:, IDX_G8, n]) ** 2).sum(1) + (np.abs(V[:, IDX_G8, n + 1]) ** 2).sum(1)
        w7 = (np.abs(V[:, IDX_G7, n]) ** 2).sum(1) + (np.abs(V[:, IDX_G7, n + 1]) ** 2).sum(1)
        x = ks * 10                        # 1/nm
        y = E[:, n]
        seg = np.stack([np.column_stack([x[:-1], y[:-1]]), np.column_stack([x[1:], y[1:]])], 1)
        frac = (w8 / (w6 + w8 + 1e-12))[:-1]
        cols = P.CHAR_CMAP(frac)
        g7 = (w7 / 2)[:-1] > 0.5
        cols[g7] = plt.matplotlib.colors.to_rgba(P.GRAY)
        ax.add_collection(LineCollection(seg, colors=cols, linewidths=1.8))
        for kk, ee, a, b, c in zip(x, y, w6 / 2, w8 / 2, w7 / 2):
            rows.append((mat.name, n // 2, kk, ee, a, b, c))
    return rows, E


def main():
    P.setup()
    # Step 1: k grid  (-1 .. 1 nm^-1, as in the paper's Fig. 1A).
    ks = np.linspace(-0.1, 0.1, 401)        # 1/A  ->  -1 .. 1 nm^-1
    fig = plt.figure(figsize=(7.0, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.38, wspace=0.14)
    rows = []
    # Step 2: panel A - bulk bands of HgTe (inverted: Gamma6 below Gamma8)
    #         and CdTe (normal).
    for j, mat in enumerate([HGTE, CDTE]):
        ax = fig.add_subplot(gs[0, j])
        r, E = band_lines(ax, mat, ks)
        rows += r
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1.5, 1.5)
        ax.set_xlabel(r"$k_x$ (nm$^{-1}$)")
        ax.set_title(mat.name, color=P.INK)
        if j == 0:
            ax.set_ylabel("E (eV)")
            P.panel_label(ax, "A")
        else:
            ax.set_yticklabels([])
        lab = {"G6": mat.Ec, "G8": mat.Ev, "G7": mat.Eso}
        for name, e in lab.items():
            sub = name[1]
            ax.text(0.05, e + 0.06, rf"$\Gamma_{sub}$", fontsize=9, color=P.INK)
        ax.axhline(0, color=P.LIGHTGRAY, lw=0.5, zorder=0)
    # Step 3: panel B - band-edge profile of the well with the E1/H1 levels
    #         computed by the exact 8-band model, d = 40 A (normal) and 70 A (inverted).
    # ---------------------------------------------------------- panel B
    for j, d in enumerate([40.0, 70.0]):
        ax = fig.add_subplot(gs[1, j])
        e1, h1 = k0_levels(d)
        z = np.linspace(-120, 120, 961)
        inw = np.abs(z) < d / 2
        Ec = np.where(inw, HGTE.Ec, BARRIER.Ec)
        Ev = np.where(inw, HGTE.Ev, BARRIER.Ev)
        ax.plot(z, Ec, color=P.BLUE, lw=1.6)
        ax.plot(z, Ev, color=P.RED, lw=1.6)
        ax.hlines(e1, -d / 2, d / 2, color=P.BLUE, ls="--", lw=1.4)
        ax.hlines(h1, -d / 2, d / 2, color=P.RED, ls="--", lw=1.4)
        ax.text(d / 2 + 4, e1, "E1", color=P.INK, va="center", fontsize=8)
        ax.text(-d / 2 - 4, h1, "H1", color=P.INK, va="center", ha="right", fontsize=8)
        ax.text(112, BARRIER.Ec + 0.03, r"$\Gamma_6$", fontsize=8, ha="right")
        ax.text(112, BARRIER.Ev - 0.1, r"$\Gamma_8$", fontsize=8, ha="right")
        ax.text(0, 0.64, "HgTe", ha="center", fontsize=8)
        ax.text(-75, 0.2, "barrier", ha="center", fontsize=7, color=P.GRAY)
        ax.text(75, 0.2, "barrier", ha="center", fontsize=7, color=P.GRAY)
        ax.set_ylim(-0.55, 0.75)
        ax.set_xlabel("z (Å)")
        reg = "normal: E1 > H1" if e1 > h1 else "inverted: H1 > E1"
        ax.set_title(f"d = {d:.0f} Å  ({reg})")
        if j == 0:
            ax.set_ylabel("E (eV)")
            P.panel_label(ax, "B")
        else:
            ax.set_yticklabels([])
    # Step 4: save the figure and the band data with orbital weights.
    P.save(fig, "fig1_bulk_bands")
    np.savetxt(f"{P.DATADIR}/fig1_bulk_bands.csv", np.array([r[1:] for r in rows]),
               delimiter=",", header="band_pair,k_nm^-1,E_eV,w_G6,w_G8,w_G7 (rows: HgTe then CdTe)",
               fmt="%.6g")


if __name__ == "__main__":
    main()
