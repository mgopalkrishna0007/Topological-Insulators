"""Helical edge states of the BHZ lattice model (paper Eq. 6) with the
parameters of SOM Table S1: none for d = 58 A (normal), one Kramers pair per
edge for d = 70 A (inverted).

Lattice constant a = 20 A (M a^2/2B = 0.081 at 70 A, deep in 0 < M/2B < 2).
Ribbon: periodic along x, Ny sites along y.

Outputs: results/figures/edge_states.{pdf,png}, results/data/edge_states_<d>.csv

Paper:  B. A. Bernevig, T. L. Hughes and S.-C. Zhang, Science 314, 1757 (2006),
        doi:10.1126/science.1133734; arXiv:cond-mat/0611399 (with SOM)
Units:  energies in eV, lengths in Angstrom, k in 1/Angstrom, conductance in e^2/h.
"""
import _common  # noqa: F401
import numpy as np
import matplotlib.pyplot as plt

from bhz2006.lattice import BHZLattice
from bhz2006.subbands import TABLE_S1
from bhz2006 import plotting as P

A_LAT = 20.0
NY = 150


# Helper: ribbon spectrum with, for every state, its edge polarisation
# (top - bottom weight) and its weight in the upper block.
def ribbon_bands(model, kxs, Ny):
    E, top, blk = [], [], []
    y = np.arange(Ny)
    for kx in kxs:
        w, v = np.linalg.eigh(model.ribbon(kx, Ny))
        dens = np.abs(v.reshape(Ny, 4, -1)) ** 2
        py = dens.sum(1)
        pup = dens[:, :2].sum((0, 1))
        top.append((py * (y[:, None] > Ny - Ny // 6)).sum(0) - (py * (y[:, None] < Ny // 6)).sum(0))
        blk.append(pup)
        E.append(w)
    return np.array(E), np.array(top), np.array(blk)


def main():
    P.setup()
    # Step 1: k_x grid near Gamma.
    kxs = np.linspace(-0.012, 0.012, 121)          # 1/A
    fig, axs = plt.subplots(1, 3, figsize=(7.3, 2.7), gridspec_kw=dict(wspace=0.35,
                            width_ratios=[1, 1, 0.9]))
    # Step 2: panels A, B - ribbon spectra for 58 A (gapped) and 70 A (helical
    #         edge states, coloured by block = 'spin').
    for ax, d, lab in zip(axs[:2], (58.0, 70.0), "AB"):
        m = BHZLattice.from_params(TABLE_S1[d], a=A_LAT)
        E, top, up = ribbon_bands(m, kxs, NY)
        E = E - TABLE_S1[d].C                     # measure from the gap centre
        keep = np.abs(E.ravel()) < 0.04
        np.savetxt(f"{P.DATADIR}/edge_states_{d:g}.csv",
                   np.column_stack([np.repeat(kxs, E.shape[1]), E.ravel(), top.ravel(),
                                    up.ravel()])[keep],
                   delimiter=",", fmt="%.6g",
                   header="kx_invA,E_minus_C_eV,edge_polarisation(top-bottom),w_upper_block")
        sel = np.abs(E) < 0.04
        K = np.repeat(kxs[:, None], E.shape[1], 1)
        edge = np.abs(top) > 0.6
        ax.scatter(10 * K[sel & ~edge], 1e3 * E[sel & ~edge], s=1.2, color=P.LIGHTGRAY, lw=0)
        # edge states: colour by block (spin), marker by edge
        for cond, col, lbl in [((top > 0.6) & (up > 0.5), P.ORANGE, "top edge, block +"),
                               ((top > 0.6) & (up < 0.5), P.VIOLET, "top edge, block −")]:
            c = cond & sel
            ax.scatter(10 * K[c], 1e3 * E[c], s=8, color=col, lw=0, label=lbl if d == 70 else None)
        p = TABLE_S1[d]
        ax.set_title(f"d = {d:g} Å: M = {1e3 * p.M:+.2f} meV", fontsize=8)
        ax.set_xlabel(r"$k_x$ (nm$^{-1}$)")
        ax.set_ylim(-25, 25)
        ax.set_xlim(10 * kxs[0], 10 * kxs[-1])
        if lab == "A":
            ax.set_ylabel(r"$E-C$ (meV)")
        P.panel_label(ax, lab, x=-0.22)
    axs[1].legend(fontsize=6.2, loc="lower left", handletextpad=0.2, markerscale=1.5)
    # Step 3: panel C - edge-state wave functions at E = C, k_x -> 0+.
    # wave function of the edge states at E ~ 0, kx -> 0+ (70 A)
    ax = axs[2]
    m = BHZLattice.from_params(TABLE_S1[70.0], a=A_LAT)
    kx = 0.0015
    w, v = np.linalg.eigh(m.ribbon(kx, NY))
    idx = np.argsort(np.abs(w - TABLE_S1[70.0].C))[:4]
    y = np.arange(NY) * A_LAT / 10
    for j, i in enumerate(sorted(idx, key=lambda i: w[i])):
        f = np.abs(v[:, i].reshape(NY, 4)) ** 2
        pu = f[:, :2].sum(1)
        pd = f[:, 2:].sum(1)
        blkp = pu.sum() > 0.5
        dens = pu if blkp else pd
        ax.plot(y, dens, color=P.ORANGE if blkp else P.VIOLET, lw=1.2,
                ls="-" if j % 2 == 0 else "--")
    ax.set_xlabel("y (nm)")
    ax.set_ylabel(r"$|\psi(y)|^2$")
    ax.set_title(r"70 Å edge states, $k_x\to0^+$", fontsize=8)
    ax.text(0.5, 0.9, "orange: block +\nviolet: block −", transform=ax.transAxes,
            ha="center", va="top", fontsize=6.5)
    P.panel_label(ax, "C", x=-0.25)
    P.save(fig, "edge_states")
    # decay length
    f = np.abs(v[:, idx[0]].reshape(NY, 4)) ** 2
    print("edge state energies near C (meV):", np.round(1e3 * np.sort(w[idx]), 3))


if __name__ == "__main__":
    main()
