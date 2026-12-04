"""Beyond the paper: the QSH phase is a Z2 phase, not a spin-Chern phase.

BHZ argue with the conserved block index ("spin") and Delta sigma^(s) = 2.
Real HgTe wells lack inversion symmetry (bulk inversion asymmetry, BIA),
which mixes the blocks; Koenig et al. (2008) estimate Delta = 1.6 meV.
Then neither the spin Chern number nor the Fu-Kane parity formula applies,
but the Z2 index from Wannier-centre flow does.

  (A) Wannier-centre flow, 70 A (Table S1), with BIA Delta = 1.6 meV
  (B) the same for 58 A
  (C) 70 A ribbon edge spectrum: BIA (TR-even) keeps the Kramers crossing,
      a uniform in-plane Zeeman term (TR-odd) opens an edge gap

Outputs: results/figures/z2_bia.{pdf,png}, results/data/z2_vs_bia.csv

Paper:  B. A. Bernevig, T. L. Hughes and S.-C. Zhang, Science 314, 1757 (2006),
        doi:10.1126/science.1133734; arXiv:cond-mat/0611399 (with SOM)
Units:  energies in eV, lengths in Angstrom, k in 1/Angstrom, conductance in e^2/h.
"""
import _common  # noqa: F401
import numpy as np
import matplotlib.pyplot as plt

from bhz2006.lattice import BHZLattice, INPLANE_ZEEMAN_E1
from bhz2006.subbands import TABLE_S1, KOENIG_2008_BIA
from bhz2006.topology import wannier_centers, z2_from_wcc
from bhz2006 import plotting as P

A_LAT = 40.0


def main():
    P.setup()
    fig, axs = plt.subplots(1, 3, figsize=(7.3, 2.6), gridspec_kw=dict(wspace=0.4))
    rows = []
    # Step 1: panels A, B - hybrid Wannier-centre flow with BIA = 1.6 meV;
    #         an odd number of crossings of a reference line means Z2 = 1.
    for ax, d, lab in zip(axs[:2], (70.0, 58.0), "AB"):
        m = BHZLattice.from_params(TABLE_S1[d], a=A_LAT, bia=KOENIG_2008_BIA)
        # dense kx grid near Gamma where the Berry curvature lives
        u = np.linspace(0, 1, 241)
        kxs = (np.pi / A_LAT) * (1e-6 + (1 - 2e-6) * u ** 2)
        _, wcc = wannier_centers(m.H, 2, nky=801, a=A_LAT, kxs=kxs)
        nu, traj = z2_from_wcc(kxs, wcc)
        x = kxs * 10
        for b, c in zip(range(2), (P.BLUE, P.ORANGE)):
            ax.plot(x, traj[:, b] % 1.0, "o", ms=2.2, color=c,
                    label=f"centre {b + 1}" if lab == "A" else None)
        ax.axhline(0.413, color=P.GRAY, lw=0.7, ls="--", label="reference line" if lab == "A" else None)
        ax.set_xscale("function", functions=(lambda v: np.sqrt(np.clip(v, 0, None)), np.square))
        ax.set_xlim(0, 10 * np.pi / A_LAT)
        ax.set_xticks([0, 0.02, 0.1, 0.3, 0.785])
        ax.set_xticklabels(["0", "0.02", "0.1", "0.3", r"$\pi/a$"], fontsize=6.5)
        ax.set_xlabel(r"$k_x$ (nm$^{-1}$, $\sqrt{\ }$ scale)")
        ax.set_ylabel(r"Wannier centre $\bar{y}/a$")
        ax.set_ylim(0, 1)
        ax.set_title(f"{d:g} Å, BIA {1e3 * KOENIG_2008_BIA:.1f} meV:  $Z_2$ = {nu}", fontsize=8)
        P.panel_label(ax, lab, x=-0.3)
        rows.append((d, KOENIG_2008_BIA, nu))
    axs[0].legend(fontsize=6, loc="upper right")
    # Step 2: Z2 for stronger BIA (0, 5, 20 meV) at both widths.
    # Z2 for a few larger BIA strengths (coarser grid)
    for d in (70.0, 58.0):
        for bia in (0.0, 0.005, 0.02):
            m = BHZLattice.from_params(TABLE_S1[d], a=A_LAT, bia=bia)
            kx2 = (np.pi / A_LAT) * (1e-6 + (1 - 2e-6) * np.linspace(0, 1, 241) ** 2)
            _, wcc2 = wannier_centers(m.H, 2, nky=801, a=A_LAT, kxs=kx2)
            nu, _ = z2_from_wcc(kx2, wcc2)
            rows.append((d, bia, nu))
    with open(f"{P.DATADIR}/z2_vs_bia.csv", "w") as fh:
        fh.write("d_A,BIA_eV,Z2\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]}\n")
    print(open(f"{P.DATADIR}/z2_vs_bia.csv").read())

    # Step 3: panel C - edge spectrum: BIA (TR-even) keeps the Kramers crossing,
    #         an in-plane Zeeman field (TR-odd) gaps it.
    # ribbon: BIA vs in-plane Zeeman
    with open(f"{P.DATADIR}/edge_gap_bia_zeeman.csv", "w") as fh:
        fh.write("case,edge_gap_at_kx0_meV (Ny=140, a=40 A)\n")
    ax = axs[2]
    Ny = 140
    kxs = np.linspace(-0.004, 0.004, 161)
    base = TABLE_S1[70.0]
    for label, kw, col in [("BIA 1.6 meV\n(TR-even)", dict(bia=KOENIG_2008_BIA), P.AQUA),
                           ("in-plane Zeeman\n2 meV (TR-odd)", dict(), P.ORANGE)]:
        m = BHZLattice.from_params(base, a=A_LAT, **kw)
        Es = []
        for kx in kxs:
            H = m.ribbon(kx, Ny)
            if "Zeeman" in label:
                H = H + np.kron(np.eye(Ny), 0.002 * INPLANE_ZEEMAN_E1)
            w = np.linalg.eigvalsh(H)
            Es.append(np.sort(w[np.argsort(np.abs(w - base.C))[:4]]))
        Es = np.array(Es) - base.C
        for b in range(4):
            ax.plot(10 * kxs, 1e3 * Es[:, b], color=col, lw=1.3, ls="-" if label.startswith("BIA") else "--",
                    label=label if b == 0 else None)
        i0 = np.argmin(np.abs(kxs))                    # Kramers point kx = 0
        gap = 1e3 * (Es[i0, 2] - Es[i0, 1])
        print(f"{label}: edge gap {gap:.3f} meV")
        with open(f"{P.DATADIR}/edge_gap_bia_zeeman.csv", "a") as fh:
            fh.write(f"{label.replace(chr(10), ' ')},{gap:.4f}\n")
    ax.set_xlabel(r"$k_x$ (nm$^{-1}$)")
    ax.set_ylabel(r"$E-C$ (meV)")
    ax.set_ylim(-4, 4)
    ax.set_xlim(-0.045, 0.045)
    ax.legend(fontsize=5.8, loc="upper left", handlelength=1.5)
    ax.set_title("70 Å ribbon, edge states", fontsize=8)
    P.panel_label(ax, "C", x=-0.3)
    P.save(fig, "z2_bia")


if __name__ == "__main__":
    main()
