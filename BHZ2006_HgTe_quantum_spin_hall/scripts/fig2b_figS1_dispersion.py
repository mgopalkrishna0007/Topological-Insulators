"""SOM Fig. 1 (E1/H1 dispersions for d = 40, 63.5, 70 A) and paper Fig. 2B
(the same dispersions as cones coloured by E1/H1 character).

The exact 8-band subband dispersion is computed along k_x (the warping between
[100] and [110] is checked and reported).  The two bands adiabatically
connected to E1 and H1 at k = 0 are followed by maximum subspace overlap.

Outputs: results/figures/figS1_dispersion.{pdf,png}, results/figures/fig2b_cones.{pdf,png},
         results/data/dispersion_<d>.csv, results/data/warping.csv

Paper:  B. A. Bernevig, T. L. Hughes and S.-C. Zhang, Science 314, 1757 (2006),
        doi:10.1126/science.1133734; arXiv:cond-mat/0611399 (with SOM)
Units:  energies in eV, lengths in Angstrom, k in 1/Angstrom, conductance in e^2/h.
"""
import _common  # noqa: F401
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse.linalg as spla

from bhz2006.kane import QuantumWell
from bhz2006.subbands import Subbands, TABLE_S1
from bhz2006 import plotting as P

THICK = [40.0, 63.5, 70.0]


# Helper: exact 8-band subband dispersion, following the E1- and H1-like
# Kramers pairs from k = 0 by maximum subspace overlap.
def tracked(sb, ks, direction=(1.0, 0.0), nev=16):
    """Follow the E1-like and H1-like Kramers pairs from k = 0."""
    ux, uy = np.asarray(direction) / np.linalg.norm(direction)
    Bm = sb.basis
    prev = {"E1": Bm[:, [0, 2]], "H1": Bm[:, [1, 3]]}
    out = {n: [] for n in prev}
    center = 0.5 * (sb.k0["E1"] + sb.k0["H1"])
    for k in ks:
        H = sb.qw.hamiltonian(k * ux, k * uy)
        w, v = spla.eigsh(H, k=nev, sigma=center, which="LM")
        o = np.argsort(w)
        w, v = w[o], v[:, o]
        pairs = [(w[2 * i:2 * i + 2].mean(), v[:, 2 * i:2 * i + 2]) for i in range(nev // 2)]
        taken = set()
        for name in ("E1", "H1"):
            ov = [np.linalg.norm(prev[name].conj().T @ vv) ** 2 if i not in taken else -1
                  for i, (_, vv) in enumerate(pairs)]
            i = int(np.argmax(ov))
            taken.add(i)
            e, vv = pairs[i]
            pr = np.abs(Bm.conj().T @ vv) ** 2
            fE = (pr[0] + pr[2]).sum() / pr.sum()
            out[name].append((k, e, fE, pr.sum() / 2))
            prev[name] = vv
    return {n: np.array(v) for n, v in out.items()}


def main():
    P.setup()
    # Step 1: dispersions for d = 40, 63.5, 70 A along [100], plus a [110]
    #         comparison to quantify the (small) warping.
    ks = np.linspace(0, 0.04, 81)                    # up to 0.4 nm^-1 (SOM Fig. 1)
    res, sbs = {}, {}
    warp = []
    for d in THICK:
        sb = Subbands(QuantumWell(d=d, h=1.0, Lb=120))
        sbs[d] = sb
        res[d] = tracked(sb, ks)
        r110 = tracked(sb, ks[::10], direction=(1.0, 1.0))
        for name in ("E1", "H1"):
            dE = np.abs(r110[name][:, 1] - res[d][name][::10, 1]).max()
            warp.append((d, name, 1e3 * dE))
        np.savetxt(f"{P.DATADIR}/dispersion_{d:g}.csv",
                   np.column_stack([ks, res[d]["E1"][:, 1:], res[d]["H1"][:, 1:]]),
                   delimiter=",", fmt="%.6g",
                   header="k_invA,E_E1branch,fE1_E1branch,wtot_E1branch,E_H1branch,fE1_H1branch,wtot_H1branch")
    with open(f"{P.DATADIR}/warping.csv", "w") as fh:
        fh.write("d_A,branch,max|E[110]-E[100]|_meV_for_k<=0.04\n")
        for row in warp:
            fh.write(f"{row[0]},{row[1]},{row[2]:.3f}\n")
    print(open(f"{P.DATADIR}/warping.csv").read())

    # Step 2: SOM Fig. 1 - exact bands coloured by E1/H1 character, compared
    #         with the BHZ model (Lowdin parameters and paper Table S1).
    # ------------------------------------------------------ SOM Fig. 1
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True,
                            gridspec_kw=dict(wspace=0.08))
    for ax, d, lab in zip(axs, THICK, "ABC"):
        r = res[d]
        for name in ("E1", "H1"):
            k, e, fE, wt = r[name].T
            ax.scatter(10 * k, e, c=P.CHAR_CMAP(1 - fE), s=6, lw=0, zorder=3)
        lo = sbs[d].lowdin()
        up, dn = lo.bands(ks)
        ax.plot(10 * ks, up, color=P.GRAY, lw=0.9, ls="--", zorder=2)
        ax.plot(10 * ks, dn, color=P.GRAY, lw=0.9, ls="--", zorder=2,
                label="BHZ model, Löwdin" if d == 40 else None)
        if d in TABLE_S1:
            up, dn = TABLE_S1[d].bands(ks)
            ax.plot(10 * ks, up, color=P.INK, lw=0.9, ls=":")
            ax.plot(10 * ks, dn, color=P.INK, lw=0.9, ls=":", label="BHZ model, Table S1")
        ax.axhline(0, color=P.LIGHTGRAY, lw=0.5, zorder=0)
        ax.set_xlim(0, 0.4)
        ax.set_ylim(-0.15, 0.15)
        ax.set_xlabel(r"$k$ (nm$^{-1}$)")
        ax.set_title(f"d = {d:g} Å")
        P.panel_label(ax, lab, x=-0.05)
        # direct labels for the branches
        for name in ("E1", "H1"):
            e0 = r[name][0, 1]
            ax.text(0.012, e0 + (0.012 if e0 == max(r["E1"][0, 1], r["H1"][0, 1]) else -0.02),
                    name, fontsize=7.5, color=P.INK)
    axs[0].set_ylabel("E (eV)")
    axs[0].legend(loc="lower left", fontsize=6.5)
    axs[2].legend(loc="lower left", fontsize=6.5)
    sm = plt.cm.ScalarMappable(cmap=P.CHAR_CMAP)
    cb = fig.colorbar(sm, ax=axs, fraction=0.025, pad=0.02, ticks=[0, 0.5, 1])
    cb.ax.set_yticklabels(["E1", "mixed", "H1"], fontsize=7)
    P.save(fig, "figS1_dispersion")

    # Step 3: paper Fig. 2B - the same bands as rotationally symmetric cones.
    # ------------------------------------------------------ Fig. 2B cones
    fig = plt.figure(figsize=(7.2, 2.6))
    kmax = 0.03
    sel = ks <= kmax + 1e-12
    phi = np.linspace(0, 2 * np.pi, 61)
    for j, d in enumerate(THICK):
        ax = fig.add_subplot(1, 3, j + 1, projection="3d")
        r = res[d]
        for name in ("E1", "H1"):
            k, e, fE, wt = r[name][sel].T
            K, PH = np.meshgrid(k, phi, indexing="ij")
            X, Y = 10 * K * np.cos(PH), 10 * K * np.sin(PH)
            Z = np.repeat(e[:, None], len(phi), 1)
            C = P.CHAR_CMAP(np.repeat((1 - fE)[:, None], len(phi), 1))
            ax.plot_surface(X, Y, Z, facecolors=C, rstride=1, cstride=1, lw=0,
                            antialiased=False, shade=False)
        ax.set_title(f"d = {d:g} Å", y=0.98)
        ax.set_zlim(-0.12, 0.12)
        ax.set_xticks([-0.3, 0, 0.3])
        ax.set_yticks([-0.3, 0, 0.3])
        ax.set_zticks([-0.1, 0, 0.1])
        ax.tick_params(labelsize=6, pad=0)
        ax.set_xlabel(r"$k_x$ (nm$^{-1}$)", fontsize=7, labelpad=-4)
        ax.set_ylabel(r"$k_y$", fontsize=7, labelpad=-4)
        if j == 0:
            ax.set_zlabel("E (eV)", fontsize=7, labelpad=-2)
        ax.view_init(elev=12, azim=-60)
    fig.subplots_adjust(wspace=0.0, left=0.0, right=1.0)
    P.save(fig, "fig2b_cones")


if __name__ == "__main__":
    main()
