"""Paper Fig. 2C (meron configurations of d^(k) near Gamma), the meron
half-integer vs the B-regularised integer, and the lattice phase diagram
(paper text below Eq. 7: sigma_xy = 0 for M/2B < 0, 1 for 0 < M/2B < 2).

Outputs: results/figures/fig2c_merons.{pdf,png}, results/figures/phase_diagram.{pdf,png},
         results/data/phase_diagram.csv, results/data/meron_N_of_K.csv

Paper:  B. A. Bernevig, T. L. Hughes and S.-C. Zhang, Science 314, 1757 (2006),
        doi:10.1126/science.1133734; arXiv:cond-mat/0611399 (with SOM)
Units:  energies in eV, lengths in Angstrom, k in 1/Angstrom, conductance in e^2/h.
"""
import _common  # noqa: F401
import numpy as np
import matplotlib.pyplot as plt

from bhz2006.kane import QuantumWell
from bhz2006.subbands import Subbands, TABLE_S1
from bhz2006.lattice import bhz_toy, PARITY
from bhz2006.topology import (skyrmion_number, eq7_integral, meron_number,
                              z2_parity, chern_fhs)
from bhz2006 import plotting as P


def main():
    P.setup()
    # Step 1: BHZ parameters (Lowdin) for the normal (58 A) and inverted (70 A) well.
    params = {d: Subbands(QuantumWell(d=d, h=1.0, Lb=120)).lowdin() for d in (58.0, 70.0)}

    # Step 2: panels A, B - texture of the unit vector d^(k) near Gamma: the
    #         in-plane part winds once, d^_z flips sign only in the inverted well.
    # ----------------------------------------------------- d-hat textures
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw=dict(wspace=0.45,
                            width_ratios=[1, 1, 1.25]))
    kk = np.linspace(-0.006, 0.006, 15)
    KX, KY = np.meshgrid(kk, kk, indexing="ij")
    for ax, d, lab in zip(axs[:2], (58.0, 70.0), "AB"):
        p = params[d]
        d1, d2 = p.A * KX, p.A * KY
        d3 = p.M - p.B * (KX ** 2 + KY ** 2)
        n = np.sqrt(d1 ** 2 + d2 ** 2 + d3 ** 2)
        col = P.CHAR_CMAP((1 - d3 / n) / 2)            # d3/|d| = +1 -> E1 (blue)
        ax.quiver(10 * KX, 10 * KY, d1 / n, d2 / n, color=col.reshape(-1, 4), scale=13,
                  width=0.012, headwidth=3.2, headlength=3.5, pivot="mid")
        ax.scatter(10 * KX, 10 * KY, c=col.reshape(-1, 4), s=6, lw=0)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$k_x$ (nm$^{-1}$)")
        if lab == "A":
            ax.set_ylabel(r"$k_y$ (nm$^{-1}$)")
        reg = "normal" if p.M > 0 else "inverted"
        ax.set_title(f"{d:g} \u00c5 ({reg})", fontsize=8)
        P.panel_label(ax, lab, x=-0.3 if lab == 'A' else -0.1)
    # Step 3: panel C - winding number N(K) inside |k| < K, with and without
    #         the B k^2 term (B = 0 gives the half-integer 'meron' of the paper).
    # N(K)
    ax = axs[2]
    K = np.logspace(-4, 0, 400)
    rows = [K]
    for d, c in zip((58.0, 70.0), (P.BLUE, P.RED)):
        p = params[d]
        N = meron_number(K, p.A, p.B, p.M)
        N0 = meron_number(K, p.A, 0.0, p.M)
        rows += [N, N0]
        ax.semilogx(K, N, color=c, label=f"{d:g} Å, with $B$")
        ax.semilogx(K, N0, color=c, ls="--", lw=1.1, label=f"{d:g} Å, $B=0$ (Dirac)")
    np.savetxt(f"{P.DATADIR}/meron_N_of_K.csv", np.column_stack(rows), delimiter=",",
               fmt="%.6g", header="K_invA,N58_withB,N58_B0,N70_withB,N70_B0")
    for y in (-1, -0.5, 0, 0.5, 1):
        ax.axhline(y, color=P.LIGHTGRAY, lw=0.5, zorder=0)
    ax.set_xlabel(r"cut-off $K$ (Å$^{-1}$)")
    ax.set_ylabel(r"$N(K)$ (winding inside $|k|<K$)")
    ax.set_ylim(-1.15, 1.15)
    ax.legend(fontsize=6.3, loc="lower left")
    P.panel_label(ax, "C", x=-0.3)
    P.save(fig, "fig2c_merons")

    # Step 4: lattice model (Eq. 6) versus M/2B: Hall conductance of one block
    #         (skyrmion number), Eq. (7) evaluated literally, Fu-Kane Z2 index and the
    #         gaps at the four TRIM; FHS Chern number as an independent check.
    # -------------------------------------------------- phase diagram
    B = -1.0
    ratios = np.linspace(-1, 5, 61) + 0.025      # avoid the exact gap closings
    out = []
    for r in ratios:
        m = bhz_toy(M=2 * B * r, B=B, A=1.0)
        sk = skyrmion_number(lambda kx, ky: m.dvec(kx, ky), nk=120)
        e7 = eq7_integral(lambda kx, ky: m.dvec(kx, ky), nk=200)
        nu, _ = z2_parity(m.H, PARITY, 2)
        gG = 2 * abs(m.dvec(0, 0)[2])
        gX = 2 * abs(m.dvec(np.pi, 0)[2])
        gM = 2 * abs(m.dvec(np.pi, np.pi)[2])
        out.append((r, -sk, e7, nu, gG, gX, gM))
    out = np.array(out)
    # FHS check at a few points (lower band of the upper block)
    fhs = [(r, chern_fhs(lambda kx, ky, m=bhz_toy(M=2 * B * r, B=B): m.h(kx, ky), [0], nk=36))
           for r in (-0.5, 1.0, 3.0, 4.5)]
    np.savetxt(f"{P.DATADIR}/phase_diagram.csv", out, delimiter=",", fmt="%.6g",
               header="M_over_2B,sigma_xy_upper_block(=-N),Eq7_literal,Z2,gap_Gamma,gap_X,gap_M")
    with open(f"{P.DATADIR}/phase_diagram_fhs.csv", "w") as fh:
        fh.write("M_over_2B,FHS_Chern_lower_band_upper_block\n")
        for r, c in fhs:
            fh.write(f"{r},{c:.6f}\n")
    # Step 5: phase-diagram figure.
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    ax.step(out[:, 0], out[:, 1], where="mid", color=P.BLUE, label=r"$\sigma_{xy}$ of $h(k)$ [$e^2/h$]")
    ax.step(out[:, 0], -out[:, 1], where="mid", color=P.ORANGE, ls="--",
            label=r"$\sigma_{xy}$ of $h^*(-k)$")
    ax.step(out[:, 0], out[:, 3], where="mid", color=P.AQUA, ls=":", lw=2, label=r"$Z_2$ index $\nu$")
    ax.plot(out[::4, 0], 2 * np.pi * out[::4, 2], "o", ms=3, mfc="none", mec=P.INK,
            label=r"$2\pi\times$ Eq. (7) as printed")
    for x in (0, 2, 4):
        ax.axvline(x, color=P.LIGHTGRAY, lw=0.6, zorder=0)
    ax.set_xlabel(r"$M/2B$")
    ax.set_ylabel("invariant")
    ax.set_ylim(-1.4, 1.6)
    ax.legend(fontsize=6.5, loc="lower left", ncol=1)
    P.panel_label(ax, "A", x=-0.17)
    ax = axs[1]
    ax.plot(out[:, 0], out[:, 4], color=P.BLUE, label=r"$\Gamma$")
    ax.plot(out[:, 0], out[:, 5], color=P.ORANGE, ls="--", label=r"$X=(\pi,0),(0,\pi)$")
    ax.plot(out[:, 0], out[:, 6], color=P.AQUA, ls=":", lw=2, label=r"$M=(\pi,\pi)$")
    ax.set_xlabel(r"$M/2B$")
    ax.set_ylabel(r"direct gap $2|d_3|$ ($|B|/a^2$)")
    ax.legend(fontsize=7)
    P.panel_label(ax, "B", x=-0.17)
    P.save(fig, "phase_diagram")
    print("Eq.7 literal at M/2B=1:", out[np.argmin(abs(out[:, 0] - 1)), 2], "1/2pi =", 1 / (2 * np.pi))
    print("FHS:", fhs)
    for d, p in TABLE_S1.items():
        print(f"Table S1 d={d}: M/2B = {p.M / (2 * p.B):.3e} A^-2 (a = 1 A)")


if __name__ == "__main__":
    main()
