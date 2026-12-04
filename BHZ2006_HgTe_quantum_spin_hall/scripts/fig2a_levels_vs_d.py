"""Paper Fig. 2A: E1 and H1 at k_par = 0 versus well width d, and the critical
thickness d_c, computed four ways:

  * exact 8-band envelope-function k.p (finite differences, Burt-Foreman)
  * exact 6-band (split-off band dropped, as in the SOM)
  * the SOM's analytic equations (single-exponential ansatz, Eqs. 9-15)
  * the curve digitised from the published figure

Outputs: results/figures/fig2a_levels_vs_d.{pdf,png}, results/data/fig2a_levels_vs_d.csv,
         results/data/critical_thickness.csv

Paper:  B. A. Bernevig, T. L. Hughes and S.-C. Zhang, Science 314, 1757 (2006),
        doi:10.1126/science.1133734; arXiv:cond-mat/0611399 (with SOM)
Units:  energies in eV, lengths in Angstrom, k in 1/Angstrom, conductance in e^2/h.
"""
import _common  # noqa: F401
import numpy as np
import matplotlib.pyplot as plt

from bhz2006.subbands import k0_levels, critical_thickness, TABLE_S1, KOENIG_2008
from bhz2006.som_analytic import e1_energy, h1_energy
from bhz2006 import plotting as P


def main():
    P.setup()
    # Step 1: E1 and H1 at k = 0 versus d: exact 8-band, exact 6-band and the
    #         SOM analytic equations; plus the curves digitised from the paper.
    ds = np.arange(40.0, 85.01, 1.0)
    L8 = np.array([k0_levels(d, 8) for d in ds])
    L6 = np.array([k0_levels(d, 6) for d in ds])
    som_e1 = np.array([e1_energy(d, A_mode="kane") for d in ds])
    som_h1 = np.array([h1_energy(d) for d in ds])
    dig_e = np.loadtxt(f"{P.DATADIR}/digitized/fig2a_E1.csv", delimiter=",", skiprows=1)
    dig_h = np.loadtxt(f"{P.DATADIR}/digitized/fig2a_H1.csv", delimiter=",", skiprows=1)

    # Step 2: critical thickness d_c (E1 = H1) for every method, and the d_c
    #         implied by the paper's own Table S1 (linear interpolation of M).
    dc8, e8 = critical_thickness(lambda d: k0_levels(d, 8))
    dc6, e6 = critical_thickness(lambda d: k0_levels(d, 6))
    dcs, es = critical_thickness(lambda d: (e1_energy(d, A_mode="kane"), h1_energy(d)), 55, 80)
    dd = np.linspace(41, 77, 4000)
    f = np.interp(dd, dig_e[:, 0], dig_e[:, 1]) - np.interp(dd, dig_h[:, 0], dig_h[:, 1])
    i = np.where(np.diff(np.sign(f)))[0][0]
    dcp = dd[i]
    ep = np.interp(dcp, dig_h[:, 0], dig_h[:, 1])
    # Table S1 implies d_c by linear interpolation of M
    m58, m70 = TABLE_S1[58.0].M, TABLE_S1[70.0].M
    dct = 58 + 12 * m58 / (m58 - m70)

    # Step 3: write d_c table and the level curves.
    with open(f"{P.DATADIR}/critical_thickness.csv", "w") as fh:
        fh.write("method,d_c_A,E_c_eV\n")
        fh.write(f"exact 8-band k.p,{dc8:.2f},{e8:.5f}\n")
        fh.write(f"exact 6-band k.p,{dc6:.2f},{e6:.5f}\n")
        fh.write(f"SOM analytic Eqs. 9-15,{dcs:.2f},{es:.5f}\n")
        fh.write(f"paper Fig. 2A (digitised),{dcp:.2f},{ep:.5f}\n")
        fh.write(f"paper text,64,\n")
        fh.write(f"paper Table S1 (M interpolated),{dct:.2f},\n")
    print(open(f"{P.DATADIR}/critical_thickness.csv").read())

    np.savetxt(f"{P.DATADIR}/fig2a_levels_vs_d.csv",
               np.column_stack([ds, L8, L6, som_e1, som_h1]), delimiter=",",
               header="d_A,E1_8band,H1_8band,E1_6band,H1_6band,E1_SOM,H1_SOM", fmt="%.6f")

    # Step 4: panel A - levels vs d; panel B - the Dirac mass M = (E1 - H1)/2.
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw=dict(wspace=0.32))
    ax = axs[0]
    ax.plot(ds, L8[:, 0], color=P.BLUE, label="8-band (exact)")
    ax.plot(ds, L8[:, 1], color=P.RED)
    ax.plot(ds, L6[:, 0], color=P.BLUE, ls="--", lw=1.2, label="6-band (exact)")
    ax.plot(ds, som_e1, color=P.BLUE, ls=":", lw=1.4, label="SOM analytic")
    ax.plot(ds, som_h1, color=P.RED, ls=":", lw=1.4)
    ax.plot(dig_e[::40, 0], dig_e[::40, 1], "o", ms=3.2, mfc="none", mec=P.INK, mew=0.8,
            label="paper (digitised)")
    ax.plot(dig_h[::40, 0], dig_h[::40, 1], "o", ms=3.2, mfc="none", mec=P.INK, mew=0.8)
    ax.axhline(0, color=P.LIGHTGRAY, lw=0.5, zorder=0)
    ax.text(47.5, 0.034, "E1", color=P.INK)
    ax.text(76, -0.009, "H1", color=P.INK)
    for x, c in [(dc8, P.GRAY), (dcp, P.INK)]:
        ax.axvline(x, color=c, lw=0.6, ls="-" if c == P.GRAY else "--", zorder=0)
    ax.set_xlabel("d (Å)")
    ax.set_ylabel("E (eV)")
    ax.set_xlim(40, 85)
    ax.set_ylim(-0.06, 0.065)
    ax.legend(loc="upper right", fontsize=7)
    P.panel_label(ax, "A")

    ax = axs[1]
    ax.plot(ds, 1e3 * (L8[:, 0] - L8[:, 1]) / 2, color=P.SERIES[0], label="8-band (exact)")
    ax.plot(ds, 1e3 * (L6[:, 0] - L6[:, 1]) / 2, color=P.SERIES[1], ls="--", label="6-band (exact)")
    ax.plot(ds, 1e3 * (som_e1 - som_h1) / 2, color=P.SERIES[2], ls=":", label="SOM analytic")
    mpap = (np.interp(ds, dig_e[:, 0], dig_e[:, 1]) - np.interp(ds, dig_h[:, 0], dig_h[:, 1])) / 2
    ax.plot(ds[ds <= 78], 1e3 * mpap[ds <= 78], "o", ms=3, mfc="none", mec=P.INK, mew=0.8,
            label="paper Fig. 2A")
    ax.plot(list(TABLE_S1), [1e3 * p.M for p in TABLE_S1.values()], "s", ms=5,
            color=P.VIOLET, label="paper Table S1")
    ax.plot(list(KOENIG_2008), [1e3 * p.M for p in KOENIG_2008.values()], "D", ms=4.5,
            mfc="none", mec=P.GRAY, label="König et al. 2008")
    ax.axhline(0, color=P.LIGHTGRAY, lw=0.5, zorder=0)
    ax.set_xlabel("d (Å)")
    ax.set_ylabel(r"$M = (E_{E1}-E_{H1})/2$ (meV)")
    ax.set_xlim(40, 85)
    ax.legend(loc="upper right", fontsize=7)
    P.panel_label(ax, "B")
    P.save(fig, "fig2a_levels_vs_d")


if __name__ == "__main__":
    main()
