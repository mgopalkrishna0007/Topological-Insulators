"""SOM Table S1: BHZ parameters A, B, C, D, M at d = 58 and 70 A, and their
dependence on d.

Four extraction methods (see bhz2006/subbands.py):
  first-order projection (SOM Eq. 16), second-order Lowdin, small-k fit to the
  exact 8-band dispersion, and B from the E1/H1 character crossover of the
  exact upper band (d3(k*) = 0  ->  B = M / k*^2).

Outputs: results/data/table_s1_comparison.csv, results/data/params_vs_d.csv,
         results/figures/params_vs_d.{pdf,png}

Paper:  B. A. Bernevig, T. L. Hughes and S.-C. Zhang, Science 314, 1757 (2006),
        doi:10.1126/science.1133734; arXiv:cond-mat/0611399 (with SOM)
Units:  energies in eV, lengths in Angstrom, k in 1/Angstrom, conductance in e^2/h.
"""
import _common  # noqa: F401
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

from bhz2006.kane import QuantumWell
from bhz2006.subbands import Subbands, TABLE_S1, KOENIG_2008
from bhz2006 import plotting as P


# Helper: estimate B from where the exact upper band is half E1, half H1.
def crossover_B(sb, M, kmax=0.03):
    """B from the k where the upper band is 50% E1 / 50% H1 (inverted wells)."""
    if M >= 0:
        return np.nan
    def frac(k):
        E, wE, wH = sb.dispersion([k], nev=8)
        i = np.argmax(E[0])
        return wE[0, i] / (wE[0, i] + wH[0, i]) - 0.5
    try:
        ks = brentq(frac, 1e-3, kmax, xtol=1e-5)
    except ValueError:
        return np.nan
    return M / ks ** 2


# Helper: BHZ parameters of a well of width d by all extraction methods.
def extract(d, h=1.0, Lb=120.0, with_fit=True):
    sb = Subbands(QuantumWell(d=d, h=h, Lb=Lb))
    fo, lo = sb.first_order(), sb.lowdin()
    out = {"first-order (SOM Eq. 16)": fo, "Lowdin 2nd order": lo}
    if with_fit:
        out["fit to 8-band (k<0.01/A)"] = sb.fit(kmax=0.01)
        out["_rms"] = sb.fit_rms_meV
        out["_err"] = sb.fit_stderr
        out["_Bx"] = crossover_B(sb, fo.M)
    return out


def main():
    P.setup()
    rows = []
    nan = np.nan

    def aeff(p):
        return np.sqrt(p.A ** 2 - 2 * p.M * p.B)

    # Step 1: Table S1 at d = 58 and 70 A, every method side by side with the
    #         paper and with Koenig et al. (2008).
    for d in (58.0, 70.0):
        r = extract(d)
        for name in ["first-order (SOM Eq. 16)", "Lowdin 2nd order"]:
            p = r[name]
            rows.append((d, name, p.A, p.B, p.C, p.D, p.M, aeff(p)))
        p = r["fit to 8-band (k<0.01/A)"]
        # A and B are degenerate at small k: only D and A_eff are determined
        rows.append((d, "fit to 8-band (k<0.01/A)", nan, nan, p.C, p.D, p.M, aeff(p)))
        rows.append((d, "B from E1/H1 crossover", nan, r["_Bx"], nan, nan, nan, nan))
        t = TABLE_S1[d]
        rows.append((d, "paper Table S1", t.A, t.B, t.C, t.D, t.M, aeff(t)))
        if d in KOENIG_2008:
            k = KOENIG_2008[d]
            rows.append((d, "Koenig et al. 2008 (7.0 nm)", k.A, k.B, nan, k.D, k.M, aeff(k)))
        print(f"d={d}: fit rms {r['_rms']:.3f} meV, std errors {r['_err']}")
        with open(f"{P.DATADIR}/fit_stderr_{int(d)}.txt", "w") as fh:
            fh.write(f"rms_meV={r['_rms']:.4f}\n" + "\n".join(f"{k}={v:.4g}" for k, v in r['_err'].items()))
    with open(f"{P.DATADIR}/table_s1_comparison.csv", "w") as fh:
        fh.write("d_A,method,A_eVA,B_eVA2,C_eV,D_eVA2,M_eV,Aeff_eVA\n")
        for row in rows:
            fh.write(f"{row[0]:.1f},{row[1]}," + ",".join(
                "" if np.isnan(x) else f"{x:.5g}" for x in row[2:]) + "\n")
    print(open(f"{P.DATADIR}/table_s1_comparison.csv").read())

    # Step 2: parameters as a function of d (first order and Lowdin).
    # ---------------------------------------------------- sweep over d
    ds = np.arange(40.0, 80.1, 2.5)
    sweep = []
    for d in ds:
        r = extract(d, with_fit=False)
        fo, lo = r["first-order (SOM Eq. 16)"], r["Lowdin 2nd order"]
        sweep.append((d, fo.A, fo.B, fo.C, fo.D, fo.M, lo.B, lo.D))
    sweep = np.array(sweep)
    np.savetxt(f"{P.DATADIR}/params_vs_d.csv", sweep, delimiter=",", fmt="%.6g",
               header="d_A,A,B_first,C,D_first,M,B_lowdin,D_lowdin")

    # Step 3: figure - (A) M and C, (B) |A|, (C) B and D versus d.
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.42))
    ax = axs[0]
    ax.plot(sweep[:, 0], 1e3 * sweep[:, 5], color=P.BLUE, label="M")
    ax.plot(sweep[:, 0], 1e3 * sweep[:, 3], color=P.ORANGE, ls="--", label="C")
    ax.plot(list(TABLE_S1), [1e3 * p.M for p in TABLE_S1.values()], "s", color=P.BLUE, ms=4)
    ax.plot(list(TABLE_S1), [1e3 * p.C for p in TABLE_S1.values()], "s", color=P.ORANGE, ms=4)
    ax.axhline(0, color=P.LIGHTGRAY, lw=0.5, zorder=0)
    ax.set_xlabel("d (Å)")
    ax.set_ylabel("meV")
    ax.legend(fontsize=7)
    P.panel_label(ax, "A", x=-0.3)
    ax = axs[1]
    ax.plot(sweep[:, 0], np.abs(sweep[:, 1]), color=P.BLUE)
    ax.plot(list(TABLE_S1), [abs(p.A) for p in TABLE_S1.values()], "s", color=P.BLUE, ms=4,
            label="Table S1")
    ax.plot(list(KOENIG_2008), [abs(p.A) for p in KOENIG_2008.values()], "D", mfc="none",
            mec=P.GRAY, ms=4, label="König 2008")
    ax.set_xlabel("d (Å)")
    ax.set_ylabel(r"$|A|$ (eV Å)")
    ax.legend(fontsize=7)
    P.panel_label(ax, "B", x=-0.3)
    ax = axs[2]
    ax.plot(sweep[:, 0], sweep[:, 2], color=P.BLUE, label="B, 1st order")
    ax.plot(sweep[:, 0], sweep[:, 6], color=P.BLUE, ls="--", label="B, Löwdin")
    ax.plot(sweep[:, 0], sweep[:, 4], color=P.ORANGE, label="D, 1st order")
    ax.plot(sweep[:, 0], sweep[:, 7], color=P.ORANGE, ls="--", label="D, Löwdin")
    ax.plot(list(TABLE_S1), [p.B for p in TABLE_S1.values()], "s", color=P.BLUE, ms=4)
    ax.plot(list(TABLE_S1), [p.D for p in TABLE_S1.values()], "s", color=P.ORANGE, ms=4)
    ax.axhline(0, color=P.LIGHTGRAY, lw=0.5, zorder=0)
    ax.set_xlabel("d (Å)")
    ax.set_ylabel(r"eV Å$^2$")
    ax.legend(fontsize=6.5, loc="lower left")
    P.panel_label(ax, "C", x=-0.3)
    P.save(fig, "params_vs_d")


if __name__ == "__main__":
    main()
