"""
Eqs. (20)-(22) - Laughlin-Halperin flux insertion, simulated in real time.

A cylinder (open along x, periodic along y) is threaded by a flux that is
ramped smoothly from 0 to 2 pi.  Every occupied single-particle state is
propagated with the exact time-dependent Hamiltonian; nothing about edge
states or adiabaticity is assumed.  We record, on the left and right halves
of the cylinder, the change of
    charge N, Gamma^12, S_z and Gamma^34.

Expected (Eq. 22): for the QSH model the left edge gains n = 2 electrons with
Gamma12 = +1 and loses n = 2 with Gamma12 = -1 -> Delta Gamma12_L = +2n = +4,
Delta N_L = 0; the right edge the opposite.  For the QAH model (Laughlin's
original argument) exactly one electron is transferred between the edges.

Paper:  X.-L. Qi, Y.-S. Wu and S.-C. Zhang, Phys. Rev. B 74, 085308 (2006),
        doi:10.1103/PhysRevB.74.085308
Units:  e = hbar = a = 1, so 2*pi*sigma = 1 is one conductance quantum e^2/h;
        energies in units of the hopping t.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from qwz import plotting as P  # noqa: E402
from qwz.models import QAHModel, QSHModel  # noqa: E402
from qwz.pump import flux_insertion, spectral_flow  # noqa: E402
from qwz.strip import fermi_crossings  # noqa: E402

P.setup()
import matplotlib.pyplot as plt  # noqa: E402

# Step 0: system sizes and ramp time (QWZ_FAST=1 for a quick run).
FAST = os.environ.get("QWZ_FAST", "0") == "1"
PLOT_ONLY = "--plot-only" in sys.argv
Lx, Ly = (16, 16) if FAST else (24, 24)
T, NSTEP = (100.0, 600) if FAST else (200.0, 1600)



def compute():
    out = {}
    # Step 1: Laughlin's argument for the QAH model - one electron per flux quantum.
    # --------------------------------------------------------------- QAH (Laughlin)
    t0 = time.time()
    qah = QAHModel(es=0.5)
    r_qah = flux_insertion(qah.h, Lx, Ly, mu=-4.1, T=T, nsteps=NSTEP, n_checkpoints=81)
    out["QAH"] = dict(
        params=r_qah["params"],
        dN_left=r_qah["left"]["n"][-1] - r_qah["left"]["n"][0],
        dN_right=r_qah["right"]["n"][-1] - r_qah["right"]["n"][0],
        spectral_flow={f"{k[0]}": v for k, v in spectral_flow(fermi_crossings(qah.h, 40, -4.1)).items()},
    )
    print(f"QAH done in {time.time() - t0:.1f}s: dN_L = {out['QAH']['dN_left']:+.6f}, "
          f"dN_R = {out['QAH']['dN_right']:+.6f}")

    # Step 2: QSH model - track charge, Gamma^12, S_z, Gamma^34 on each half;
    #         compare with the spectral-flow prediction from the Fermi crossings.
    # --------------------------------------------------------------------- QSH
    t0 = time.time()
    qsh = QSHModel(es=0.5)
    ops = {"G12": qsh.Gamma12, "Sz": qsh.Sz, "G34": qsh.Gamma34}
    r = flux_insertion(qsh.h, Lx, Ly, mu=-4.2, T=T, nsteps=NSTEP, ops=ops, n_checkpoints=81)
    cr = fermi_crossings(qsh.h, 40, -4.2, ops=ops, resolve_ops=[qsh.Gamma12])
    flow = spectral_flow(cr, "G12")
    pred_Sz_L = sum(np.sign(c["vy"]) * c["Sz"] for c in cr if c["edge"] == "L")
    res = {}
    for k in ("n", "G12", "Sz", "G34"):
        res[k] = dict(L=r["left"][k][-1] - r["left"][k][0], R=r["right"][k][-1] - r["right"][k][0])
    out["QSH"] = dict(params=r["params"], deltas=res,
                      spectral_flow={f"{k[0]},{k[1]:+d}": v for k, v in flow.items()},
                      predicted_dSz_L_from_Fermi_states=pred_Sz_L,
                      nocc=r["nocc"])
    print(f"QSH done in {time.time() - t0:.1f}s")
    for k, v in res.items():
        print(f"  Delta {k:>3}: left {v['L']:+.6f}  right {v['R']:+.6f}")
    print("  spectral-flow prediction:", flow, f" Sz_L(pred) = {pred_Sz_L:+.4f}")

    # Step 3: convergence in ramp time T (adiabaticity) and in system size.
    # --------------------------------------------------- adiabaticity convergence
    conv, fsize = [], []
    if not FAST:
        for Tc in (12.5, 25.0, 50.0, 100.0):
            rc = flux_insertion(qsh.h, 16, 16, mu=-4.2, T=Tc, nsteps=int(8 * Tc), ops={"G12": qsh.Gamma12},
                                n_checkpoints=2)
            conv.append(dict(T=Tc, dG12_L=rc["left"]["G12"][-1] - rc["left"]["G12"][0],
                             dN_L=rc["left"]["n"][-1] - rc["left"]["n"][0]))
            print(f"  adiabaticity T={Tc:6.1f} (Lx=Ly=16): dG12_L = {conv[-1]['dG12_L']:+.6f}")
        # finite-size convergence (T = 50 is already in the adiabatic limit)
        for (lx, ly) in ((16, 16), (24, 24), (40, 24), (24, 48), (40, 48)):
            rc = flux_insertion(qsh.h, lx, ly, mu=-4.2, T=50.0, nsteps=400,
                                ops={"G12": qsh.Gamma12, "Sz": qsh.Sz}, n_checkpoints=2)
            fsize.append(dict(Lx=lx, Ly=ly,
                              dG12_L=rc["left"]["G12"][-1] - rc["left"]["G12"][0],
                              dSz_L=rc["left"]["Sz"][-1] - rc["left"]["Sz"][0],
                              dN_L=rc["left"]["n"][-1] - rc["left"]["n"][0]))
            print(f"  finite size Lx={lx:3d} Ly={ly:3d}: dG12_L = {fsize[-1]['dG12_L']:+.6f}, "
                  f"dSz_L = {fsize[-1]['dSz_L']:+.6f}, dN_L = {fsize[-1]['dN_L']:+.2e}")
    out["QSH_adiabaticity_Lx16_Ly16"] = conv
    out["QSH_finite_size_T50"] = fsize


    out["QSH_timeseries"] = dict(phi_over_2pi=r["phi"] / (2 * np.pi),
                                 G12_L=r["left"]["G12"], G12_R=r["right"]["G12"],
                                 n_L=r["left"]["n"], n_R=r["right"]["n"],
                                 Sz_L=r["left"]["Sz"], G34_L=r["left"]["G34"])
    out["QSH_profiles"] = dict(before=r["profile0"], after=r["profile1"])
    P.save_json(out, "flux_insertion")
    return out


# Step 4: figure - (a) pumped Gamma^12 and charge vs flux, (b) S_z
#         decomposition, (c) site-resolved change after one flux quantum.
def make_figure(out):
    ts = out["QSH_timeseries"]
    phi = np.array(ts["phi_over_2pi"])
    d = {k: np.array(v) - np.array(v)[0] for k, v in ts.items() if k != "phi_over_2pi"}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax = axs[0]
    ax.plot(phi, d["G12_L"], color=P.ORANGE, lw=1.6, label=r"$\Delta\Gamma^{12}$ left")
    ax.plot(phi, d["G12_R"], color=P.BLUE, lw=1.6, ls="--", label=r"$\Delta\Gamma^{12}$ right")
    ax.plot(phi, d["n_L"], color=P.INK, lw=1.0, label=r"$\Delta N$ left & right")
    ax.plot(phi, d["n_R"], color=P.INK, lw=1.0, ls=":")
    for yv in (4, -4):
        ax.axhline(yv, color=P.GRID, lw=0.8, zorder=0)
    ax.set_xlabel(r"$\Phi/2\pi$")
    ax.set_ylabel("change on half-cylinder")
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_ylim(-4.8, 5.6)
    ax.legend(fontsize=6.3, loc="upper left", ncol=1, handlelength=1.6)
    P.panel_label(ax, "(a)", x=-0.27)

    ax = axs[1]
    ax.plot(phi, d["Sz_L"], color=P.AQUA, lw=1.6, label=r"$\Delta S_z$")
    ax.plot(phi, -0.5 * d["G12_L"], color=P.BLUE, lw=1.2, ls="--", label=r"$-\frac{1}{2}\Delta\Gamma^{12}$")
    ax.plot(phi, -d["G34_L"], color=P.ORANGE, lw=1.2, ls=":", label=r"$-\Delta\Gamma^{34}$")
    ax.set_xlabel(r"$\Phi/2\pi$")
    ax.set_ylabel("left half of cylinder")
    ax.legend(fontsize=6.5, loc="lower left")
    P.panel_label(ax, "(b)", x=-0.27)

    ax = axs[2]
    pb, pa = out["QSH_profiles"]["before"], out["QSH_profiles"]["after"]
    ix = np.arange(1, len(pb["n"]) + 1)
    for k, col, ls, lab in (("G12", P.ORANGE, "-", r"$\Delta\langle\Gamma^{12}\rangle$"),
                            ("Sz", P.AQUA, "--", r"$\Delta\langle S_z\rangle$"),
                            ("n", P.INK, ":", r"$\Delta\langle n\rangle$")):
        ax.plot(ix, np.array(pa[k]) - np.array(pb[k]), color=col, ls=ls, lw=1.4, marker="o", ms=2.5, label=lab)
    ax.axhline(0, color=P.GRID, lw=0.8, zorder=0)
    ax.set_xlabel(r"site $i_x$")
    ax.set_ylabel(r"change after $\Phi=2\pi$")
    ax.legend(fontsize=6.5, loc="upper center")
    P.panel_label(ax, "(c)", x=-0.27)
    fig.tight_layout()
    P.save(fig, "flux_insertion")


if __name__ == "__main__":
    out = P.load_json("flux_insertion") if PLOT_ONLY else compute()
    make_figure(out)
