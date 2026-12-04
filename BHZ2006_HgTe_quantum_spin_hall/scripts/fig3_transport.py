"""Paper Fig. 3: experimental signatures of the QSH state, computed with
Landauer-Buttiker transport on the BHZ lattice model (Table S1 parameters,
lattice constant a = 40 A, n-doped tight-binding leads).

  (A) six-terminal Hall bar: density injected from lead L, resolved by block
      (block + / block -  =  "spin up / down" of the paper), at E_F = C
  (B) two-terminal conductance G_LR versus Fermi energy for d = 58 A (normal)
      and d = 70 A (inverted)                                  [paper Fig. 3B]
  (C) six-terminal resistances versus Fermi energy (70 A): with ordinary
      (invasive) voltage probes and with weakly coupled probes
  (D) robustness of the 2e^2/h plateau to disorder: scalar (TR-even),
      block-mixing BIA-type (TR-even) and in-plane magnetic (TR-odd)

Outputs: results/figures/fig3_transport.{pdf,png}, results/data/fig3_*.csv

Paper:  B. A. Bernevig, T. L. Hughes and S.-C. Zhang, Science 314, 1757 (2006),
        doi:10.1126/science.1133734; arXiv:cond-mat/0611399 (with SOM)
Units:  energies in eV, lengths in Angstrom, k in 1/Angstrom, conductance in e^2/h.
"""
import _common  # noqa: F401
import time

import numpy as np
import matplotlib.pyplot as plt

from bhz2006.lattice import BHZLattice, random_onsite
from bhz2006.subbands import TABLE_S1
from bhz2006.transport import (two_terminal, hall_bar, four_terminal_resistance)
from bhz2006 import plotting as P

A_LAT = 40.0
U_LEAD = -0.05
NY = 50


# Helper: BHZ lattice model of SOM Table S1 for well width d.
def model(d):
    return BHZLattice.from_params(TABLE_S1[d], a=A_LAT)


# Helper: density injected from the left lead in the six-terminal Hall bar,
# resolved by block, for weakly coupled and ordinary voltage probes (panel A).
def density_maps(m70):
    out = {}
    for tp in (0.1, 1.0):
        hb = hall_bar(m70, Nx=120, Ny=NY, wp=16, xp=(30, 74), U_lead=U_LEAD, t_probe=tp)
        Ad = hb.injected_density(m70.C + 0.004, lead=0)
        sites = np.argwhere(hb.mask)
        up = np.zeros(hb.mask.shape)
        dn = np.zeros(hb.mask.shape)
        up[sites[:, 0], sites[:, 1]] = Ad[:, :2].sum(1)
        dn[sites[:, 0], sites[:, 1]] = Ad[:, 2:].sum(1)
        out[tp] = (up, dn)
    return out


# Helper: how the disorder-averaged conductance depends on sample length.
def length_study(m70, rng, nreal):
    """2 - <G> versus sample length for TR-odd and TR-even block mixing."""
    rows = []
    for kind in ("magnetic", "bia"):
        for Nx in (30, 60, 120):
            g = []
            for _ in range(nreal):
                ons = random_onsite(kind, 0.04, (Nx, NY), rng)
                dev = two_terminal(m70, Nx, NY, U_lead=U_LEAD, onsite=ons)
                g.append(dev.transmission_matrix(m70.C + 0.002)[1, 0])
            rows.append((kind, Nx, np.mean(g), np.std(g) / np.sqrt(len(g))))
    with open(f"{P.DATADIR}/fig3_length_study.csv", "w") as fh:
        fh.write("kind,Nx_sites,L_nm,G_mean,G_sem  (W = 40 meV, E_F - C = 2 meV)\n")
        for k, n, gm, ge in rows:
            fh.write(f"{k},{n},{n * A_LAT / 10:.0f},{gm:.5f},{ge:.5f}\n")
    print(open(f"{P.DATADIR}/fig3_length_study.csv").read())


def main(fast=False, recompute=False):
    P.setup()
    t0 = time.time()
    # Step 0: reuse the cached transport results unless --recompute is given.
    cache = f"{P.DATADIR}/fig3_cache{'_fast' if fast else ''}.npz"
    import os
    if os.path.exists(cache) and not recompute:
        c = np.load(cache, allow_pickle=True)
        dE, GB, dE6, res6, maps, Ws, GD = (c["dE"], c["GB"].item(), c["dE6"], c["res6"].item(),
                                           c["maps"].item(), c["Ws"], c["GD"].item())
        plot(dE, GB, dE6, res6, maps, Ws, GD)
        return
    # Step 1: panel B - two-terminal conductance vs E_F for 58 A and 70 A.
    # ------------------------------------------------------- (B) G_LR(E)
    nE = 31 if fast else 81
    dE = np.linspace(-0.025, 0.025, nE)
    GB = {}
    for d in (58.0, 70.0):
        m = model(d)
        dev = two_terminal(m, 30, NY, U_lead=U_LEAD)
        GB[d] = np.array([dev.transmission_matrix(m.C + e)[1, 0] for e in dE])
    np.savetxt(f"{P.DATADIR}/fig3_two_terminal.csv", np.column_stack([dE, GB[58.0], GB[70.0]]),
               delimiter=",", fmt="%.6g", header="E_minus_C_eV,G_58A_e2h,G_70A_e2h")
    print(f"two-terminal done {time.time() - t0:.0f}s")

    # Step 2: panel C - six-terminal resistances (Landauer-Buttiker) of the
    #         70 A Hall bar with ordinary and with weakly coupled probes.
    # ------------------------------------------------ (C) six terminal
    nE6 = 9 if fast else 21
    dE6 = np.linspace(-0.02, 0.02, nE6)
    m70 = model(70.0)
    res6 = {}
    for tp in (1.0, 0.1):
        hb = hall_bar(m70, Nx=120, Ny=NY, wp=16, xp=(30, 74), U_lead=U_LEAD, t_probe=tp)
        rr = []
        for e in dE6:
            T = hb.transmission_matrix(m70.C + e)
            rr.append((four_terminal_resistance(T, 0, 1, 0, 1),
                       four_terminal_resistance(T, 0, 1, 2, 3),
                       four_terminal_resistance(T, 0, 1, 2, 4)))
        res6[tp] = np.array(rr)
    np.savetxt(f"{P.DATADIR}/fig3_six_terminal.csv",
               np.column_stack([dE6, res6[1.0], res6[0.1]]), delimiter=",", fmt="%.6g",
               header="E_minus_C_eV,R_LRLR_inv,R_LR12_inv,R_LR13_inv,R_LRLR_weak,R_LR12_weak,R_LR13_weak (h/e^2)")
    print(f"six-terminal done {time.time() - t0:.0f}s")

    # Step 3: panel A - where the injected current flows (block-resolved).
    # ------------------------------------------------ (A) density maps
    maps = density_maps(m70)

    # Step 4: panel D - disorder averages: scalar (TR-even), block-mixing
    #         (TR-even, BIA-like) and in-plane magnetic (TR-odd); 58 A for reference.
    # ------------------------------------------------ (D) disorder
    Ws = np.array([0, 10, 20, 40, 60, 80, 120]) * 1e-3
    nreal = 3 if fast else 8
    rng = np.random.default_rng(2006)
    GD = {}
    Nx_d = 60
    for kind in ("scalar", "bia", "magnetic"):
        out = []
        for W in Ws:
            g = []
            for _ in range(nreal if W > 0 else 1):
                ons = random_onsite(kind, W, (Nx_d, NY), rng)
                dev = two_terminal(m70, Nx_d, NY, U_lead=U_LEAD, onsite=ons)
                g.append(dev.transmission_matrix(m70.C + 0.002)[1, 0])
            out.append((np.mean(g), np.std(g) / np.sqrt(len(g))))
        GD[kind] = np.array(out)
    m58 = model(58.0)
    g58 = []
    for W in Ws:
        g = []
        for _ in range(nreal if W > 0 else 1):
            ons = random_onsite("scalar", W, (Nx_d, NY), rng)
            dev = two_terminal(m58, Nx_d, NY, U_lead=U_LEAD, onsite=ons)
            g.append(dev.transmission_matrix(m58.C + 0.002)[1, 0])
        g58.append((np.mean(g), np.std(g) / np.sqrt(len(g))))
    GD["normal58"] = np.array(g58)
    np.savetxt(f"{P.DATADIR}/fig3_disorder.csv",
               np.column_stack([Ws] + [GD[k] for k in ("scalar", "bia", "magnetic", "normal58")]),
               delimiter=",", fmt="%.6g",
               header="W_eV,G_scalar,err,G_bia,err,G_magnetic,err,G_58A_scalar,err")
    print(f"disorder done {time.time() - t0:.0f}s")
    # Step 5: length dependence, cache everything, draw the figure.
    length_study(m70, rng, nreal)
    print(f"length study done {time.time() - t0:.0f}s")
    np.savez_compressed(cache, dE=dE, GB=GB, dE6=dE6, res6=res6, maps=maps, Ws=Ws, GD=GD)
    plot(dE, GB, dE6, res6, maps, Ws, GD)
    print(f"total {time.time() - t0:.0f}s")


def plot(dE, GB, dE6, res6, maps, Ws, GD):
    nE6 = len(dE6)

    # ------------------------------------------------------------ plot
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.95, 0.95, 1], hspace=0.42, wspace=0.42)
    from matplotlib.colors import PowerNorm
    from matplotlib.colors import LinearSegmentedColormap
    cg = LinearSegmentedColormap.from_list("g", ["#ffffff00", "#1baf7a"])
    cp = LinearSegmentedColormap.from_list("p", ["#ffffff00", "#6250d6"])
    for row, (tp, ttl) in enumerate([(0.1, "weakly coupled (non-invasive) probes"),
                                     (1.0, "ordinary (invasive) probes")]):
        up, dn = maps[tp]
        ax = fig.add_subplot(gs[row, :])
        x = np.arange(up.shape[0]) * A_LAT / 10
        y = np.arange(up.shape[1]) * A_LAT / 10
        inner = np.concatenate([up[12:-12].ravel(), dn[12:-12].ravel()])
        vmax = np.percentile(inner, 99.0)
        ax.pcolormesh(x, y, up.T, cmap=cg, norm=PowerNorm(0.5, 0, vmax), shading="nearest")
        ax.pcolormesh(x, y, dn.T, cmap=cp, norm=PowerNorm(0.5, 0, vmax), shading="nearest")
        W_nm, L_nm = y[-1], x[-1]
        ax.plot([0, L_nm, L_nm, 0, 0], [0, 0, W_nm, W_nm, 0], color=P.GRAY, lw=0.8)
        for x0, yy, lab in [(30, W_nm, r"$\mu_1$"), (74, W_nm, r"$\mu_2$"), (30, 0, r"$\mu_3$"),
                            (74, 0, r"$\mu_4$")]:
            xs = x0 * A_LAT / 10
            ws = 16 * A_LAT / 10
            dy = 30 if yy > 0 else -30
            ax.add_patch(plt.Rectangle((xs, yy), ws, dy, fc="#e9e8e4", ec=P.GRAY, lw=0.6))
            ax.text(xs + ws / 2, yy + dy * 0.5, lab, ha="center", va="center", fontsize=7)
        for xx, lab in [(-25, r"$\mu_L$"), (L_nm, r"$\mu_R$")]:
            ax.add_patch(plt.Rectangle((xx, 0), 25, W_nm, fc="#e9e8e4", ec=P.GRAY, lw=0.6))
            ax.text(xx + 12.5, W_nm / 2, lab, ha="center", va="center", fontsize=7)
        ax.set_xlim(-30, L_nm + 30)
        ax.set_ylim(-35, W_nm + 35)
        ax.set_aspect("equal")
        ax.set_ylabel("y (nm)", fontsize=7)
        ax.tick_params(labelsize=6.5)
        if row == 1:
            ax.set_xlabel("x (nm)", fontsize=7)
        ax.set_title(ttl + ":  green = block +,  violet = block \u2212  (injected from L, "
                     "$E_F-C$ = 4 meV, 70 \u00c5)", fontsize=7, color=P.INK)
        if row == 0:
            P.panel_label(ax, "A", x=-0.48, y=1.17)

    ax = fig.add_subplot(gs[2, 0])
    ax.plot(1e3 * dE, GB[58.0], color=P.BLUE, label="58 Å (normal)")
    ax.plot(1e3 * dE, GB[70.0], color=P.RED, label="70 Å (inverted)")
    for d, c in ((58.0, P.BLUE), (70.0, P.RED)):
        M = TABLE_S1[d].M
        ax.axvspan(-1e3 * abs(M), 1e3 * abs(M), color=c, alpha=0.07, lw=0)
    ax.set_xlabel(r"$E_F-C$ (meV)")
    ax.set_ylabel(r"$G_{LR}$ ($e^2/h$)")
    ax.set_ylim(-0.2, 8)
    ax.axhline(2, color=P.LIGHTGRAY, lw=0.5, zorder=0)
    ax.legend(fontsize=6.5, loc="upper center")
    P.panel_label(ax, "B", x=-0.32)

    ax = fig.add_subplot(gs[2, 1])
    ax.plot(1e3 * dE6, res6[1.0][:, 0], color=P.BLUE, marker="o", ms=3, label=r"$R_{LR,LR}$, ordinary")
    ax.plot(1e3 * dE6, res6[1.0][:, 1], color=P.ORANGE, marker="o", ms=3, label=r"$R_{LR,12}$, ordinary")
    ax.plot(1e3 * dE6, res6[0.1][:, 0], color=P.BLUE, ls="--", marker="s", ms=3, mfc="none",
            label=r"$R_{LR,LR}$, weak probes")
    ax.plot(1e3 * dE6, res6[0.1][:, 1], color=P.ORANGE, ls="--", marker="s", ms=3, mfc="none",
            label=r"$R_{LR,12}$, weak probes")
    for yv in (1.5, 0.5, 0):
        ax.axhline(yv, color=P.LIGHTGRAY, lw=0.5, zorder=0)
    ax.set_xlabel(r"$E_F-C$ (meV)")
    ax.set_ylabel(r"$R$ ($h/e^2$)")
    ax.set_xlim(-7, 7)
    ax.set_ylim(-0.1, 1.9)
    ax.legend(fontsize=5.8, loc="center right")
    P.panel_label(ax, "C", x=-0.32)

    ax = fig.add_subplot(gs[2, 2])
    for kind, c, ls, lab in [("scalar", P.BLUE, "-", "scalar (TR-even)"),
                             ("bia", P.AQUA, "--", "block-mixing (TR-even)"),
                             ("magnetic", P.ORANGE, "-.", "in-plane magnetic (TR-odd)")]:
        ax.errorbar(1e3 * Ws, GD[kind][:, 0], yerr=GD[kind][:, 1], color=c, ls=ls, marker="o",
                    ms=3, capsize=2, lw=1.3, label=lab)
    ax.errorbar(1e3 * Ws, GD["normal58"][:, 0], yerr=GD["normal58"][:, 1], color=P.GRAY,
                ls=":", marker="s", ms=3, capsize=2, lw=1.3, label="58 Å, scalar")
    ax.set_xlabel("disorder W (meV)")
    ax.set_ylabel(r"$\langle G_{LR}\rangle$ ($e^2/h$)")
    ax.set_ylim(-0.1, 2.3)
    ax.legend(fontsize=5.6, loc="lower left")
    P.panel_label(ax, "D", x=-0.32)
    P.save(fig, "fig3_transport")
    print("R values at E_F=C (ordinary):", res6[1.0][nE6 // 2], " (weak):", res6[0.1][nE6 // 2])


if __name__ == "__main__":
    import sys
    main(fast="--fast" in sys.argv, recompute="--recompute" in sys.argv)
