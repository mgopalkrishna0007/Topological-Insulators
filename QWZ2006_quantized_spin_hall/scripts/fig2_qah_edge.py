"""
Fig. 2 - QAH model (7) on a ribbon (open along x, periodic along y).
Parameters of the paper: c = 1, t/V = 1/3, e_s = 0.5.

(a) ribbon spectrum E_m(k_y) for Lx = 50, edge states coloured by edge,
    chemical potential mu = -4.1 t and the two Fermi-level edge excitations;
(b) |phi(ix)|^2 of the two Fermi-level edge states (Lx = 20, as on the
    paper's horizontal axis).

Paper:  X.-L. Qi, Y.-S. Wu and S.-C. Zhang, Phys. Rev. B 74, 085308 (2006),
        doi:10.1103/PhysRevB.74.085308
Units:  e = hbar = a = 1, so 2*pi*sigma = 1 is one conductance quantum e^2/h;
        energies in units of the hopping t.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from qwz import plotting as P  # noqa: E402
from qwz.models import QAHModel  # noqa: E402
from qwz.strip import (classify_states, fermi_crossings, ribbon_bands,  # noqa: E402
                       ribbon_hamiltonian, site_weights)

P.setup()
import matplotlib.pyplot as plt  # noqa: E402

# Step 1: model and chemical potential of Fig. 2 (c = 1, t/V = 1/3, e_s = 0.5).
MU = -4.1
m = QAHModel(es=0.5, c=1.0, V=3.0, t=1.0)

# Step 2: ribbon spectrum (Lx = 50): diagonalise H(k_y), label every state
#         as left-edge / right-edge / bulk by its weight near each boundary,
#         and locate the Fermi-level crossings (k_y, v_y, edge).
# ------------------------------------------------------------------ (a)
Lx = 50
kys = np.linspace(-np.pi, np.pi, 801)
E, V = ribbon_bands(m.h, Lx, kys, return_vectors=True)
labels = np.array([classify_states(E[i], V[i], Lx, 2) for i in range(len(kys))])
cr = fermi_crossings(m.h, Lx, MU, nk=801)

fig, axs = plt.subplots(2, 1, figsize=(3.4, 5.6), gridspec_kw=dict(height_ratios=[1.05, 1]))
ax = axs[0]
x = kys / (2 * np.pi)
for b in range(E.shape[1]):
    ax.plot(x, E[:, b], color=P.BULK, lw=0.35, zorder=1)
for lab, col, ls, name in (("R", P.BLUE, "-", "right edge"), ("L", P.ORANGE, "--", "left edge")):
    first = True
    for b in range(E.shape[1]):
        y = np.where(labels[:, b] == lab, E[:, b], np.nan)
        if np.all(np.isnan(y)):
            continue
        ax.plot(x, y, color=col, ls=ls, lw=1.6, zorder=3, label=name if first else None)
        first = False
ax.axhline(MU, color=P.INK2, ls=":", lw=0.9, zorder=2)
for c in cr:
    ax.annotate("", xy=(c["ky"] / (2 * np.pi), c["E"]), xytext=(c["ky"] / (2 * np.pi), c["E"] + 2.2),
                arrowprops=dict(arrowstyle="-|>", color=P.INK, lw=0.9), zorder=4)
ax.set_xlim(-0.5, 0.5)
ax.set_ylim(-7, 15.5)
ax.set_xlabel(r"$k_y$ (in units of $2\pi$)")
ax.set_ylabel(r"energy levels (units of $t$)")
ax.legend(loc="upper center", ncol=2, handlelength=2.2)
P.panel_label(ax, "(a)", x=-0.2)

# Step 3: density profile |phi(ix)|^2 of the two Fermi-level edge states
#         on a 20-site ribbon (the paper's horizontal axis).
# ------------------------------------------------------------------ (b)
Lx_b = 20
axb = axs[1]
cr_b = fermi_crossings(m.h, Lx_b, MU, nk=801)
dens_out = {}
for c in cr_b:
    w, vecs = np.linalg.eigh(ribbon_hamiltonian(m.h, Lx_b, c["ky"]))
    j = np.argmin(np.abs(w - MU))
    dens = site_weights(vecs[:, j], Lx_b, 2)
    edge = "Right" if c["edge"] == "R" else "Left"
    col, ls = (P.BLUE, "-") if edge == "Right" else (P.ORANGE, "--")
    axb.plot(np.arange(1, Lx_b + 1), dens, color=col, ls=ls, marker="o", ms=3,
             label=rf"$k_y={c['ky'] / np.pi:+.2f}\pi$ ({edge})")
    dens_out[edge] = dict(ky_over_pi=c["ky"] / np.pi, vy=c["vy"], density=dens)
axb.set_xlim(1, Lx_b)
axb.set_ylim(0, 1.0)
axb.set_xticks([1, 5, 10, 15, 20])
axb.set_xlabel(r"lattice site coordinate $i_x$")
axb.set_ylabel(r"density $|\phi(i_x)|^2$")
axb.legend(loc="center")
P.panel_label(axb, "(b)", x=-0.2)
fig.tight_layout()
P.save(fig, "fig2_qah_edge")

# Step 4: save figure + crossings/densities to JSON.
P.save_json({
    "params": dict(c=1.0, V_over_t=3.0, es=0.5, mu=MU, Lx_spectrum=Lx, Lx_density=Lx_b),
    "fermi_crossings_Lx50": [{k: v for k, v in c.items()} for c in cr],
    "fermi_crossings_Lx20": [{k: v for k, v in c.items()} for c in cr_b],
    "edge_densities_Lx20": dens_out,
    "band_range": [float(E.min()), float(E.max())],
}, "fig2_qah_edge")
for c in cr:
    print(f"Fig.2: crossing ky = {c['ky']/np.pi:+.4f} pi, v_y = {c['vy']:+.3f}, edge = {c['edge']}")
for k, v in dens_out.items():
    print(f"  {k}: |phi|^2 at boundary site = {max(v['density'][0], v['density'][-1]):.3f}")
