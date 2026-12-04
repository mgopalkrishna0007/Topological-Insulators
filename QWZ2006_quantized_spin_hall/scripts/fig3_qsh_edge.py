"""
Fig. 3 - QSH model (18) on a ribbon, e_s = 0.5, V = 4t, mu = -4.2t.

(a) ribbon spectrum (Lx = 50).  Every edge branch is doubly degenerate:
    {Gamma12=+1 on the left, Gamma12=-1 on the right} (solid) and
    {Gamma12=-1 on the left, Gamma12=+1 on the right} (dashed).
    Filled / open circles mark the Fermi-level edge states with v_y > 0 /
    v_y < 0, which become particle / hole excitations under adiabatic
    insertion of one flux quantum (Eq. 22).
(b) schematic of the edge channels, generated from the computed
    Fermi-level crossings (edge, Gamma12, sign of v_y).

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
from qwz.models import QSHModel  # noqa: E402
from qwz.pump import spectral_flow  # noqa: E402
from qwz.strip import classify_states, fermi_crossings, ribbon_bands  # noqa: E402

P.setup()
import matplotlib.pyplot as plt  # noqa: E402

# Step 1: Fig. 3 parameters (e_s = 0.5, V = 4t, mu = -4.2t) in both bases.
MU = -4.2
Lx = 50
mb = QSHModel(es=0.5, V=4.0, basis="block")
mj = QSHModel(es=0.5, V=4.0, basis="j32")

# Step 2: ribbon bands sector by sector (Gamma^12 = +1 / -1 decouple).
kys = np.linspace(-np.pi, np.pi, 801)
x = kys / (2 * np.pi)
# Edge branches are computed sector by sector (Gamma12 conserved).  In the
# Gamma12 = +1 sector, left-edge states form the "solid" family.
sec = {}
for s in (+1, -1):
    sm = mb.sector_model(s)
    E, V = ribbon_bands(sm.h, Lx, kys, return_vectors=True)
    lab = np.array([classify_states(E[i], V[i], Lx, 2) for i in range(len(kys))])
    sec[s] = (E, lab)

# Step 3: Fermi-level crossings in the physical J = 3/2 basis; degenerate
#         pairs are rotated to Gamma^12 eigenstates; spectral flow (Eq. 22).
# Fermi-level crossings in the physical J = 3/2 basis, resolved by Gamma12
cr = fermi_crossings(mj.h, Lx, MU, nk=801, ops={"G12": mj.Gamma12, "Sz": mj.Sz},
                     resolve_ops=[mj.Gamma12])
flow = spectral_flow(cr, "G12")

# Step 4: panel (a) - ribbon spectrum with particle/hole excitations.
fig = plt.figure(figsize=(7.0, 3.3))
ax = fig.add_axes([0.08, 0.14, 0.50, 0.78])
E_all = np.concatenate([sec[+1][0], sec[-1][0]], axis=1)
for b in range(E_all.shape[1]):
    ax.plot(x, E_all[:, b], color=P.BULK, lw=0.3, zorder=1)
E, lab = sec[+1]
for edge, col, ls, name in (("L", P.INK, "-", r"$\Gamma^{12}=+1$ L, $-1$ R"),
                            ("R", P.BLUE, "--", r"$\Gamma^{12}=+1$ R, $-1$ L")):
    first = True
    for b in range(E.shape[1]):
        y = np.where(lab[:, b] == edge, E[:, b], np.nan)
        if np.all(np.isnan(y)):
            continue
        ax.plot(x, y, color=col, ls=ls, lw=1.5, zorder=3, label=name if first else None)
        first = False
ax.axhline(MU, color=P.INK2, ls=":", lw=0.9, zorder=2)
seen = set()
for c in cr:
    key = round(c["ky"], 6)
    if key in seen:
        continue
    seen.add(key)
    filled = c["vy"] > 0
    ax.plot(c["ky"] / (2 * np.pi), c["E"], "o", ms=6, zorder=5,
            mfc=P.ORANGE if filled else "white", mec=P.ORANGE, mew=1.4)
ax.plot([], [], "o", ms=6, mfc=P.ORANGE, mec=P.ORANGE, label=r"$v_y>0$ (particle)")
ax.plot([], [], "o", ms=6, mfc="white", mec=P.ORANGE, mew=1.4, label=r"$v_y<0$ (hole)")
ax.set_xlim(-0.5, 0.5)
ax.set_ylim(-16, 21)
ax.set_xlabel(r"$k_y$ (in units of $2\pi$)")
ax.set_ylabel(r"energy levels (units of $t$)")
ax.legend(loc="upper center", fontsize=6.8, ncol=2, columnspacing=1.0, handlelength=2.0)
P.panel_label(ax, "(a)", x=-0.13)

# Step 5: panel (b) - edge-channel schematic generated from the computed
#         crossings (direction = sign of v_y, colour = Gamma^12).
# ----------------------------------------------------------- (b) schematic
axb = fig.add_axes([0.64, 0.14, 0.34, 0.78])
axb.set_xlim(0, 10)
axb.set_ylim(0, 10)
axb.axis("off")
for xw in (0.6, 9.4):
    axb.plot([xw, xw], [0.5, 9.5], color=P.INK2, lw=2.2)
    for yy in np.linspace(0.7, 9.3, 18):
        dx = -0.35 if xw < 5 else 0.35
        axb.plot([xw, xw + dx], [yy, yy - 0.35], color=P.INK2, lw=0.6)
pos = {("L", +1): 1.5, ("L", -1): 2.6, ("R", +1): 8.5, ("R", -1): 7.4}
for (edge, s), xpos in pos.items():
    vs = [c["vy"] for c in cr if c["edge"] == edge and np.sign(c["G12"]) == s]
    up = np.sign(np.sum(np.sign(vs))) > 0
    col = P.C_PLUS if s > 0 else P.C_MINUS
    y0, y1 = (1.0, 9.0) if up else (9.0, 1.0)
    axb.annotate("", xy=(xpos, y1), xytext=(xpos, y0),
                 arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, mutation_scale=12))
    axb.text(xpos, 5.0 + (0.45 if s > 0 else -0.45), f"×{len(vs)}", fontsize=7, color=P.INK,
             ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
axb.annotate("", xy=(4.6, 1.2), xytext=(4.6, 0.2),
             arrowprops=dict(arrowstyle="-|>", color=P.INK, lw=1.0))
axb.annotate("", xy=(5.6, 0.2), xytext=(4.6, 0.2),
             arrowprops=dict(arrowstyle="-|>", color=P.INK, lw=1.0))
axb.text(4.45, 1.25, "y", fontsize=8)
axb.text(5.7, 0.05, "x", fontsize=8)
axb.plot([], [], color=P.C_PLUS, lw=1.8, label=r"$\Gamma^{12}=+1$")
axb.plot([], [], color=P.C_MINUS, lw=1.8, label=r"$\Gamma^{12}=-1$")
axb.legend(loc="upper center", bbox_to_anchor=(0.5, 0.98), fontsize=7.5, ncol=1,
           frameon=True, facecolor="white", edgecolor="none")
axb.text(5.0, 6.6, "bulk\n" + r"$\sigma^\Gamma_{xy}=-2/\pi$", ha="center", fontsize=7.5, color=P.INK2)
P.panel_label(axb, "(b)", x=-0.02)
P.save(fig, "fig3_qsh_edge")

# Step 6: save figure and data.
P.save_json({
    "params": dict(es=0.5, V_over_t=4.0, mu=MU, Lx=Lx),
    "fermi_crossings": cr,
    "spectral_flow_per_edge_and_G12": {f"{k[0]},{k[1]:+d}": v for k, v in flow.items()},
}, "fig3_qsh_edge")
print("Fig.3 crossings (J=3/2 basis):")
for c in cr:
    print(f"  ky/2pi={c['ky']/2/np.pi:+.4f} vy={c['vy']:+.3f} edge={c['edge']} "
          f"G12={c['G12']:+.2f} Sz={c['Sz']:+.3f}")
print("spectral flow Delta N (edge, G12):", flow)
