"""
Fig. 1 - Skyrmion texture of dhat(k) for the QAH model (7) with c = 1,
e_s = 3.7 (winding number n = 1).

Also writes the winding number obtained in three independent ways.

Paper:  X.-L. Qi, Y.-S. Wu and S.-C. Zhang, Phys. Rev. B 74, 085308 (2006),
        doi:10.1103/PhysRevB.74.085308
Units:  e = hbar = a = 1, so 2*pi*sigma = 1 is one conductance quantum e^2/h;
        energies in units of the hopping t.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from qwz import plotting as P  # noqa: E402
from qwz.models import QAHModel  # noqa: E402
from qwz.topology import (fhs_chern, skyrmion_number_lattice,  # noqa: E402
                          skyrmion_number_quadrature)

P.setup()
import matplotlib.pyplot as plt  # noqa: E402

# Step 1: build the QAH model (7) at the Fig. 1 parameters and compute its
#         winding number three independent ways (Eq. 6 integral, lattice
#         Berg-Luscher solid angles, FHS Chern number of the lower band).
m = QAHModel(es=3.7, c=1.0)
n_quad = skyrmion_number_quadrature(m, 300)
n_lat = skyrmion_number_lattice(m, 64)
C = fhs_chern(m.h, 64)

# Diverging map for dhat_z: blue (south) - neutral grey - orange (north)
# Step 2: colour map for dhat_z (south pole blue -> north pole orange).
div = LinearSegmentedColormap.from_list("div", [P.BLUE, "#d9d7d2", P.ORANGE])

# Step 3: sample the unit vector dhat(k) on a coarse grid for the arrows.
Ng = 14  # arrows per direction, as in the paper's plot
k = np.linspace(0, 2 * np.pi, Ng, endpoint=False) + np.pi / Ng
KX, KY = np.meshgrid(k, k, indexing="ij")
d = m.dvec(KX, KY)
dh = d / np.linalg.norm(d, axis=-1, keepdims=True)

# Step 4: panel (a) - 3D arrow field of dhat(k) over the Brillouin zone.
fig = plt.figure(figsize=(7.0, 3.2))
ax = fig.add_subplot(1, 2, 1, projection="3d")
L = 0.32
cols = div((dh[..., 2].ravel() + 1) / 2)
# 3D quiver colours shafts first, then the two head strokes of every arrow
cols = np.concatenate([cols, np.repeat(cols, 2, axis=0)])
ax.quiver(KX.ravel(), KY.ravel(), np.zeros(KX.size),
          dh[..., 0].ravel(), dh[..., 1].ravel(), dh[..., 2].ravel(),
          length=L, normalize=True, colors=cols, linewidth=1.0, arrow_length_ratio=0.35)
ax.set_xlim(0, 2 * np.pi)
ax.set_ylim(0, 2 * np.pi)
ax.set_zlim(-0.6, 0.6)
ax.set_xlabel(r"$k_x$")
ax.set_ylabel(r"$k_y$")
ax.set_zticks([])
ax.set_xticks([0, 2, 4, 6])
ax.set_yticks([0, 2, 4, 6])
ax.view_init(elev=32, azim=-62)
ax.set_box_aspect((1, 1, 0.35))
ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
ax.set_title(r"(a) $\hat{\bf d}({\bf k})$ on the Brillouin zone", pad=0)

# Step 5: panel (b) - top view: colour = dhat_z, arrows = in-plane part.
#         The dashed contour dhat_z = 0 encloses the skyrmion core.
# (b) top view: colour = dhat_z, arrows = in-plane part
ax2 = fig.add_subplot(1, 2, 2)
kf = np.linspace(0, 2 * np.pi, 241)
KXf, KYf = np.meshgrid(kf, kf, indexing="ij")
df = m.dvec(KXf, KYf)
dzf = df[..., 2] / np.linalg.norm(df, axis=-1)
im = ax2.pcolormesh(KXf, KYf, dzf, cmap=div, vmin=-1, vmax=1, shading="auto", rasterized=True)
ax2.quiver(KX, KY, dh[..., 0], dh[..., 1], color=P.INK, scale=22, width=0.006,
           headwidth=3.5, headlength=4)
ax2.contour(KXf, KYf, dzf, levels=[0], colors=P.INK2, linewidths=0.8, linestyles="--")
ax2.set_aspect("equal")
ax2.set_xlabel(r"$k_x$")
ax2.set_ylabel(r"$k_y$")
ax2.set_xticks([0, np.pi, 2 * np.pi])
ax2.set_xticklabels(["0", r"$\pi$", r"$2\pi$"])
ax2.set_yticks([0, np.pi, 2 * np.pi])
ax2.set_yticklabels(["0", r"$\pi$", r"$2\pi$"])
cb = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
cb.set_label(r"$\hat d_z$")
ax2.set_title(rf"(b) top view; $n={n_quad:.4f}$ (Eq. 6)")
fig.tight_layout()
P.save(fig, "fig1_skyrmion")

# Step 6: save figure and raw numbers (results/data/fig1_skyrmion.json).
P.save_json({"es": 3.7, "c": 1.0, "n_eq6_quadrature_N300": n_quad,
             "n_berg_luscher_N64": n_lat, "C_FHS_N64": C}, "fig1_skyrmion")
print(f"Fig.1: n(Eq.6) = {n_quad:.10f}, n(lattice) = {n_lat:.10f}, C_FHS = {C:.10f}")
