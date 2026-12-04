"""Diagnostic: can a single physical knob reproduce the published E1(d) curve?

Compares the digitised paper E1 with (i) the exact 8-band model at finite
temperature (temperature enters only through Eg(x, T)) and (ii) the SOM
analytic E1 equation with a Gamma6 kinetic coefficient A (A = hbar^2/2m*).

Output: results/data/e1_variants.csv (energies in meV, rms deviation from the paper)

Paper:  B. A. Bernevig, T. L. Hughes and S.-C. Zhang, Science 314, 1757 (2006),
        doi:10.1126/science.1133734; arXiv:cond-mat/0611399 (with SOM)
Units:  energies in eV, lengths in Angstrom, k in 1/Angstrom, conductance in e^2/h.
"""
import _common  # noqa: F401
import numpy as np

from bhz2006.materials import hgte_at, hgcdte, BARRIER_X
from bhz2006.subbands import k0_levels
from bhz2006.som_analytic import e1_energy
from bhz2006 import plotting as P


def main():
    P.setup()
    # Step 1: the published E1(d), digitised, at five widths.
    dig = np.loadtxt(f"{P.DATADIR}/digitized/fig2a_E1.csv", delimiter=",", skiprows=1)
    ds = np.array([40.0, 50.0, 58.0, 63.5, 70.0])
    paper = np.interp(ds, dig[:, 0], dig[:, 1])
    rows = [("paper (digitised)", paper)]
    # Step 2: exact 8-band E1 at finite temperature (through E_g(x, T)).
    for T in (0, 20, 40, 77):
        e = [k0_levels(d, h=0.5, Lb=150, well=hgte_at(T), barrier=hgcdte(BARRIER_X, T))[0] for d in ds]
        rows.append((f"8-band, T = {T} K", np.array(e)))
    # Step 3: the SOM analytic E1 with different Gamma6 kinetic coefficients A.
    for A in (0.0, 3.81, 10.0, 20.0, 40.0):
        rows.append((f"SOM analytic, A = {A} eV A^2", np.array([e1_energy(d, A_mode=A) for d in ds])))
    # Step 4: rms deviation of each variant from the paper.
    with open(f"{P.DATADIR}/e1_variants.csv", "w") as fh:
        fh.write("model," + ",".join(f"E1({d:g}A)_meV" for d in ds) + ",rms_vs_paper_meV\n")
        for name, e in rows:
            rms = np.sqrt(np.mean((e - paper) ** 2)) * 1e3
            fh.write(name + "," + ",".join(f"{1e3 * x:.2f}" for x in e) + f",{rms:.2f}\n")
    print(open(f"{P.DATADIR}/e1_variants.csv").read())


if __name__ == "__main__":
    main()
