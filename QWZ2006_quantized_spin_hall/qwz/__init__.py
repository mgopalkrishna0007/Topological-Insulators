"""
qwz - numerical reproduction of

    X.-L. Qi, Y.-S. Wu and S.-C. Zhang,
    "Topological quantization of the spin Hall effect in two-dimensional
     paramagnetic semiconductors", Phys. Rev. B 74, 085308 (2006).

Modules
-------
fourier    exact Fourier-polynomial representation of lattice Hamiltonians
matrices   Pauli, spin-3/2 and SO(5) Gamma matrices; Eq. (14) unitary
models     QAH model (Eq. 7), 2D Luttinger QSH model (Eqs. 12, 15, 18, 23)
topology   Kubo formula (Eq. A2), skyrmion number (Eq. 6), FHS Chern number
strip      ribbon spectra, edge states, Fermi-level crossings
pump       Laughlin-Halperin flux insertion (Eqs. 20-22), real time
transport  ballistic conductance (Eq. 24, Fig. 4) and RGF with disorder
plotting   shared figure style
"""
from . import fourier, matrices, models, topology, strip, pump, transport  # noqa: F401

__version__ = "1.0.0"
