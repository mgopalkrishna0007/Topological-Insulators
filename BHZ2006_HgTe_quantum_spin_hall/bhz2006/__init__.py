"""
bhz2006 - numerical reproduction of

    B. A. Bernevig, T. L. Hughes and S.-C. Zhang,
    "Quantum spin Hall effect and topological phase transition in HgTe
     quantum wells", Science 314, 1757 (2006); arXiv:cond-mat/0611399
    (paper + Supporting Online Material, SOM).

Modules
-------
constants     hbar^2/2m0 and unit conventions (eV, Angstrom)
materials     Novik et al. (2005) band parameters, Hg(1-x)Cd(x)Te interpolation
kane          8/6-band Kane k.p model: bulk H(k) and the quantum well
              (finite differences, Burt-Foreman ordering)
som_analytic  the SOM's analytic E1/H1 equations (Eqs. 9-15), implemented literally
subbands      E1/H1 subbands, Kramers partners, gauge fixing, extraction of the
              BHZ parameters A, B, C, D, M (SOM Table S1)
lattice       BHZ square-lattice model (paper Eq. 6), ribbons, real-space H,
              bulk-inversion-asymmetry / Zeeman / disorder terms
topology      skyrmion and meron numbers, literal Eq. (7), FHS Chern number,
              Fu-Kane parity Z2, Wilson-loop Wannier centres
transport     Sancho-Rubio leads, sparse Green's functions, Landauer-Buttiker
              multi-terminal resistances, Hall-bar geometry (paper Fig. 3)
plotting      shared figure style and output folders (results/)
"""
