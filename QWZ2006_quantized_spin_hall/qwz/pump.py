"""
Laughlin-Halperin flux insertion (Sec. III, Eqs. 20-22).

A cylinder: Lx sites with open ends along x, Ly sites periodic along y.
Threading flux Phi(t) through the cylinder replaces k_y -> k_y + Phi/Ly
(direction chosen, as in the paper, such that E_y > 0 while Phi increases),
so each k_y = 2 pi j / Ly sector evolves independently with

    i d/dt psi = H_ribbon(k_y + Phi(t)/Ly) psi .

Two complementary calculations are provided:

``spectral_flow``
    Counting argument of Eq. (22): after Phi = 2 pi every branch is shifted
    by one momentum step, so the number of electrons added to edge e in
    sector s is  Delta N_{e,s} = sum over Fermi crossings of sign(v_y).

``flux_insertion``
    Explicit real-time unitary evolution of the many-body Slater determinant
    (all single-particle states with E < mu at Phi = 0), measuring the charge,
    Gamma^{12} and S_z accumulated on each half of the cylinder as a function
    of Phi.  This makes no use of the adiabatic theorem or of edge-state
    labels; it is a direct numerical experiment.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Optional

import numpy as np

from .strip import local_operator, ribbon_hamiltonian


def spectral_flow(crossings, sector_key: Optional[str] = None, tol: float = 0.5):
    """
    Delta N per (edge, sector) after one flux quantum, from the list returned by
    :func:`qwz.strip.fermi_crossings`.  ``sector_key`` (e.g. 'G12') selects the
    quantum number used to label sectors (rounded to +/-1).
    """
    out: Dict = defaultdict(int)
    for c in crossings:
        s = 0
        if sector_key is not None:
            s = int(np.sign(c[sector_key])) if abs(c[sector_key]) > tol else 0
        out[(c["edge"], s)] += int(np.sign(c["vy"]))
    return dict(out)


def ramp(tau):
    """Smooth ramp s(0)=0, s(1)=1 with vanishing first derivative at both ends."""
    return tau - np.sin(2 * np.pi * tau) / (2 * np.pi)


def flux_insertion(h, Lx: int, Ly: int, mu: float, T: float = 200.0,
                   nsteps: int = 2000, ops: Optional[Dict[str, np.ndarray]] = None,
                   n_checkpoints: int = 101, phi_total: float = 2 * np.pi):
    """
    Real-time flux insertion on an Lx x Ly cylinder.

    Parameters
    ----------
    h      : MatrixFourier Bloch Hamiltonian of the model.
    mu     : chemical potential defining the initial Fermi sea.
    T      : total ramp time (units of 1/t); must be long compared with the
             inverse bulk gap for adiabaticity.
    ops    : orbital operators to track (e.g. {'G12': Gamma12, 'Sz': Sz});
             the particle density 'n' is always tracked.

    Returns
    -------
    dict with
      phi        : flux values at the checkpoints,
      left/right : {name: array over checkpoints} totals on each half,
      profile0, profile1 : {name: array over ix} site profiles at Phi=0 and end,
      nocc       : number of occupied states.
    """
    ops = dict(ops or {})
    dim = h.dim
    ops_all = {"n": np.eye(dim)}
    ops_all.update(ops)
    kys = 2 * np.pi * np.arange(Ly) / Ly
    dt = T / nsteps

    # Step 1: initial many-body state = Slater determinant of all ribbon
    #         eigenstates with E < mu, independently for every k_y sector.
    psis = []
    for ky in kys:
        E, V = np.linalg.eigh(ribbon_hamiltonian(h, Lx, ky))
        psis.append(V[:, E < mu].copy())
    nocc = sum(p.shape[1] for p in psis)

    def profiles():
        prof = {}
        for name, O in ops_all.items():
            acc = np.zeros(Lx)
            for P in psis:
                Pr = P.reshape(Lx, dim, -1)
                acc += np.real(np.einsum("xan,ab,xbn->x", Pr.conj(), O, Pr))
            prof[name] = acc
        return prof

    # Step 2: measurement helpers - totals of every tracked operator on the
    #         left and right halves of the cylinder at selected checkpoints.
    check_steps = np.unique(np.round(np.linspace(0, nsteps, n_checkpoints)).astype(int))
    half = Lx // 2
    left = {k: [] for k in ops_all}
    right = {k: [] for k in ops_all}
    phis = []

    def record(step):
        prof = profiles()
        phis.append(phi_total * ramp(step / nsteps))
        for k, p in prof.items():
            left[k].append(p[:half].sum())
            right[k].append(p[half:].sum())
        return prof

    # Step 3: time evolution.  k_y -> k_y + Phi(t)/Ly with a smooth ramp; each
    #         step applies the exact propagator exp(-i H(t_mid) dt) (midpoint rule).
    prof0 = record(0)
    ci = 1
    for step in range(nsteps):
        tau_mid = (step + 0.5) / nsteps
        phi_mid = phi_total * ramp(tau_mid)
        for j, ky in enumerate(kys):
            H = ribbon_hamiltonian(h, Lx, ky + phi_mid / Ly)
            w, V = np.linalg.eigh(H)
            Uexp = (V * np.exp(-1j * w * dt)) @ V.conj().T
            psis[j] = Uexp @ psis[j]
        if ci < len(check_steps) and step + 1 == check_steps[ci]:
            prof1 = record(step + 1)
            ci += 1
    return {
        "phi": np.array(phis),
        "left": {k: np.array(v) for k, v in left.items()},
        "right": {k: np.array(v) for k, v in right.items()},
        "profile0": prof0,
        "profile1": prof1,
        "nocc": nocc,
        "params": dict(Lx=Lx, Ly=Ly, mu=mu, T=T, nsteps=nsteps),
    }
