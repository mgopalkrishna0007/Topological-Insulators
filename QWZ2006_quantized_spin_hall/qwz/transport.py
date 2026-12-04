"""
Two-terminal ballistic conductance (Sec. IV, Eq. 24 and Fig. 4).

Geometry: a ribbon of width Lx (open along x) carrying current along y.

``mode_count``      number of right-moving (v_y > 0) propagating channels at
                    energy E; for a clean ribbon the Landauer conductance is
                    G = (e^2/h) * mode_count  (one channel per mode).
``rgf_transmission`` Landauer-Buttiker transmission through a finite
                    scattering region of length Ly between two semi-infinite
                    clean leads, via the recursive Green's function (RGF)
                    method with Sancho-Rubio lead self-energies and the
                    Fisher-Lee/Caroli formula  T = Tr[Gamma_L G Gamma_R G^dag].
                    Optional on-site Anderson disorder (spin- and
                    Gamma^{12}-independent) tests the robustness of the
                    edge-state plateau.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .strip import ribbon_bands


# ------------------------------------------------------------------ mode count
def mode_count(h, Lx: int, energies, nk: int = 4001):
    """Number of propagating modes with v_y > 0 at each energy (clean ribbon)."""
    kys = np.linspace(-np.pi, np.pi, nk)
    E = ribbon_bands(h, Lx, kys)  # (nk, nb)
    energies = np.atleast_1d(energies)
    counts = np.zeros(len(energies), int)
    for m in range(E.shape[1]):
        e1, e2 = E[:-1, m], E[1:, m]
        for i, mu in enumerate(energies):
            # upward crossings (v>0) minus nothing: count only E increasing through mu
            counts[i] += np.sum((e1 < mu) & (e2 >= mu))
    return counts


# --------------------------------------------------------------------- RGF
def slice_matrices(h, Lx: int):
    """
    Slice Hamiltonian H0 (a column of Lx sites) and inter-slice hopping H1 with
    H_{y, y+1} = H1, built from the hopping matrices T_R of h (|R_y| <= 1).
    """
    d = h.dim
    n = Lx * d
    H0 = np.zeros((n, n), complex)
    H1 = np.zeros((n, n), complex)
    for (Rx, Ry), Tm in h.hop.items():
        if abs(Ry) > 1:
            raise ValueError("only nearest-neighbour hopping along y supported")
        for ix in range(Lx):
            jx = ix + Rx
            if not (0 <= jx < Lx):
                continue
            blk = (slice(ix * d, (ix + 1) * d), slice(jx * d, (jx + 1) * d))
            if Ry == 0:
                H0[blk] += Tm
            elif Ry == 1:
                H1[blk] += Tm  # <x,y| H |x+Rx, y+1>
    return H0, H1


def surface_green(E, H0, H1, eta=1e-9, tol=1e-12, maxiter=200):
    """
    Sancho-Rubio decimation.  Returns (gR, gL): surface Green's functions of
    the semi-infinite lead extending to +y (right lead, its first slice
    couples backwards through H1^dag) and to -y (left lead).
    """
    n = H0.shape[0]
    z = (E + 1j * eta) * np.eye(n)
    # right-extending lead: chain ... slice0 -H1- slice1 -H1- ...
    a, b = H1.copy(), H1.conj().T.copy()
    es = H0.copy()
    e = H0.copy()
    for _ in range(maxiter):
        g = np.linalg.inv(z - e)
        agb = a @ g @ b
        bga = b @ g @ a
        es = es + agb
        e = e + agb + bga
        a = a @ g @ a
        b = b @ g @ b
        if np.max(np.abs(a)) < tol and np.max(np.abs(b)) < tol:
            break
    gR = np.linalg.inv(z - es)  # surface of lead extending to +y
    a, b = H1.conj().T.copy(), H1.copy()
    es = H0.copy()
    e = H0.copy()
    for _ in range(maxiter):
        g = np.linalg.inv(z - e)
        agb = a @ g @ b
        bga = b @ g @ a
        es = es + agb
        e = e + agb + bga
        a = a @ g @ a
        b = b @ g @ b
        if np.max(np.abs(a)) < tol and np.max(np.abs(b)) < tol:
            break
    gL = np.linalg.inv(z - es)  # surface of lead extending to -y
    return gR, gL


def rgf_transmission(h, Lx: int, Ly: int, E: float, W: float = 0.0,
                     rng: Optional[np.random.Generator] = None, eta: float = 1e-9,
                     disorder_terms=None):
    """
    Two-terminal transmission T(E) through Ly disordered slices.

    W : width of the uniform on-site disorder distribution [-W/2, W/2]
        (identity in orbital space -> preserves Gamma^{12} and time reversal).
    disorder_terms : optional list of (W_i, M_i): every site of the scattering
        region additionally receives u_i M_i with u_i uniform in [-W_i/2, W_i/2]
        (e.g. M = Gamma^1: time-reversal symmetric but Gamma^{12}-mixing).
    """
    # Step 1: slice Hamiltonian, inter-slice hopping and lead self-energies
    #         Sigma_{L,R} from the Sancho-Rubio surface Green's functions.
    H0, H1 = slice_matrices(h, Lx)
    n = H0.shape[0]
    d = h.dim
    gR, gL = surface_green(E, H0, H1, eta)
    SigL = H1.conj().T @ gL @ H1
    SigR = H1 @ gR @ H1.conj().T
    GamL = 1j * (SigL - SigL.conj().T)
    GamR = 1j * (SigR - SigR.conj().T)
    z = (E + 1j * eta) * np.eye(n)
    if rng is None:
        rng = np.random.default_rng()
    # Step 2: forward recursion slice by slice (adding disorder on the fly)
    #         to obtain the corner Green's function G_{1N}.
    G11 = None
    G1n = None
    Gnn = None
    for y in range(Ly):
        Hy = H0.copy()
        if W > 0:
            Hy = Hy + np.kron(np.diag(rng.uniform(-W / 2, W / 2, Lx)), np.eye(d))
        for Wi, Mi in (disorder_terms or []):
            if Wi > 0:
                Hy = Hy + np.kron(np.diag(rng.uniform(-Wi / 2, Wi / 2, Lx)), Mi)
        if y == 0:
            Gnn = np.linalg.inv(z - Hy - SigL - (SigR if Ly == 1 else 0))
            G1n = Gnn
        else:
            extra = SigR if y == Ly - 1 else 0
            Gnn = np.linalg.inv(z - Hy - extra - H1.conj().T @ Gnn @ H1)
            G1n = G1n @ H1 @ Gnn
    # Step 3: Caroli / Fisher-Lee formula  T = Tr[Gamma_L G Gamma_R G^dag].
    T = np.real(np.trace(GamL @ G1n @ GamR @ G1n.conj().T))
    return T
