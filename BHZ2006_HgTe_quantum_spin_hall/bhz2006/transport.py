r"""Landauer-Buttiker transport for the BHZ lattice model (no external packages).

Method
------
* Device: arbitrary set of lattice sites (boolean mask), sparse Hamiltonian
  from :meth:`BHZLattice.realspace`.
* Leads: semi-infinite strips of the same lattice, optionally with an onsite
  shift (doping) ``U``.  The surface Green's function is obtained with the
  Lopez Sancho-Rubio decimation; Sigma = V g_s V^dag.
* Green's function: sparse LU of (E + i eta - H - sum Sigma); only the columns
  belonging to lead interfaces are solved for.
* Transmission T_pq = Tr[Gamma_p G_pq Gamma_q G_pq^dag]  (from q to p).
* Multi-terminal resistances from the Landauer-Buttiker equations
  I_p = sum_q (T_qp V_p - T_pq V_q)  (units e^2/h, voltages in units of e).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .lattice import BHZLattice


# ----------------------------------------------------------------- leads
def surface_gf(E, H00, V, eta=1e-9, tol=1e-12, maxit=200):
    """Surface Green's function of a semi-infinite chain of cells.

    The chain is ..., cell 0 (surface), cell 1, cell 2, ... with
    H_{n,n} = H00 and H_{n,n+1} = V.
    """
    n = H00.shape[0]
    z = (E + 1j * eta) * np.eye(n)
    es = H00.copy()
    e = H00.copy()
    a = V.copy()
    b = V.conj().T.copy()
    for _ in range(maxit):
        g = np.linalg.inv(z - e)
        agb = a @ g @ b
        bga = b @ g @ a
        es = es + agb
        e = e + agb + bga
        a = a @ g @ a
        b = b @ g @ b
        if np.abs(a).max() < tol and np.abs(b).max() < tol:
            break
    return np.linalg.inv(z - es)


@dataclass
class Lead:
    """A lead attached to a row/column of device sites.

    sites : list of device site indices on the interface, ordered along the
            lead cross-section
    H00   : cell Hamiltonian of the lead (4 w x 4 w)
    V     : coupling from the surface cell (cell 0, which is *inside the lead*)
            to the next lead cell
    Vc    : coupling matrix  H_{device interface, lead cell 0}
    """
    name: str
    sites: list
    H00: np.ndarray
    V: np.ndarray
    Vc: np.ndarray

    def sigma(self, E, eta=1e-9):
        g = surface_gf(E, self.H00, self.V, eta)
        return self.Vc @ g @ self.Vc.conj().T


def _strip_cell(model: BHZLattice, w, along, U=0.0, t_scale=1.0):
    """Cell Hamiltonian of a strip of width w, hopping matrix to next cell.

    along = '+x', '-x', '+y', '-y' is the direction in which the lead extends.
    Returns (H00, V, T_dev) where T_dev is the hopping from the device site
    into the first lead cell (H_{lead0, dev} block per site).
    """
    Hon, Tx, Ty = model.hoppings()
    Hon = Hon + U * np.eye(4)
    if along in ("+x", "-x"):
        Tin, Tcross = Tx, Ty        # along the lead / across the strip
    else:
        Tin, Tcross = Ty, Tx
    H00 = np.kron(np.eye(w), Hon) + np.kron(np.eye(w, k=-1), Tcross) \
        + np.kron(np.eye(w, k=1), Tcross.conj().T)
    # H_{n+1,n} = Tin for cells ordered along +x/+y
    if along[0] == "+":
        V = np.kron(np.eye(w), Tin.conj().T)       # H_{n, n+1}
        Vc = np.kron(np.eye(w), Tin.conj().T) * t_scale   # H_{dev, lead0}
    else:
        V = np.kron(np.eye(w), Tin)
        Vc = np.kron(np.eye(w), Tin) * t_scale
    return H00, V, Vc


def make_lead(model, name, sites, along, U=0.0, t_scale=1.0):
    H00, V, Vc = _strip_cell(model, len(sites), along, U, t_scale)
    return Lead(name=name, sites=list(sites), H00=H00, V=V, Vc=Vc)


# ------------------------------------------------------------- solver
@dataclass
class Device:
    model: BHZLattice
    mask: np.ndarray
    onsite: np.ndarray | None = None
    leads: list = field(default_factory=list)

    def __post_init__(self):
        self.H, self.index = self.model.realspace(self.mask, self.onsite)

    def add_lead(self, name, cells, along, U=0.0, t_scale=1.0):
        """cells: list of (ix, iy) device cells forming the interface."""
        sites = [self.index[ix, iy] for ix, iy in cells]
        assert min(sites) >= 0, "lead attached to a missing site"
        self.leads.append(make_lead(self.model, name, sites, along, U, t_scale))

    def _dofs(self, lead):
        return np.concatenate([4 * s + np.arange(4) for s in lead.sites])

    def transmission_matrix(self, E, eta=1e-9):
        """Landauer-Buttiker transmission T[p, q] (lead q -> lead p) at energy E."""
        # Step 1: lead self-energies Sigma_p(E) from the Sancho-Rubio surface
        #         Green's functions, and the device DOFs each lead couples to.
        n = self.H.shape[0]
        sig = [ld.sigma(E, eta) for ld in self.leads]
        dofs = [self._dofs(ld) for ld in self.leads]
        Mx = (E + 1j * eta) * sp.identity(n, format="csc") - self.H.tocsc()
        Mx = Mx.tolil()
        for s, d in zip(sig, dofs):
            Mx[np.ix_(d, d)] = Mx[np.ix_(d, d)] - s
        # Step 2: sparse LU factorisation of  (E + i eta) - H - sum_p Sigma_p.
        lu = spla.splu(Mx.tocsc())
        # Step 3: broadening matrices Gamma_p = i (Sigma_p - Sigma_p^dag), and the
        #         Caroli formula T_pq = Tr[Gamma_p G_pq Gamma_q G_pq^dag] using
        #         one sparse solve per source lead q.
        gam = [1j * (s - s.conj().T) for s in sig]
        nl = len(self.leads)
        T = np.zeros((nl, nl))
        for q in range(nl):
            rhs = np.zeros((n, len(dofs[q])), complex)
            rhs[dofs[q], np.arange(len(dofs[q]))] = 1
            X = lu.solve(rhs)
            for p in range(nl):
                if p == q:
                    continue
                Gpq = X[dofs[p]]
                T[p, q] = np.real(np.trace(gam[p] @ Gpq @ gam[q] @ Gpq.conj().T))
        return T


    def injected_density(self, E, lead=0, eta=1e-9):
        """Spectral density injected from one lead, A = G Gamma_lead G^dag,
        returned per site and orbital as an array (n_sites, 4)."""
        n = self.H.shape[0]
        sig = [ld.sigma(E, eta) for ld in self.leads]
        dofs = [self._dofs(ld) for ld in self.leads]
        Mx = ((E + 1j * eta) * sp.identity(n, format="csc") - self.H.tocsc()).tolil()
        for s_, d in zip(sig, dofs):
            Mx[np.ix_(d, d)] = Mx[np.ix_(d, d)] - s_
        lu = spla.splu(Mx.tocsc())
        d = dofs[lead]
        rhs = np.zeros((n, len(d)), complex)
        rhs[d, np.arange(len(d))] = 1
        X = lu.solve(rhs)
        gam = 1j * (sig[lead] - sig[lead].conj().T)
        A = np.einsum("ij,jk,ik->i", X, gam, X.conj()).real
        return A.reshape(-1, 4)


# ---------------------------------------------------- Landauer-Buttiker
def conductance_matrix(T):
    """G with I = G V (units e^2/h): G_pp = sum_{q!=p} T_qp, G_pq = -T_pq."""
    G = -T.copy()
    np.fill_diagonal(G, 0)
    np.fill_diagonal(G, T.sum(axis=0) - np.diag(T))
    return G


def four_terminal_resistance(T, i_src, i_drn, v_p, v_m, ground=None):
    """R_{src drn, p m} = (V_p - V_m)/I for current I from src to drn (h/e^2)."""
    n = T.shape[0]
    G = conductance_matrix(T)
    ground = i_drn if ground is None else ground
    keep = [i for i in range(n) if i != ground]
    I = np.zeros(n)
    I[i_src] = 1.0
    I[i_drn] = -1.0
    V = np.zeros(n)
    V[keep] = np.linalg.solve(G[np.ix_(keep, keep)], I[keep])
    return V[v_p] - V[v_m]


def helical_ring_T(n):
    """Ideal helical edge network: n contacts on a ring, perfect transmission
    to both neighbours (one channel each way)."""
    T = np.zeros((n, n))
    for p in range(n):
        T[(p + 1) % n, p] = 1
        T[(p - 1) % n, p] += 1
    return T


# ------------------------------------------------------------ geometries
def two_terminal(model, Nx, Ny, U_lead=0.0, onsite=None):
    mask = np.ones((Nx, Ny), bool)
    dev = Device(model, mask, onsite)
    dev.add_lead("L", [(0, iy) for iy in range(Ny)], "-x", U_lead)
    dev.add_lead("R", [(Nx - 1, iy) for iy in range(Ny)], "+x", U_lead)
    return dev


def hall_bar(model, Nx=120, Ny=50, wp=16, xp=(30, 74), U_lead=0.0, U_probe=None,
             t_probe=1.0, onsite=None):
    """Six-terminal Hall bar (paper Fig. 3A).

    Leads: 0 = L, 1 = R, 2 = mu1 (top, left), 3 = mu2 (top, right),
           4 = mu3 (bottom, left), 5 = mu4 (bottom, right).
    Probes of width ``wp`` start at x = xp[0], xp[1]; ``t_probe`` < 1 makes
    them weakly coupled (tunnelling, non-invasive) voltage probes.
    """
    U_probe = U_lead if U_probe is None else U_probe
    mask = np.ones((Nx, Ny), bool)
    dev = Device(model, mask, onsite)
    dev.add_lead("L", [(0, iy) for iy in range(Ny)], "-x", U_lead)
    dev.add_lead("R", [(Nx - 1, iy) for iy in range(Ny)], "+x", U_lead)
    for name, x0, iy, along in [("mu1", xp[0], Ny - 1, "+y"), ("mu2", xp[1], Ny - 1, "+y"),
                                ("mu3", xp[0], 0, "-y"), ("mu4", xp[1], 0, "-y")]:
        dev.add_lead(name, [(x0 + i, iy) for i in range(wp)], along, U_probe, t_probe)
    return dev
