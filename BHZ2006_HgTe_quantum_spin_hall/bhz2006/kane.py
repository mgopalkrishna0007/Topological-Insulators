r"""Eight-band (and six-band) Kane k.p model: bulk and quantum well.

Construction
------------
The Hamiltonian is first written in the *Cartesian* basis
``(S, X, Y, Z) (x) (up, down)`` where the Kane and Luttinger-Kohn terms have
their simplest form, and is then rotated to the angular-momentum basis used by
BHZ / Novik et al. (2005):

    0: |G6,+1/2>   1: |G6,-1/2>
    2: |G8,+3/2>   3: |G8,+1/2>   4: |G8,-1/2>   5: |G8,-3/2>
    6: |G7,+1/2>   7: |G7,-1/2>

Building the model this way (instead of typing in the 8x8 J-basis matrix)
guarantees that all relative phases are consistent; the tests check Kramers
degeneracy, cubic symmetry, the Luttinger warping formula and Kane's secular
equation.

Cartesian Hamiltonian (energies in eV, lengths in A, e0 = hbar^2/2m0):

* <S|H|S>   = Ec + e0 (1+2F) k^2
* <S|H|a>   = i P k_a                      (a = x, y, z)
* <a|H|b>   = (Ev - Delta/3) d_ab + e0 D_ab(k) + (Delta/3) (L.sigma)_ab
  with  D_xx = L kx^2 + M (ky^2+kz^2),  D_xy = N kx ky, ...,
  L = -(g1+4 g2),  M = -(g1-2 g2),  N = -6 g3.

Quantum well (growth axis z)
----------------------------
k_z -> -i d/dz with Burt-Foreman operator ordering:

* kz A kz   for every second-order diagonal term,
* <X|H|Z> = kx (N+ kz + kz N-),  N+ + N- = N,  N+ - N- = -6 kappa - 2.
  This choice reproduces exactly the {gamma3, kz} + [kappa, kz] structure of
  Novik et al. (2005).

The z axis is discretised on a uniform grid; second-order terms use the
compact 3-point form with parameters at half-integer points, first-order terms
use the Hermitian central difference.  Material parameters at grid points are
cell averages of the step profile, so energies depend smoothly on the well
width d.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .constants import E0
from .materials import Material, HGTE, BARRIER

# ----------------------------------------------------------------------------
# Basis
# ----------------------------------------------------------------------------
S_, X_, Y_, Z_ = 0, 1, 2, 3
UP, DN = 0, 1

BASIS_LABELS = ["G6+1/2", "G6-1/2", "G8+3/2", "G8+1/2",
                "G8-1/2", "G8-3/2", "G7+1/2", "G7-1/2"]
MJ = np.array([0.5, -0.5, 1.5, 0.5, -0.5, -1.5, 0.5, -0.5])
IDX_G6 = [0, 1]
IDX_G8 = [2, 3, 4, 5]
IDX_HH = [2, 5]
IDX_LH = [3, 4]
IDX_G7 = [6, 7]


def _cart(o: int, s: int) -> int:
    """Index of orbital o, spin s in the Cartesian basis."""
    return 2 * o + s


def cart_to_j_unitary() -> np.ndarray:
    """Columns = J-basis states expanded in the Cartesian basis (Novik phases)."""
    U = np.zeros((8, 8), complex)
    r2, r3, r6 = math.sqrt(2), math.sqrt(3), math.sqrt(6)
    U[_cart(S_, UP), 0] = 1
    U[_cart(S_, DN), 1] = 1
    # |3/2,+3/2> = (X + iY) up / sqrt2
    U[_cart(X_, UP), 2] = 1 / r2
    U[_cart(Y_, UP), 2] = 1j / r2
    # |3/2,+1/2> = (X + iY) dn / sqrt6 - sqrt(2/3) Z up
    U[_cart(X_, DN), 3] = 1 / r6
    U[_cart(Y_, DN), 3] = 1j / r6
    U[_cart(Z_, UP), 3] = -math.sqrt(2 / 3)
    # |3/2,-1/2> = -(X - iY) up / sqrt6 - sqrt(2/3) Z dn
    U[_cart(X_, UP), 4] = -1 / r6
    U[_cart(Y_, UP), 4] = 1j / r6
    U[_cart(Z_, DN), 4] = -math.sqrt(2 / 3)
    # |3/2,-3/2> = -(X - iY) dn / sqrt2
    U[_cart(X_, DN), 5] = -1 / r2
    U[_cart(Y_, DN), 5] = 1j / r2
    # |1/2,+1/2> = (X + iY) dn / sqrt3 + Z up / sqrt3
    U[_cart(X_, DN), 6] = 1 / r3
    U[_cart(Y_, DN), 6] = 1j / r3
    U[_cart(Z_, UP), 6] = 1 / r3
    # |1/2,-1/2> = (X - iY) up / sqrt3 - Z dn / sqrt3
    U[_cart(X_, UP), 7] = 1 / r3
    U[_cart(Y_, UP), 7] = -1j / r3
    U[_cart(Z_, DN), 7] = -1 / r3
    return U


UJ = cart_to_j_unitary()

_SIG = [np.array([[0, 1], [1, 0]], complex),
        np.array([[0, -1j], [1j, 0]], complex),
        np.array([[1, 0], [0, -1]], complex)]


def _orb(i: int, j: int) -> np.ndarray:
    """|i><j| on the orbital space (4x4)."""
    m = np.zeros((4, 4), complex)
    m[i, j] = 1
    return m


def _cart_op(orb4: np.ndarray, spin2: np.ndarray | None = None) -> np.ndarray:
    """Orbital (x) spin operator in the Cartesian basis (index 2*o+s)."""
    if spin2 is None:
        spin2 = np.eye(2)
    return np.kron(orb4, spin2)


def _to_j(c: np.ndarray) -> np.ndarray:
    return UJ.conj().T @ c @ UJ


def lsigma_cart() -> np.ndarray:
    """L.sigma restricted to the p orbitals, Cartesian basis (8x8)."""
    out = np.zeros((8, 8), complex)
    pidx = [X_, Y_, Z_]
    for k in range(3):
        Lk = np.zeros((4, 4), complex)
        for a in range(3):
            for b in range(3):
                # (L_k)_{ab} = -i eps_{kab}
                eps = np.zeros((3, 3, 3))
                eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1
                eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
                Lk[pidx[a], pidx[b]] = -1j * eps[k, a, b]
        out += np.kron(Lk, _SIG[k])
    return out


# Constant coefficient matrices in the J basis -----------------------------
_PS = _to_j(_cart_op(_orb(S_, S_)))
_PP = _to_j(_cart_op(_orb(X_, X_) + _orb(Y_, Y_) + _orb(Z_, Z_)))
_XX = _to_j(_cart_op(_orb(X_, X_)))
_YY = _to_j(_cart_op(_orb(Y_, Y_)))
_ZZ = _to_j(_cart_op(_orb(Z_, Z_)))
_XY = _to_j(_cart_op(_orb(X_, Y_) + _orb(Y_, X_)))
_SX = _to_j(_cart_op(_orb(S_, X_)))
_SY = _to_j(_cart_op(_orb(S_, Y_)))
_SZ = _to_j(_cart_op(_orb(S_, Z_)))
_XZ = _to_j(_cart_op(_orb(X_, Z_)))
_YZ = _to_j(_cart_op(_orb(Y_, Z_)))
_LS = _to_j(lsigma_cart())


def time_reversal_j() -> np.ndarray:
    """Unitary part T of the time-reversal operator Theta = T K in the J basis."""
    tc = np.kron(np.eye(4), 1j * _SIG[1])      # i sigma_y on spin, real orbitals
    return UJ.conj().T @ tc @ UJ.conj()


def jz_j() -> np.ndarray:
    """J_z in the J basis (diagonal by construction)."""
    Lz = np.zeros((4, 4), complex)
    Lz[X_, Y_] = -1j
    Lz[Y_, X_] = 1j
    return _to_j(np.kron(Lz, np.eye(2)) + 0.5 * np.kron(np.eye(4), _SIG[2]))


# ----------------------------------------------------------------------------
# Bulk Hamiltonian
# ----------------------------------------------------------------------------
def bulk_hamiltonian(k, mat: Material, nbands: int = 8) -> np.ndarray:
    """Bulk Kane Hamiltonian H(k) in the J basis.

    Parameters
    ----------
    k : (3,) array, wave vector in 1/A
    mat : Material
    nbands : 8 (G6+G8+G7) or 6 (G6+G8, split-off band dropped)
    """
    kx, ky, kz = map(float, k)
    k2 = kx * kx + ky * ky + kz * kz
    L = -(mat.g1 + 4 * mat.g2)
    M = -(mat.g1 - 2 * mat.g2)
    N = -6 * mat.g3
    P = mat.P
    H = (mat.Ec + mat.Aprime * k2) * _PS
    off = 1j * P * (kx * _SX + ky * _SY + kz * _SZ)
    H = H + off + off.conj().T
    H = H + (mat.Ev - mat.Delta / 3) * _PP + (mat.Delta / 3) * _LS
    H = H + E0 * ((L * kx**2 + M * (ky**2 + kz**2)) * _XX
                  + (L * ky**2 + M * (kx**2 + kz**2)) * _YY
                  + (L * kz**2 + M * (kx**2 + ky**2)) * _ZZ
                  + N * kx * ky * _XY)
    xz = E0 * N * kx * kz * _XZ + E0 * N * ky * kz * _YZ
    H = H + xz + xz.conj().T
    if nbands == 6:
        H = H[:6, :6]
    elif nbands != 8:
        raise ValueError("nbands must be 6 or 8")
    return H


def bulk_bands(kpts, mat: Material, nbands: int = 8, return_vecs=False):
    """Eigenvalues (and optionally eigenvectors) along a list of k points."""
    E, V = [], []
    for k in kpts:
        w, v = np.linalg.eigh(bulk_hamiltonian(k, mat, nbands))
        E.append(w)
        V.append(v)
    E = np.array(E)
    if return_vecs:
        return E, np.array(V)
    return E


# ----------------------------------------------------------------------------
# Quantum well
# ----------------------------------------------------------------------------
@dataclass
class QuantumWell:
    """Symmetric barrier/well/barrier structure grown along [001].

    Parameters
    ----------
    d : well width [A]
    well, barrier : materials
    Lb : barrier thickness on each side [A]; wave functions vanish beyond it
    h : grid spacing [A]
    nbands : 8 or 6
    """
    d: float
    well: Material = HGTE
    barrier: Material = BARRIER
    Lb: float = 200.0
    h: float = 0.5
    nbands: int = 8

    # -------------------------------------------------------------- grid
    @cached_property
    def z(self) -> np.ndarray:
        half = self.d / 2 + self.Lb
        n = int(round(2 * half / self.h))
        if n % 2 == 0:          # odd number of points -> z = 0 on the grid
            n += 1
        return (np.arange(n) - (n - 1) / 2) * self.h

    @property
    def N(self) -> int:
        return len(self.z)

    def _frac(self, zc: np.ndarray) -> np.ndarray:
        """Fraction of the cell [zc-h/2, zc+h/2] lying inside the well."""
        a, b = zc - self.h / 2, zc + self.h / 2
        lo, hi = -self.d / 2, self.d / 2
        return np.clip((np.minimum(b, hi) - np.maximum(a, lo)) / self.h, 0, 1)

    def _param(self, name: str, where: str = "node") -> np.ndarray:
        zc = self.z if where == "node" else 0.5 * (self.z[1:] + self.z[:-1])
        f = self._frac(zc)
        return f * getattr(self.well, name) + (1 - f) * getattr(self.barrier, name)

    def profile(self, name: str) -> np.ndarray:
        """Material parameter (attribute of :class:`Material`) on the grid."""
        return self._param(name)

    # ---------------------------------------------------- spatial operators
    def _k2(self, pnode_name=None, half=None) -> sp.csr_matrix:
        """Operator kz p(z) kz = -d/dz p d/dz with p at half points."""
        p = half
        h2 = self.h ** 2
        n = self.N
        main = np.zeros(n)
        main[:-1] += p
        main[1:] += p
        return sp.diags([main / h2, -p / h2, -p / h2], [0, 1, -1], format="csr")

    @cached_property
    def _D(self) -> sp.csr_matrix:
        """Central-difference kz = -i d/dz (Hermitian)."""
        n = self.N
        e = np.ones(n - 1) / (2 * self.h)
        return sp.diags([-1j * e, 1j * e], [1, -1], format="csr")

    def _half(self, name):
        return self._param(name, "half")

    # ------------------------------------------------------- Hamiltonian
    def _terms(self):
        """Return the k-independent part and the in-plane coefficient blocks.

        H(kx, ky) = H0 + kx H1x + ky H1y + kx^2 H2xx + ky^2 H2yy + kx ky H2xy
        All blocks are sparse (8N x 8N) in the ordering index = 8*i + band.
        """
        n = self.N
        I = sp.identity(n, format="csr")

        def dg(v):
            return sp.diags(v, 0, format="csr")

        def kr(op, c):
            return sp.kron(op, sp.csr_matrix(c), format="csr")

        Ec = self._param("Ec")
        Ev = self._param("Ev")
        Dl = self._param("Delta")
        Ap = self._param("Aprime")
        P = np.sqrt(self._param("EP") * E0)
        g1, g2, g3 = self._param("g1"), self._param("g2"), self._param("g3")
        kap = self._param("kappa")
        L = -(g1 + 4 * g2)
        M = -(g1 - 2 * g2)
        N = -6 * g3
        Nm = -3 * g3 + 3 * kap + 1            # N-  (units of e0)
        Np = -3 * g3 - 3 * kap - 1            # N+
        # half-point versions for kz p kz
        g1h, g2h = self._half("g1"), self._half("g2")
        Lh = -(g1h + 4 * g2h)
        Mh = -(g1h - 2 * g2h)
        Aph = self._half("Aprime")

        D = self._D
        H0 = kr(dg(Ec), _PS) + kr(self._k2(half=Aph), _PS)
        Psym = 0.5 * (dg(P) @ D + D @ dg(P))
        t = kr(1j * Psym, _SZ)
        H0 = H0 + t + t.conj().T
        H0 = H0 + kr(dg(Ev - Dl / 3), _PP) + kr(dg(Dl / 3), _LS)
        H0 = H0 + E0 * (kr(self._k2(half=Mh), _XX + _YY) + kr(self._k2(half=Lh), _ZZ))

        H1x = kr(dg(P), 1j * _SX)
        H1x = H1x + H1x.conj().T
        H1y = kr(dg(P), 1j * _SY)
        H1y = H1y + H1y.conj().T
        oxz = E0 * (dg(Np) @ D + D @ dg(Nm))
        t = kr(oxz, _XZ)
        H1x = H1x + t + t.conj().T
        t = kr(oxz, _YZ)
        H1y = H1y + t + t.conj().T

        H2xx = kr(dg(Ap), _PS) + E0 * (kr(dg(L), _XX) + kr(dg(M), _YY + _ZZ))
        H2yy = kr(dg(Ap), _PS) + E0 * (kr(dg(L), _YY) + kr(dg(M), _XX + _ZZ))
        H2xy = E0 * kr(dg(N), _XY)
        blocks = dict(H0=H0, H1x=H1x, H1y=H1y, H2xx=H2xx, H2yy=H2yy, H2xy=H2xy)
        if self.nbands == 6:
            keep = (np.arange(n)[:, None] * 8 + np.arange(6)[None, :]).ravel()
            blocks = {k: v[keep][:, keep].tocsr() for k, v in blocks.items()}
        return blocks

    @cached_property
    def blocks(self):
        return self._terms()

    @property
    def nb(self) -> int:
        return self.nbands

    def hamiltonian(self, kx: float = 0.0, ky: float = 0.0) -> sp.csr_matrix:
        b = self.blocks
        return (b["H0"] + kx * b["H1x"] + ky * b["H1y"] + kx * kx * b["H2xx"]
                + ky * ky * b["H2yy"] + kx * ky * b["H2xy"]).tocsr()

    # ---------------------------------------------------------- solvers
    def solve(self, kx=0.0, ky=0.0, n=16, sigma=0.0):
        """n eigenpairs closest to energy sigma (shift-invert Lanczos)."""
        H = self.hamiltonian(kx, ky)
        w, v = spla.eigsh(H, k=n, sigma=sigma, which="LM")
        o = np.argsort(w)
        return w[o], v[:, o]

    def sector_hamiltonian(self, comps) -> sp.csr_matrix:
        """k=0 Hamiltonian restricted to the band components ``comps``.

        At k_par = 0, m_J is conserved: comps=[0,3,6] (m_J=+1/2: G6, LH, SO)
        and comps=[2] (m_J=+3/2: HH) are exactly decoupled sectors.
        """
        comps = [c for c in comps if c < self.nb]
        H0 = self.blocks["H0"]
        keep = (np.arange(self.N)[:, None] * self.nb + np.array(comps)[None, :]).ravel()
        return H0[keep][:, keep].tocsr()

    def spinor(self, vec: np.ndarray) -> np.ndarray:
        """Reshape an eigenvector to (N, nbands)."""
        return vec.reshape(self.N, self.nb)


def component_weights(qw: QuantumWell, vec: np.ndarray) -> np.ndarray:
    """|f_b|^2 summed over z for each band component b."""
    f = qw.spinor(vec)
    w = np.sum(np.abs(f) ** 2, axis=0)
    return w / w.sum()


def parity(qw: QuantumWell, f: np.ndarray) -> float:
    """<f(z)|f(-z)> / <f|f> for a scalar envelope on the symmetric grid."""
    nrm = np.vdot(f, f).real
    if nrm < 1e-30:
        return 0.0
    return float(np.vdot(f, f[::-1]).real / nrm)
