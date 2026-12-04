r"""The BHZ square-lattice regularisation (paper Eq. 6) and its real-space forms.

Basis per site: (|E1,+>, |H1,+>, |E1,->, |H1,->).  Upper block (paper Eq. 6),
lattice constant a:

    d1 + i d2 = (A/a) [sin(kx a) + i sin(ky a)]
    d3 = M - (2B/a^2) [2 - cos(kx a) - cos(ky a)]
    eps = C - (2D/a^2) [2 - cos(kx a) - cos(ky a)]
    h(k) = eps + d.sigma,     H(k) = diag(h(k), h*(-k)).

Optional extensions (not in BHZ 2006, used for the robustness studies):

* ``bia``  : bulk-inversion-asymmetry coupling Delta (Koenig et al. 2008),
             H_BIA = [[0,0,0,-D],[0,0,D,0],[0,D,0,0],[-D,0,0,0]].
* ``zeeman``: (gE, gH) energies; adds diag(gE, gH, -gE, -gH) (breaks TRS).

Tight-binding form: H(k) = H_on + T_x e^{-i kx a} + T_x^dag e^{+i kx a} + (y),
corresponding to H = sum_r [c^dag_r H_on c_r + (c^dag_{r+x} T_x c_r + h.c.) + ...].
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp

S0 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.array([[1, 0], [0, -1]], complex)

#: inversion (parity) operator: E1 even (s-like), H1 odd (p-like)
PARITY = np.diag([1.0, -1.0, 1.0, -1.0]).astype(complex)
#: time reversal Theta = TR K with Theta|E1+> = |E1->, Theta|E1-> = -|E1+>
TR = np.kron(np.array([[0, -1], [1, 0]], complex), S0)


@dataclass(frozen=True)
class BHZLattice:
    A: float
    B: float
    C: float
    D: float
    M: float
    a: float = 1.0
    bia: float = 0.0
    zeeman: tuple = (0.0, 0.0)

    @classmethod
    def from_params(cls, p, a=1.0, **kw):
        return cls(A=p.A, B=p.B, C=p.C, D=p.D, M=p.M, a=a, **kw)

    def with_(self, **kw):
        return replace(self, **kw)

    # ----------------------------------------------------------- bulk
    def dvec(self, kx, ky):
        a = self.a
        f = 2 - np.cos(kx * a) - np.cos(ky * a)
        return np.array([self.A / a * np.sin(kx * a), self.A / a * np.sin(ky * a),
                         self.M - 2 * self.B / a ** 2 * f])

    def eps(self, kx, ky):
        a = self.a
        return self.C - 2 * self.D / a ** 2 * (2 - np.cos(kx * a) - np.cos(ky * a))

    def h(self, kx, ky):
        d = self.dvec(kx, ky)
        return self.eps(kx, ky) * S0 + d[0] * SX + d[1] * SY + d[2] * SZ

    def extra(self):
        H = np.zeros((4, 4), complex)
        b = self.bia
        H[0, 3], H[1, 2], H[2, 1], H[3, 0] = -b, b, b, -b
        gE, gH = self.zeeman
        H += np.diag([gE, gH, -gE, -gH])
        return H

    def H(self, kx, ky):
        H = np.zeros((4, 4), complex)
        H[:2, :2] = self.h(kx, ky)
        H[2:, 2:] = self.h(-kx, -ky).conj()
        return H + self.extra()

    # --------------------------------------------------- tight binding
    def hoppings(self):
        """(H_on, T_x, T_y) 4x4 matrices."""
        a = self.a
        A, B, C, D, M = self.A, self.B, self.C, self.D, self.M
        hon = (C - 4 * D / a ** 2) * S0 + (M - 4 * B / a ** 2) * SZ
        tx = D / a ** 2 * S0 + B / a ** 2 * SZ + 1j * A / (2 * a) * SX
        ty = D / a ** 2 * S0 + B / a ** 2 * SZ + 1j * A / (2 * a) * SY

        def full(u):
            m = np.zeros((4, 4), complex)
            m[:2, :2] = u
            m[2:, 2:] = u.conj()
            return m
        Hon = full(hon) + self.extra()
        return Hon, full(tx), full(ty)

    def H_from_hoppings(self, kx, ky):
        Hon, Tx, Ty = self.hoppings()
        a = self.a
        ex, ey = np.exp(-1j * kx * a), np.exp(-1j * ky * a)
        return Hon + Tx * ex + Tx.conj().T / ex + Ty * ey + Ty.conj().T / ey

    # ---------------------------------------------------------- ribbon
    def ribbon(self, kx, Ny, disorder=None):
        """Strip infinite along x, Ny sites along y (open). 4Ny x 4Ny."""
        Hon, Tx, Ty = self.hoppings()
        a = self.a
        e = np.exp(-1j * kx * a)
        h0 = Hon + Tx * e + Tx.conj().T / e
        H = np.kron(np.eye(Ny), h0)
        H += np.kron(np.eye(Ny, k=-1), Ty) + np.kron(np.eye(Ny, k=1), Ty.conj().T)
        if disorder is not None:
            H += np.kron(np.diag(disorder), np.eye(4))
        return H

    # ------------------------------------------------------ real space
    def realspace(self, mask, onsite=None):
        """Sparse Hamiltonian on the sites where ``mask[ix, iy]`` is True.

        Returns (H, index) where index[ix, iy] is the site number or -1.
        ``onsite`` adds a local term: shape (nx, ny) for a scalar potential or
        (nx, ny, 4, 4) for an arbitrary Hermitian 4x4 matrix per site.
        """
        Hon, Tx, Ty = self.hoppings()
        nx, ny = mask.shape
        index = -np.ones((nx, ny), int)
        sites = np.argwhere(mask)
        index[sites[:, 0], sites[:, 1]] = np.arange(len(sites))
        rows, cols, vals = [], [], []

        def add(i, j, m):
            r = 4 * i + np.repeat(np.arange(4), 4)
            c = 4 * j + np.tile(np.arange(4), 4)
            rows.append(r)
            cols.append(c)
            vals.append(m.ravel())

        for n, (ix, iy) in enumerate(sites):
            m = Hon.copy()
            if onsite is not None:
                o = onsite[ix, iy]
                m = m + (o * np.eye(4) if np.ndim(o) == 0 else o)
            add(n, n, m)
            if ix + 1 < nx and index[ix + 1, iy] >= 0:
                j = index[ix + 1, iy]
                add(j, n, Tx)
                add(n, j, Tx.conj().T)
            if iy + 1 < ny and index[ix, iy + 1] >= 0:
                j = index[ix, iy + 1]
                add(j, n, Ty)
                add(n, j, Ty.conj().T)
        N = 4 * len(sites)
        H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows),
                           np.concatenate(cols))), shape=(N, N))
        return H, index


def bhz_toy(M=-0.2, A=1.0, B=-1.0, C=0.0, D=0.0, a=1.0, **kw):
    """Dimensionless model used for clean illustrations (units: |B|/a^2)."""
    return BHZLattice(A=A, B=B, C=C, D=D, M=M, a=a, **kw)


# ------------------------------------------------------------- local terms
#: TR-even, inversion-odd block-mixing matrix (BIA form, Koenig et al. 2008)
BIA_MATRIX = np.zeros((4, 4), complex)
BIA_MATRIX[0, 3], BIA_MATRIX[1, 2], BIA_MATRIX[2, 1], BIA_MATRIX[3, 0] = -1, 1, 1, -1
#: TR-odd block-mixing matrix: in-plane Zeeman coupling of E1+ <-> E1-
INPLANE_ZEEMAN_E1 = np.zeros((4, 4), complex)
INPLANE_ZEEMAN_E1[0, 2] = INPLANE_ZEEMAN_E1[2, 0] = 1


def random_onsite(kind, W, shape, rng):
    """Random local disorder of strength W (uniform in [-W/2, W/2]).

    kind = 'scalar'   : Anderson potential (TR-even, conserves the block index)
           'bia'      : random BIA-type coupling (TR-even, mixes the blocks)
           'magnetic' : random in-plane Zeeman on E1 (TR-odd, mixes the blocks)
    """
    v = rng.uniform(-W / 2, W / 2, size=shape)
    if kind == "scalar":
        return v
    mat = {"bia": BIA_MATRIX, "magnetic": INPLANE_ZEEMAN_E1}[kind]
    return v[..., None, None] * mat
