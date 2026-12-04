"""
Lattice models of Qi, Wu & Zhang, PRB 74, 085308 (2006).

All energies are in units of the hopping t (t = 1 by default).

Kinetic term
------------
The paper never writes eps(k) explicitly.  Reading off the band edges of
Figs. 2(a) and 3(a) fixes it uniquely (see the report, Sec. "Inferred
parameters"):

    eps(k) = -2 t (cos kx + cos ky),

i.e. ordinary nearest-neighbour hopping, which reduces to t k^2 - 4t near
k = 0 (the lattice version of gamma1 k^2 / 2m).

Models
------
* ``QAHModel``  - two-band quantum anomalous Hall model, Eqs. (1) and (7)
      H(k) = eps(k) + V d(k).sigma,
      d = (sin ky, -sin kx, c (2 - cos kx - cos ky - e_s)).
* ``QSHModel``  - 2D Luttinger spin-Hall insulator, Eqs. (12), (15), (18)
      H(k) = eps(k) + V sum_{a=3,4,5} d_a(k) Gamma^a,
      d3 = -sqrt3 sin kx sin ky,  d4 = sqrt3 (cos kx - cos ky),
      d5 = 2 - e_s - cos kx - cos ky,
  available either in the J = 3/2 basis (Gamma matrices built from spin-3/2
  operators) or in the Gamma^{12}-diagonal basis of Eq. (15).
  Optional extras:
    - ``c_mirror``: mirror-symmetry-breaking term of Eq. (23), lattice
      regularised as  H_a = -sqrt3 c V (sin ky Gamma^1 + sin kx Gamma^2);
    - ``lam_tr``: a *time-reversal-symmetric* constant term lam*Gamma^1 that
      also anticommutes with Gamma^{12} (used only in the "beyond the paper"
      Z2 discussion).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .fourier import COS_X, COS_Y, ONE, SIN_X, SIN_Y, FourierPoly, MatrixFourier
from .matrices import (GAMMA, G12, G34, PAULI, Sz32, block_diagonalising_unitary, s0)

SQ3 = np.sqrt(3.0)


def eps_nn(t: float = 1.0) -> FourierPoly:
    """eps(k) = -2t (cos kx + cos ky)."""
    return -2.0 * t * (COS_X + COS_Y)


# ===================================================================== QAH
@dataclass
class QAHModel:
    """Two-band QAH model, Eq. (7).  Defaults are the Fig. 2 parameters."""

    es: float = 0.5
    c: float = 1.0
    V: float = 3.0  # t/V = 1/3  (Fig. 2)
    t: float = 1.0
    eps: Optional[FourierPoly] = None

    def __post_init__(self):
        if self.eps is None:
            self.eps = eps_nn(self.t)
        self.d: List[FourierPoly] = [
            SIN_Y,
            -1.0 * SIN_X,
            self.c * (2.0 - COS_X - COS_Y - self.es),
        ]
        h = MatrixFourier(2).add(self.eps, s0)
        for da, sa in zip(self.d, PAULI):
            h.add(self.V * da, sa)
        self.h = h
        self.dim = 2
        self.orbitals_per_site = 2

    def dvec(self, kx, ky):
        """d(k) as a real array (..., 3)."""
        return np.stack([np.real(da(kx, ky)) for da in self.d], axis=-1)

    def dvec_grad(self, kx, ky):
        gx, gy = zip(*[da.grad(kx, ky) for da in self.d])
        return np.real(np.stack(gx, -1)), np.real(np.stack(gy, -1))

    def winding_prediction(self) -> int:
        """
        Analytic skyrmion number n = (1/4pi) int d.(dx d x dy d) from the four
        Dirac points (0,0), (pi,0), (0,pi), (pi,pi), each contributing
        (orientation/2) * sign(d_z).  Valid for c > 0.
        """
        m = {
            (0, 0): -self.es,
            (1, 0): 2 - self.es,
            (0, 1): 2 - self.es,
            (1, 1): 4 - self.es,
        }
        orient = {(0, 0): +1, (1, 0): -1, (0, 1): -1, (1, 1): +1}
        n = sum(0.5 * orient[K] * np.sign(self.c * m[K]) for K in m)
        return int(round(n))


# ===================================================================== QSH
@dataclass
class QSHModel:
    """
    2D Luttinger spin-Hall insulator, Eqs. (12)/(15)/(18).

    Defaults are the Fig. 3 parameters: e_s = 0.5 and V = 4t.  (The Fig. 3
    caption prints t/V = 4, which would close the bulk gap; V/t = 4 reproduces
    every band edge of Fig. 3(a), so the caption has t/V and V/t swapped.)

    basis = "j32"   : J = 3/2 basis (|3/2>, |1/2>, |-1/2>, |-3/2>)
    basis = "block" : Gamma^{12}-diagonal basis of Eq. (15)
    """

    es: float = 0.5
    V: float = 4.0
    t: float = 1.0
    c_mirror: float = 0.0
    lam_tr: float = 0.0
    basis: str = "j32"
    eps: Optional[FourierPoly] = None

    def __post_init__(self):
        if self.eps is None:
            self.eps = eps_nn(self.t)
        self.d = [
            -SQ3 * (SIN_X * SIN_Y),
            SQ3 * (COS_X - COS_Y),
            (2.0 - self.es) - COS_X - COS_Y,
        ]
        if self.basis == "j32":
            U = np.eye(4, dtype=complex)
        elif self.basis == "block":
            U = block_diagonalising_unitary()
        else:
            raise ValueError("basis must be 'j32' or 'block'")
        self.U = U
        T = lambda M: U.conj().T @ M @ U  # noqa: E731  (operator in chosen basis)
        G = [T(g) for g in GAMMA]
        self.Gamma = G
        self.Gamma12 = T(G12)
        self.Gamma34 = T(G34)
        self.Sz = T(Sz32)

        h = MatrixFourier(4).add(self.eps, np.eye(4))
        for da, Ga in zip(self.d, G[2:]):
            h.add(self.V * da, Ga)
        if self.c_mirror != 0.0:
            # Eq. (23):  H_a = V [d1 Gamma^1 + d2 Gamma^2],  d1 = -sqrt3 c ky,
            # d2 = -sqrt3 c kx  ->  lattice regularisation k -> sin k.
            h.add(-SQ3 * self.c_mirror * self.V * SIN_Y, G[0])
            h.add(-SQ3 * self.c_mirror * self.V * SIN_X, G[1])
        if self.lam_tr != 0.0:
            h.add(self.lam_tr * ONE, G[0])
        self.h = h
        self.dim = 4
        self.orbitals_per_site = 4

    def dvec(self, kx, ky):
        return np.stack([np.real(da(kx, ky)) for da in self.d], axis=-1)

    def dvec_grad(self, kx, ky):
        gx, gy = zip(*[da.grad(kx, ky) for da in self.d])
        return np.real(np.stack(gx, -1)), np.real(np.stack(gy, -1))

    def sector_model(self, sign: int = +1) -> QAHModel:
        """
        The Gamma^{12} = sign block of Eq. (15) as a two-band model
        eps(k) + sign * V d(k).sigma  (only meaningful without c_mirror/lam_tr).
        """
        m = QAHModel.__new__(QAHModel)
        m.es, m.c, m.V, m.t, m.eps = self.es, 1.0, self.V, self.t, self.eps
        m.d = [sign * da for da in self.d]
        h = MatrixFourier(2).add(self.eps, s0)
        for da, sa in zip(m.d, PAULI):
            h.add(self.V * da, sa)
        m.h, m.dim, m.orbitals_per_site = h, 2, 2
        return m


# ===================================================== continuum Luttinger model
def luttinger_continuum(k, gamma1: float = 1.0, gamma2: float = 1.0, m: float = 1.0,
                        form: str = "gamma"):
    """
    3D Luttinger Hamiltonian at momentum k = (kx, ky, kz).

    form = "gamma": eps(k) + V d_a(k) Gamma^a with the d_a of Eq. (10);
    form = "spin" : (gamma1 + 5/2 gamma2) k^2/2m - (gamma2/m) (S.k)^2.
    The two are identical (tested), confirming the sign of (S.k)^2.
    """
    from .matrices import Sx32, Sy32  # local import to keep namespace small

    kx, ky, kz = k
    k2 = kx * kx + ky * ky + kz * kz
    if form == "spin":
        Sk = kx * Sx32 + ky * Sy32 + kz * Sz32
        return (gamma1 + 2.5 * gamma2) * k2 / (2 * m) * np.eye(4) - gamma2 / m * Sk @ Sk
    eps = gamma1 * k2 / (2 * m)
    V = gamma2 / m
    d = [
        -SQ3 * ky * kz,
        -SQ3 * kx * kz,
        -SQ3 * kx * ky,
        -SQ3 / 2 * (kx * kx - ky * ky),
        -0.5 * (2 * kz * kz - kx * kx - ky * ky),
    ]
    return eps * np.eye(4) + V * sum(da * Ga for da, Ga in zip(d, GAMMA))


def luttinger_2d_continuum_dvec(kx, ky, es):
    """d_{3,4,5} of Eq. (12) (continuum 2D model, <kz> = 0, <kz^2> = e_s)."""
    return np.stack(
        [
            -SQ3 * kx * ky,
            -SQ3 / 2 * (kx ** 2 - ky ** 2),
            -0.5 * (2 * es - kx ** 2 - ky ** 2),
        ],
        axis=-1,
    )
