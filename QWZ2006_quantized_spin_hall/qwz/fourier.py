"""
Exact representation of lattice (tight-binding) functions as finite Fourier
polynomials

    f(k) = sum_R  c_R  exp(i k . R),      R = (Rx, Ry) in Z^2.

Every Bloch Hamiltonian in Qi-Wu-Zhang (PRB 74, 085308, 2006) is built from
cos k_i and sin k_i, so this representation is *exact*: it gives

  * f(k) and its analytic gradient on arbitrary k-grids (vectorised),
  * the real-space hopping amplitudes needed to build ribbons / cylinders,

without any finite-difference error.

Convention
----------
For a single-particle Hamiltonian H = sum_k c_k^dag h(k) c_k with
c_k = N^{-1/2} sum_x e^{-i k x} c_x one finds

    sum_k e^{i k R} c_k^dag c_k = sum_x c_x^dag c_{x+R},

so the coefficient of e^{ik.R} is the matrix element <x| h |x+R>.  A plane
wave psi_x = e^{ik.x} u then satisfies (H psi)_x = h(k) psi_x, i.e. this is the
physical (first-quantised) convention; edge chiralities computed from ribbons
built with it are therefore unambiguous.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Tuple, Union

import numpy as np

Vec = Tuple[int, int]
Number = Union[int, float, complex]


class FourierPoly:
    """Finite Fourier polynomial  f(k) = sum_R c_R e^{i k.R}  on Z^2."""

    __slots__ = ("coef",)

    def __init__(self, coef: Dict[Vec, complex] | None = None):
        self.coef: Dict[Vec, complex] = {}
        if coef:
            for R, c in coef.items():
                if c != 0:
                    self.coef[(int(R[0]), int(R[1]))] = complex(c)

    # ------------------------------------------------------------------ algebra
    @staticmethod
    def const(c: Number) -> "FourierPoly":
        return FourierPoly({(0, 0): c})

    def __add__(self, other: "FourierPoly | Number") -> "FourierPoly":
        if not isinstance(other, FourierPoly):
            other = FourierPoly.const(other)
        out = defaultdict(complex, self.coef)
        for R, c in other.coef.items():
            out[R] += c
        return FourierPoly({R: c for R, c in out.items() if abs(c) > 1e-15})

    __radd__ = __add__

    def __neg__(self) -> "FourierPoly":
        return FourierPoly({R: -c for R, c in self.coef.items()})

    def __sub__(self, other: "FourierPoly | Number") -> "FourierPoly":
        if not isinstance(other, FourierPoly):
            other = FourierPoly.const(other)
        return self + (-other)

    def __rsub__(self, other: Number) -> "FourierPoly":
        return FourierPoly.const(other) - self

    def __mul__(self, other: "FourierPoly | Number") -> "FourierPoly":
        if not isinstance(other, FourierPoly):
            return FourierPoly({R: c * other for R, c in self.coef.items()})
        out: Dict[Vec, complex] = defaultdict(complex)
        for R1, c1 in self.coef.items():
            for R2, c2 in other.coef.items():
                out[(R1[0] + R2[0], R1[1] + R2[1])] += c1 * c2
        return FourierPoly({R: c for R, c in out.items() if abs(c) > 1e-15})

    __rmul__ = __mul__

    # ------------------------------------------------------------- evaluation
    def __call__(self, kx, ky):
        """Evaluate on (broadcastable) arrays kx, ky."""
        kx = np.asarray(kx, dtype=float)
        ky = np.asarray(ky, dtype=float)
        val = np.zeros(np.broadcast(kx, ky).shape, dtype=complex)
        for (Rx, Ry), c in self.coef.items():
            val = val + c * np.exp(1j * (Rx * kx + Ry * ky))
        return val

    def grad(self, kx, ky):
        """Analytic gradient (df/dkx, df/dky)."""
        kx = np.asarray(kx, dtype=float)
        ky = np.asarray(ky, dtype=float)
        shape = np.broadcast(kx, ky).shape
        gx = np.zeros(shape, dtype=complex)
        gy = np.zeros(shape, dtype=complex)
        for (Rx, Ry), c in self.coef.items():
            ph = c * np.exp(1j * (Rx * kx + Ry * ky))
            gx = gx + 1j * Rx * ph
            gy = gy + 1j * Ry * ph
        return gx, gy

    def is_real(self, tol: float = 1e-12) -> bool:
        """True if f(k) is real for all k, i.e. c_{-R} = conj(c_R)."""
        for R, c in self.coef.items():
            cm = self.coef.get((-R[0], -R[1]), 0.0)
            if abs(cm - np.conj(c)) > tol:
                return False
        return True

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        terms = ", ".join(f"{R}: {c:.4g}" for R, c in sorted(self.coef.items()))
        return f"FourierPoly({{{terms}}})"


# ------------------------------------------------------------- building blocks
ONE = FourierPoly.const(1.0)
COS_X = FourierPoly({(1, 0): 0.5, (-1, 0): 0.5})
COS_Y = FourierPoly({(0, 1): 0.5, (0, -1): 0.5})
# sin k = (e^{ik} - e^{-ik}) / (2i) = -i/2 e^{ik} + i/2 e^{-ik}
SIN_X = FourierPoly({(1, 0): -0.5j, (-1, 0): 0.5j})
SIN_Y = FourierPoly({(0, 1): -0.5j, (0, -1): 0.5j})


class MatrixFourier:
    """Matrix-valued Fourier polynomial  h(k) = sum_R T_R e^{ik.R}."""

    def __init__(self, dim: int):
        self.dim = dim
        self.hop: Dict[Vec, np.ndarray] = {}

    def add(self, f: FourierPoly, M: np.ndarray) -> "MatrixFourier":
        M = np.asarray(M, dtype=complex)
        assert M.shape == (self.dim, self.dim)
        for R, c in f.coef.items():
            self.hop.setdefault(R, np.zeros((self.dim, self.dim), complex))
            self.hop[R] = self.hop[R] + c * M
        return self

    def copy(self) -> "MatrixFourier":
        out = MatrixFourier(self.dim)
        out.hop = {R: T.copy() for R, T in self.hop.items()}
        return out

    def __add__(self, other: "MatrixFourier") -> "MatrixFourier":
        out = self.copy()
        for R, T in other.hop.items():
            out.hop.setdefault(R, np.zeros((self.dim, self.dim), complex))
            out.hop[R] = out.hop[R] + T
        return out

    def is_hermitian(self, tol: float = 1e-12) -> bool:
        for R, T in self.hop.items():
            Tm = self.hop.get((-R[0], -R[1]), np.zeros_like(T))
            if np.max(np.abs(Tm - T.conj().T)) > tol:
                return False
        return True

    # ------------------------------------------------------------- evaluation
    def __call__(self, kx, ky):
        """h(k) with shape (..., dim, dim) for broadcastable kx, ky."""
        kx = np.asarray(kx, dtype=float)
        ky = np.asarray(ky, dtype=float)
        shape = np.broadcast(kx, ky).shape
        H = np.zeros(shape + (self.dim, self.dim), dtype=complex)
        for (Rx, Ry), T in self.hop.items():
            ph = np.exp(1j * (Rx * kx + Ry * ky))
            H += ph[..., None, None] * T
        return H

    def grad(self, kx, ky):
        """Current operators J_i(k) = dh/dk_i  (Eq. 3 of the paper)."""
        kx = np.asarray(kx, dtype=float)
        ky = np.asarray(ky, dtype=float)
        shape = np.broadcast(kx, ky).shape
        Jx = np.zeros(shape + (self.dim, self.dim), dtype=complex)
        Jy = np.zeros_like(Jx)
        for (Rx, Ry), T in self.hop.items():
            ph = np.exp(1j * (Rx * kx + Ry * ky))[..., None, None] * T
            Jx += 1j * Rx * ph
            Jy += 1j * Ry * ph
        return Jx, Jy

    # ----------------------------------------------------- partial Fourier sums
    def x_hoppings(self, ky: float) -> Dict[int, np.ndarray]:
        """h_{Rx}(ky) = sum_{Ry} T_{(Rx,Ry)} e^{i ky Ry}  (ribbon open along x)."""
        out: Dict[int, np.ndarray] = {}
        for (Rx, Ry), T in self.hop.items():
            out.setdefault(Rx, np.zeros((self.dim, self.dim), complex))
            out[Rx] = out[Rx] + T * np.exp(1j * ky * Ry)
        return out

    def x_hoppings_dky(self, ky: float) -> Dict[int, np.ndarray]:
        """d/dky of :meth:`x_hoppings` (for velocities v_y of ribbon states)."""
        out: Dict[int, np.ndarray] = {}
        for (Rx, Ry), T in self.hop.items():
            out.setdefault(Rx, np.zeros((self.dim, self.dim), complex))
            out[Rx] = out[Rx] + 1j * Ry * T * np.exp(1j * ky * Ry)
        return out
