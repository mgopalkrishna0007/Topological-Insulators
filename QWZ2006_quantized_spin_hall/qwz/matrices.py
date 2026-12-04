"""
Pauli matrices, spin-3/2 matrices and the SO(5) Dirac Gamma matrices of the
Luttinger model, following Murakami, Nagaosa and Zhang, PRB 69, 235206 (2004)
(Ref. 24 of Qi-Wu-Zhang).

Gamma^1 = {S_y, S_z}/sqrt(3),   Gamma^2 = {S_z, S_x}/sqrt(3),
Gamma^3 = {S_x, S_y}/sqrt(3),   Gamma^4 = (S_x^2 - S_y^2)/sqrt(3),
Gamma^5 = S_z^2 - 5/4.

With these, sum_a d_a(k) Gamma^a = -(S.k)^2 + (5/4) k^2 for the d_a of Eq. (10),
so  eps(k) + V d_a Gamma^a = (gamma1 + 5/2 gamma2) k^2/2m - (gamma2/m)(S.k)^2,
the standard Luttinger Hamiltonian (note the *minus* sign in front of
(S.k)^2; Eq. (9) of the paper prints a plus sign, which is a typo - only the
minus sign reproduces the eigenvalues of Eq. (11)).

The module also builds the unitary U that simultaneously block-diagonalises
Gamma^{12} and brings Gamma^{3,4,5} into the form of Eq. (14):

    U^dag Gamma^{12} U = diag(I, -I),
    U^dag Gamma^{a}  U = diag(sigma^{a-2}, -sigma^{a-2}),  a = 3,4,5.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.linalg import expm

# ----------------------------------------------------------------- Pauli
s0 = np.eye(2, dtype=complex)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = (sx, sy, sz)


def spin_matrices(j: float):
    """Return (Sx, Sy, Sz) for spin j in the basis m = j, j-1, ..., -j."""
    m = np.arange(j, -j - 1, -1)
    dim = len(m)
    Sz = np.diag(m).astype(complex)
    Sp = np.zeros((dim, dim), dtype=complex)
    for i in range(1, dim):
        # <m+1|S+|m>  with  m = m[i]
        Sp[i - 1, i] = np.sqrt(j * (j + 1) - m[i] * (m[i] + 1))
    Sm = Sp.conj().T
    Sx = (Sp + Sm) / 2
    Sy = (Sp - Sm) / (2j)
    return Sx, Sy, Sz


Sx32, Sy32, Sz32 = spin_matrices(1.5)


def acomm(A, B):
    return A @ B + B @ A


def comm(A, B):
    return A @ B - B @ A


def luttinger_gammas(Sx=Sx32, Sy=Sy32, Sz=Sz32):
    """The five Gamma matrices Gamma^1..Gamma^5 (returned as a list, index 0 -> Gamma^1)."""
    r3 = np.sqrt(3.0)
    I4 = np.eye(4)
    G1 = acomm(Sy, Sz) / r3
    G2 = acomm(Sz, Sx) / r3
    G3 = acomm(Sx, Sy) / r3
    G4 = (Sx @ Sx - Sy @ Sy) / r3
    G5 = Sz @ Sz - 1.25 * I4
    return [G1, G2, G3, G4, G5]


GAMMA = luttinger_gammas()


def gamma_ab(a: int, b: int, G=GAMMA):
    """Gamma^{ab} = [Gamma^a, Gamma^b] / (2i)   (1-based indices as in the paper)."""
    return comm(G[a - 1], G[b - 1]) / 2j


G12 = gamma_ab(1, 2)
G34 = gamma_ab(3, 4)


def clifford_violation(G=GAMMA) -> float:
    """max_{a,b} || {G_a, G_b} - 2 delta_ab ||."""
    err = 0.0
    n = G[0].shape[0]
    for a, b in itertools.product(range(len(G)), repeat=2):
        target = 2 * np.eye(n) * (a == b)
        err = max(err, np.max(np.abs(acomm(G[a], G[b]) - target)))
    return err


def time_reversal_operator_spin32():
    """Unitary part of Theta = exp(-i pi S_y) K for spin 3/2 (Theta^2 = -1)."""
    return expm(-1j * np.pi * Sy32)


def block_diagonalising_unitary(G=GAMMA, tol: float = 1e-10) -> np.ndarray:
    """
    Construct the 4x4 unitary U of Eq. (14).

    Columns 0,1 span the Gamma^{12} = +1 subspace, columns 2,3 the -1 subspace.
    Inside each subspace the basis is fixed so that (Gamma^3, Gamma^4, Gamma^5)
    become (+/-sigma_x, +/-sigma_y, +/-sigma_z).  Which sign appears in which
    Gamma^{12} sector is *not* a free choice: it is fixed by the sign of
    Gamma^1 Gamma^2 Gamma^3 Gamma^4 Gamma^5 = +/-1.  The function raises if the
    resulting form differs from Eq. (14) (i.e. +sigma in the Gamma^{12}=+1 block).
    """
    g12 = comm(G[0], G[1]) / 2j
    w, v = np.linalg.eigh(g12)
    plus = v[:, w > 0]
    minus = v[:, w < 0]
    assert plus.shape[1] == 2 and minus.shape[1] == 2

    def fix_block(P, sign):
        # Restrict Gamma^5 to the block and diagonalise it: Gamma^5 -> sign*sigma_z
        g5 = P.conj().T @ G[4] @ P
        e, u = np.linalg.eigh(sign * g5)  # ascending: -1, +1
        Q = P @ u[:, ::-1]  # order (+1, -1) so that sign*G5 -> sigma_z
        # Fix relative phase so that sign*Gamma^3 -> sigma_x (real positive off-diag)
        g3 = sign * (Q.conj().T @ G[2] @ Q)
        phase = g3[0, 1] / abs(g3[0, 1])
        Q[:, 1] = Q[:, 1] * np.conj(phase)
        return Q

    Up = fix_block(plus, +1)
    Um = fix_block(minus, -1)
    U = np.hstack([Up, Um])
    # verify Eq. (14)
    Z = np.zeros((2, 2))
    ok = np.allclose(U.conj().T @ g12 @ U, np.block([[s0, Z], [Z, -s0]]), atol=tol)
    for a, s in zip((2, 3, 4), (sx, sy, sz)):
        target = np.block([[s, Z], [Z, -s]])
        ok &= np.allclose(U.conj().T @ G[a] @ U, target, atol=tol)
    if not ok:
        raise RuntimeError(
            "Gamma matrices cannot be brought to the form of Eq. (14) with "
            "+sigma in the Gamma12=+1 block; product G1G2G3G4G5 has the other sign."
        )
    return U


def gamma_product(G=GAMMA) -> np.ndarray:
    """Gamma^1 Gamma^2 Gamma^3 Gamma^4 Gamma^5 (proportional to the identity)."""
    out = np.eye(G[0].shape[0], dtype=complex)
    for g in G:
        out = out @ g
    return out
