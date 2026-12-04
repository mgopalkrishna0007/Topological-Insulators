"""Algebraic statements of Sec. III and the Fourier machinery."""
import numpy as np
import pytest

from qwz.fourier import COS_X, COS_Y, SIN_X, SIN_Y, FourierPoly
from qwz.matrices import (G12, G34, GAMMA, Sx32, Sy32, Sz32, acomm, block_diagonalising_unitary,
                          clifford_violation, comm, gamma_product, s0, spin_matrices, sx, sy, sz,
                          time_reversal_operator_spin32)
from qwz.models import QAHModel, QSHModel, luttinger_continuum

rng = np.random.default_rng(0)


def test_fourier_trig_and_gradient():
    k = rng.uniform(-np.pi, np.pi, (50, 2))
    f = 3 * COS_X * SIN_Y - 2 * SIN_X + 0.7 * COS_Y * COS_X + 1.5
    exact = 3 * np.cos(k[:, 0]) * np.sin(k[:, 1]) - 2 * np.sin(k[:, 0]) + 0.7 * np.cos(k[:, 1]) * np.cos(k[:, 0]) + 1.5
    assert np.allclose(f(k[:, 0], k[:, 1]), exact)
    assert f.is_real()
    gx, gy = f.grad(k[:, 0], k[:, 1])
    h = 1e-6
    fdx = (f(k[:, 0] + h, k[:, 1]) - f(k[:, 0] - h, k[:, 1])) / (2 * h)
    fdy = (f(k[:, 0], k[:, 1] + h) - f(k[:, 0], k[:, 1] - h)) / (2 * h)
    assert np.allclose(gx, fdx, atol=1e-7) and np.allclose(gy, fdy, atol=1e-7)


@pytest.mark.parametrize("model", [QAHModel(), QSHModel(), QSHModel(basis="block"),
                                   QSHModel(c_mirror=0.2), QSHModel(lam_tr=0.3)])
def test_bloch_hamiltonians_hermitian(model):
    assert model.h.is_hermitian()
    H = model.h(*rng.uniform(-np.pi, np.pi, 2))
    assert np.allclose(H, H.conj().T)


def test_spin_matrices_commutation():
    for j in (0.5, 1.0, 1.5):
        Sx, Sy, Sz = spin_matrices(j)
        assert np.allclose(comm(Sx, Sy), 1j * Sz)
        assert np.allclose(Sx @ Sx + Sy @ Sy + Sz @ Sz, j * (j + 1) * np.eye(len(Sz)))


def test_clifford_and_product():
    assert clifford_violation() < 1e-14
    assert np.allclose(gamma_product(), -np.eye(4))


def test_luttinger_sign_and_eq11():
    for _ in range(20):
        k = rng.normal(size=3)
        g1, g2 = rng.uniform(0.5, 3, 2)
        Hg = luttinger_continuum(k, g1, g2, form="gamma")
        assert np.allclose(Hg, luttinger_continuum(k, g1, g2, form="spin"))
        k2 = k @ k
        target = np.sort([(g1 - 2 * g2) * k2 / 2] * 2 + [(g1 + 2 * g2) * k2 / 2] * 2)
        assert np.allclose(np.linalg.eigvalsh(Hg), target)


def test_eq9_plus_sign_is_a_typo():
    k = np.array([0.3, -0.7, 0.5])
    g1, g2 = 1.0, 1.0
    Sk = k[0] * Sx32 + k[1] * Sy32 + k[2] * Sz32
    Hplus = (g1 + 2.5 * g2) * (k @ k) / 2 * np.eye(4) + g2 * Sk @ Sk
    target = np.sort([(g1 - 2 * g2) * (k @ k) / 2] * 2 + [(g1 + 2 * g2) * (k @ k) / 2] * 2)
    assert not np.allclose(np.linalg.eigvalsh(Hplus), target)


def test_gamma12_conservation_eq13_and_eq23_anticommutation():
    for a in (2, 3, 4):
        assert np.allclose(comm(G12, GAMMA[a]), 0)
    for a in (0, 1):
        assert np.allclose(acomm(G12, GAMMA[a]), 0)
    H = QSHModel(es=0.5).h(0.3, -1.1)
    assert np.allclose(comm(G12, H), 0)


def test_eq14_unitary_and_eq15_block_form():
    U = block_diagonalising_unitary()
    assert np.allclose(U.conj().T @ U, np.eye(4))
    Z = np.zeros((2, 2))
    assert np.allclose(U.conj().T @ G12 @ U, np.block([[s0, Z], [Z, -s0]]))
    for a, s in zip((2, 3, 4), (sx, sy, sz)):
        assert np.allclose(U.conj().T @ GAMMA[a] @ U, np.block([[s, Z], [Z, -s]]))
    mb = QSHModel(es=0.5, basis="block")
    k = rng.uniform(-np.pi, np.pi, (10, 2))
    Hb = mb.h(k[:, 0], k[:, 1])
    assert np.allclose(Hb[:, :2, 2:], 0)
    assert np.allclose(Hb[:, :2, :2], mb.sector_model(+1).h(k[:, 0], k[:, 1]))
    assert np.allclose(Hb[:, 2:, 2:], mb.sector_model(-1).h(k[:, 0], k[:, 1]))


def test_sz_relation_and_time_reversal():
    assert np.allclose(Sz32, -0.5 * G12 - G34)
    T = time_reversal_operator_spin32()
    tr = lambda M: T @ M.conj() @ T.conj().T  # noqa: E731
    assert np.allclose(T @ T.conj(), -np.eye(4))
    for g in GAMMA:
        assert np.allclose(tr(g), g)
    assert np.allclose(tr(G12), -G12)
    k = np.array([0.4, -0.9])
    m = QSHModel(es=0.5)
    assert np.allclose(tr(m.h(*k)), m.h(*(-k)))  # TR invariant
    mm = QSHModel(es=0.5, c_mirror=0.2)
    assert not np.allclose(tr(mm.h(*k)), mm.h(*(-k)))  # Eq. (23) breaks TR
    ml = QSHModel(es=0.5, lam_tr=0.3)
    assert np.allclose(tr(ml.h(*k)), ml.h(*(-k)))
