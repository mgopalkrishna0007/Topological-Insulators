"""Materials, bulk Kane model and quantum-well solver."""
from dataclasses import replace

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from bhz2006.constants import E0
from bhz2006.kane import (UJ, MJ, jz_j, bulk_hamiltonian, time_reversal_j, QuantumWell,
                          parity, _LS)
from bhz2006.materials import HGTE, CDTE, BARRIER, hgcdte
from bhz2006.som_analytic import h1_energy, e1_energy, q2_root
from bhz2006.subbands import k0_levels, critical_thickness

rng = np.random.default_rng(1234)


# ------------------------------------------------------------ materials
def test_alloy_endpoints():
    for x, m in ((0.0, HGTE), (1.0, CDTE)):
        a = hgcdte(x)
        for f in ("Eg", "Delta", "EP", "F", "g1", "g2", "g3", "kappa", "VBO"):
            assert getattr(a, f) == pytest.approx(getattr(m, f), abs=1e-12)


def test_barrier_values():
    assert BARRIER.Eg == pytest.approx(0.96640, abs=1e-4)
    assert BARRIER.VBO == pytest.approx(-0.3876, abs=1e-6)


@pytest.mark.parametrize("m", [HGTE, CDTE])
def test_kappa_burt_foreman_relation(m):
    """Novik's kappa satisfies kappa = g3 + 2g2/3 - g1/3 - 2/3 (N- = M - 1)."""
    assert m.kappa == pytest.approx(m.g3 + 2 * m.g2 / 3 - m.g1 / 3 - 2 / 3, abs=0.01)


# ------------------------------------------------------------ bulk Kane
def test_basis_unitary_and_jz():
    assert np.allclose(UJ.conj().T @ UJ, np.eye(8))
    assert np.allclose(jz_j(), np.diag(MJ))


def test_spin_orbit_levels():
    assert np.allclose(np.diag(_LS).real, [0, 0, 1, 1, 1, 1, -2, -2])
    w = np.linalg.eigvalsh(bulk_hamiltonian([0, 0, 0], HGTE))
    assert np.allclose(sorted(set(np.round(w, 10))), sorted([HGTE.Eso, HGTE.Ec, HGTE.Ev]))


@pytest.mark.parametrize("m", [HGTE, CDTE, BARRIER])
def test_bulk_hermitian_kramers_cubic_tr(m):
    T = time_reversal_j()
    for _ in range(20):
        k = rng.normal(size=3) * 0.05
        H = bulk_hamiltonian(k, m)
        assert np.allclose(H, H.conj().T)
        w = np.linalg.eigvalsh(H)
        assert np.allclose(w[::2], w[1::2], atol=1e-12)            # Kramers
        for kk in ([k[1], -k[0], k[2]], [k[2], k[0], k[1]], [-k[0], k[1], k[2]]):
            assert np.allclose(w, np.linalg.eigvalsh(bulk_hamiltonian(kk, m)))
        assert np.allclose(T @ H.conj() @ T.conj().T, bulk_hamiltonian(-k, m))


def test_luttinger_limit():
    m = replace(HGTE, EP=0.0, Delta=80.0)
    for kd in [(0, 0, 1), (1, 1, 0), (1, 1, 1), (0.3, 0.7, 0.2)]:
        k = 0.01 * np.array(kd, float) / np.linalg.norm(kd)
        w = np.unique(np.round(np.linalg.eigvalsh(bulk_hamiltonian(k, m)[2:6, 2:6]), 12))
        kx, ky, kz = k
        k2 = k @ k
        root = np.sqrt(4 * m.g2 ** 2 * k2 ** 2 + 12 * (m.g3 ** 2 - m.g2 ** 2)
                       * (kx * kx * ky * ky + ky * ky * kz * kz + kz * kz * kx * kx))
        assert np.allclose(sorted(w), sorted(E0 * np.array([-m.g1 * k2 - root, -m.g1 * k2 + root])))


def test_kane_secular_equation():
    m = replace(HGTE, g1=0, g2=0, g3=0, F=-0.5, VBO=0.0, Eg=0.5)
    k = np.array([0.02, 0.013, -0.007])
    P2, k2 = m.EP * E0, k @ k
    light = [E for E in np.linalg.eigvalsh(bulk_hamiltonian(k, m)) if abs(E) > 1e-9]
    for E in light:
        assert E * (E - m.Eg) * (E + m.Delta) == pytest.approx(P2 * k2 * (E + 2 * m.Delta / 3), abs=1e-9)


# --------------------------------------------------------- quantum well
@pytest.fixture(scope="module")
def qw70():
    return QuantumWell(d=70.0, h=1.0, Lb=100.0)


def test_qw_hermitian(qw70):
    H = qw70.hamiltonian(0.01, -0.006)
    assert abs(H - H.conj().T).max() < 1e-12


def test_k0_mj_sectors_decouple(qw70):
    H0 = qw70.blocks["H0"].tocoo()
    b1, b2 = H0.row % 8, H0.col % 8
    mj1, mj2 = np.array(MJ)[b1], np.array(MJ)[b2]
    big = np.abs(H0.data) > 1e-12
    assert np.all(mj1[big] == mj2[big])


def test_h1_matches_exact_analytic():
    for d in (40.0, 58.0, 70.0):
        qw = QuantumWell(d=d, h=0.5, Lb=120.0)
        w, _ = spla.eigsh(qw.sector_hamiltonian([2]), k=2, sigma=0.0)
        assert w.max() == pytest.approx(h1_energy(d), abs=5e-5)


def test_grid_convergence():
    a = k0_levels(70.0, h=1.0, Lb=120)
    b = k0_levels(70.0, h=0.5, Lb=120)
    assert np.allclose(a, b, atol=5e-5)


def test_subband_kramers_at_finite_k(qw70):
    w, _ = spla.eigsh(qw70.hamiltonian(0.012, 0.005), k=8, sigma=-0.03)
    w = np.sort(w)
    assert np.allclose(w[::2], w[1::2], atol=1e-7)


def test_e1_envelope_parities(qw70):
    """SOM: f1 (G6) symmetric, f4 (LH) antisymmetric for E1; f3 symmetric for H1."""
    from bhz2006.subbands import Subbands
    sb = Subbands(qw70)
    f = qw70.spinor(sb.k0["e1"])
    assert parity(qw70, f[:, 0]) > 0.999
    assert parity(qw70, f[:, 3]) < -0.999
    g = qw70.spinor(sb.k0["h1"])
    assert parity(qw70, g[:, 2]) > 0.999


def test_critical_thickness_8band():
    dc, Ec = critical_thickness(lambda d: k0_levels(d, h=1.0, Lb=120))
    assert 59.5 < dc < 61.5
    assert -0.025 < Ec < -0.019


def test_som_analytic_root_and_dc():
    for E in (-0.05, 0.0, 0.03):
        x = q2_root(E, HGTE)
        g = E0 * (HGTE.g1 + 2 * HGTE.g2)
        assert (HGTE.Ec - E) * (HGTE.Ev + g * x - E) + 2 / 3 * HGTE.EP * E0 * x == pytest.approx(0, abs=1e-10)
    dc, _ = critical_thickness(lambda d: (e1_energy(d), h1_energy(d)), 55, 80)
    assert 66.5 < dc < 69.0
