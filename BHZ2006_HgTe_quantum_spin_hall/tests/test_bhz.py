"""BHZ reduction, lattice model, topology and transport."""
import numpy as np
import pytest

from bhz2006.kane import QuantumWell
from bhz2006.subbands import Subbands, BHZParams, TABLE_S1, KOENIG_2008_BIA
from bhz2006.lattice import (BHZLattice, bhz_toy, PARITY, TR, BIA_MATRIX,
                             INPLANE_ZEEMAN_E1, random_onsite)
from bhz2006.topology import (skyrmion_number, eq7_integral, chern_fhs, meron_number,
                              z2_parity, wannier_centers, z2_from_wcc)
from bhz2006.transport import (surface_gf, helical_ring_T, four_terminal_resistance,
                               two_terminal, hall_bar)

rng = np.random.default_rng(7)


# ------------------------------------------------------------ reduction
@pytest.fixture(scope="module")
def sb70():
    return Subbands(QuantumWell(d=70.0, h=1.0, Lb=100.0))


@pytest.fixture(scope="module")
def sb58():
    return Subbands(QuantumWell(d=58.0, h=1.0, Lb=100.0))


def test_basis_orthonormal(sb70):
    B = sb70.basis
    assert np.allclose(B.conj().T @ B, np.eye(4), atol=1e-10)


def test_projected_block_structure(sb70):
    """Projected H = diag(h(k), h*(-k)) with zero inter-block elements."""
    kx, ky = 0.008, -0.005
    H = sb70.projected(kx, ky)
    assert np.abs(H[:2, 2:]).max() < 1e-10
    Hm = sb70.projected(-kx, -ky)
    assert np.allclose(H[2:, 2:], Hm[:2, :2].conj(), atol=1e-10)


def test_novik_phase_convention_gives_kplus(sb70):
    """With Novik's basis phases <E1+|H|H1+> is proportional to k+ = kx + i ky
    (SOM Eq. 19 writes A k-: the blocks are labelled oppositely)."""
    A = sb70.first_order().A
    H = sb70.projected(0.0, 0.004)
    assert H[0, 1] == pytest.approx(A * 1j * 0.004, abs=1e-6)


def test_unitary_U_of_som_eq21():
    p = TABLE_S1[70.0]
    U = np.diag([1, 1, -1, 1]).astype(complex)          # diag(I, -sigma_z)
    for kx, ky in rng.normal(size=(4, 2)) * 0.01:
        H = U.conj().T @ p.H4(kx, ky) @ U
        assert np.allclose(H[2:, 2:], p.h(kx, ky).conj())


def test_mass_inversion_and_B_sign(sb58, sb70):
    f58, f70 = sb58.first_order(), sb70.first_order()
    assert f58.M > 0 > f70.M
    assert f58.B < 0 and f70.B < 0
    assert sb70.lowdin().B < 0


def test_aeff_matches_table_s1(sb70):
    """The small-k dispersion fixes A_eff^2 = A^2 - 2 M B; Table S1 agrees."""
    fit = sb70.fit(kmax=0.01)
    t = TABLE_S1[70.0]
    a_fit = np.sqrt(fit.A ** 2 - 2 * fit.M * fit.B)
    a_tab = np.sqrt(t.A ** 2 - 2 * t.M * t.B)
    assert a_fit == pytest.approx(a_tab, rel=0.03)
    assert sb70.fit_rms_meV < 0.5


# ------------------------------------------------------------- lattice
def test_hoppings_reproduce_bloch():
    m = bhz_toy(M=-0.4, D=0.3, bia=0.1, zeeman=(0.02, -0.01))
    for kx, ky in rng.normal(size=(6, 2)):
        assert np.allclose(m.H(kx, ky), m.H_from_hoppings(kx, ky))


def test_lattice_reduces_to_continuum():
    p = TABLE_S1[70.0]
    m = BHZLattice.from_params(p, a=20.0)
    k = (1e-4, -2e-4)
    assert np.allclose(m.H(*k), p.H4(*k), atol=1e-7)


def test_symmetries():
    m = bhz_toy(M=-0.5, D=0.2)
    for kx, ky in rng.normal(size=(4, 2)):
        assert np.allclose(TR @ m.H(kx, ky).conj() @ TR.conj().T, m.H(-kx, -ky))
        assert np.allclose(PARITY @ m.H(kx, ky) @ PARITY, m.H(-kx, -ky))
    assert np.allclose(TR @ BIA_MATRIX.conj() @ TR.conj().T, BIA_MATRIX)
    assert np.allclose(TR @ INPLANE_ZEEMAN_E1.conj() @ TR.conj().T, -INPLANE_ZEEMAN_E1)


@pytest.mark.parametrize("r,sigma", [(-0.5, 0), (1.0, 1), (3.0, -1), (4.5, 0)])
def test_phase_diagram(r, sigma):
    """Paper: sigma_xy = 0 for M/2B < 0 and 1 for 0 < M/2B < 2 (Eq. 7 sign)."""
    m = bhz_toy(M=2 * -1.0 * r, B=-1.0)
    N = skyrmion_number(lambda kx, ky: m.dvec(kx, ky), nk=100)
    assert -N == pytest.approx(sigma, abs=1e-6)
    C = chern_fhs(lambda kx, ky: m.h(kx, ky), [0], nk=30)
    assert C == pytest.approx(sigma, abs=1e-6)


def test_eq7_prefactor_is_e2_over_hbar():
    """Eq. (7) as printed gives sigma = 1/(2 pi), i.e. it is in units e^2/hbar."""
    m = bhz_toy(M=-1.0, B=-1.0)
    val = eq7_integral(lambda kx, ky: m.dvec(kx, ky), nk=300)
    assert val == pytest.approx(1 / (2 * np.pi), rel=2e-3)


def test_time_reversed_block_has_opposite_chern():
    m = bhz_toy(M=-1.0)
    up = chern_fhs(lambda kx, ky: m.H(kx, ky)[:2, :2], [0], nk=30)
    dn = chern_fhs(lambda kx, ky: m.H(kx, ky)[2:, 2:], [0], nk=30)
    assert up == pytest.approx(-dn, abs=1e-6) and abs(up) == pytest.approx(1, abs=1e-6)


def test_meron_limits():
    A, M = 3.4, -0.007
    assert meron_number(1e6, A, 0.0, M) == pytest.approx(-0.5, abs=1e-6)
    assert meron_number(1e6, A, -17.0, M) == pytest.approx(-1.0, abs=1e-6)
    assert meron_number(1e6, A, -17.0, -M) == pytest.approx(0.0, abs=1e-6)
    # numeric disc integral vs analytic
    K = 0.01
    n = 400
    ks = np.linspace(-K, K, n)
    def d(kx, ky):
        r2 = kx ** 2 + ky ** 2
        inside = r2 <= K ** 2
        s = np.where(inside, 1.0, K / np.sqrt(r2))      # project outside points onto the circle
        kx2, ky2 = kx * s, ky * s
        return np.array([A * kx2, A * ky2, M - (-17.0) * (kx2 ** 2 + ky2 ** 2)])
    num = skyrmion_number(d, nk=n, kmin=-K, kmax=K, periodic=False)
    assert abs(num) == pytest.approx(abs(meron_number(K, A, -17.0, M)), abs=0.01)


@pytest.mark.parametrize("d,nu", [(58.0, 0), (70.0, 1)])
def test_z2_parity_table_s1(d, nu):
    m = BHZLattice.from_params(TABLE_S1[d], a=40.0)
    assert z2_parity(m.H, PARITY, 2, a=40.0)[0] == nu


def test_wilson_loop_matches_block_berry_phase():
    """Regression test for the ordered Wilson-loop product."""
    m = BHZLattice.from_params(TABLE_S1[58.0], a=40.0)
    kx = 0.002 * np.pi / 40.0
    _, w = wannier_centers(m.H, 2, nky=401, a=40.0, kxs=[kx])
    kys = np.linspace(0, 2 * np.pi / 40.0, 401, endpoint=False)
    us = [np.linalg.eigh(m.h(kx, ky))[1][:, 0] for ky in kys] + []
    us.append(us[0])
    ph = np.angle(np.prod([np.vdot(us[j], us[j + 1]) for j in range(401)])) / (2 * np.pi) % 1
    assert min(abs(w[0] - ph).min(), abs(w[0] - (1 - ph)).min()) < 1e-6


@pytest.mark.parametrize("d,nu", [(58.0, 0), (70.0, 1)])
def test_z2_wcc_with_bia(d, nu):
    m = BHZLattice.from_params(TABLE_S1[d], a=40.0, bia=KOENIG_2008_BIA)
    kxs = (np.pi / 40.0) * (1e-6 + (1 - 2e-6) * np.linspace(0, 1, 161) ** 2)
    _, w = wannier_centers(m.H, 2, nky=401, a=40.0, kxs=kxs)
    assert z2_from_wcc(kxs, w)[0] == nu


# ------------------------------------------------------------ transport
def test_surface_gf_dyson():
    m = bhz_toy(M=-0.3)
    Hon, Tx, Ty = m.hoppings()
    w = 6
    H00 = np.kron(np.eye(w), Hon) + np.kron(np.eye(w, k=-1), Ty) + np.kron(np.eye(w, k=1), Ty.conj().T)
    V = np.kron(np.eye(w), Tx.conj().T)
    E = 0.37
    g = surface_gf(E, H00, V, eta=1e-7)
    rhs = np.linalg.inv((E + 1e-7j) * np.eye(4 * w) - H00 - V @ g @ V.conj().T)
    assert np.allclose(g, rhs, atol=1e-5)


def test_ideal_helical_network():
    T = helical_ring_T(6)            # L, mu1, mu2, R, mu4, mu3 around the bar
    assert four_terminal_resistance(T, 0, 3, 0, 3) == pytest.approx(1.5)
    assert four_terminal_resistance(T, 0, 3, 1, 2) == pytest.approx(0.5)


def test_two_terminal_toy():
    assert two_terminal(bhz_toy(M=-0.3), 16, 18).transmission_matrix(0.05)[1, 0] == pytest.approx(2, abs=1e-3)
    assert two_terminal(bhz_toy(M=0.3), 16, 18, U_lead=-1.0).transmission_matrix(0.05)[1, 0] < 1e-3


def test_hall_bar_sum_rules_and_probes():
    m = bhz_toy(M=-0.3)
    T = hall_bar(m, Nx=60, Ny=24, wp=8, xp=(14, 38), U_lead=-1.0).transmission_matrix(0.05)
    assert np.allclose(T, T.T, atol=1e-6)                       # TR: T_pq = T_qp
    assert np.allclose(T.sum(0), T.sum(1), atol=1e-6)           # current conservation
    assert four_terminal_resistance(T, 0, 1, 2, 3) == pytest.approx(0.5, abs=0.03)
    Tw = hall_bar(m, Nx=60, Ny=24, wp=8, xp=(14, 38), U_lead=-1.0, t_probe=0.1).transmission_matrix(0.05)
    assert abs(four_terminal_resistance(Tw, 0, 1, 2, 3)) < 0.03


def test_tr_even_disorder_keeps_plateau():
    m = bhz_toy(M=-0.3)
    for kind in ("scalar", "bia"):
        ons = random_onsite(kind, 0.3, (24, 18), rng)
        g = two_terminal(m, 24, 18, U_lead=-1.0, onsite=ons).transmission_matrix(0.05)[1, 0]
        assert g == pytest.approx(2, abs=0.02)
