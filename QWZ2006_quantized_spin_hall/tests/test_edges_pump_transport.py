"""Edge states (Figs. 2, 3), flux insertion (Eq. 22), conductance (Eq. 24)."""
import numpy as np

from qwz.models import QAHModel, QSHModel
from qwz.pump import flux_insertion, spectral_flow
from qwz.strip import fermi_crossings, ribbon_hamiltonian, site_weights
from qwz.transport import mode_count, rgf_transmission


def test_fig2_edge_chirality_and_momenta():
    m = QAHModel(es=0.5)
    cr = fermi_crossings(m.h, 40, -4.1, nk=401)
    assert len(cr) == 2
    right = [c for c in cr if c["edge"] == "R"][0]
    left = [c for c in cr if c["edge"] == "L"][0]
    assert right["vy"] > 0 and left["vy"] < 0  # as stated below Fig. 2
    assert abs(right["ky"] / np.pi + 0.16) < 0.01 and abs(left["ky"] / np.pi - 0.16) < 0.01


def test_fig2b_edge_density():
    m = QAHModel(es=0.5)
    c = fermi_crossings(m.h, 20, -4.1, nk=401)[0]
    w, v = np.linalg.eigh(ribbon_hamiltonian(m.h, 20, c["ky"]))
    dens = site_weights(v[:, np.argmin(abs(w + 4.1))], 20, 2)
    assert 0.9 < max(dens[0], dens[-1]) < 0.97


def test_fig3_edge_structure():
    m = QSHModel(es=0.5)
    cr = fermi_crossings(m.h, 30, -4.2, nk=401, ops={"G12": m.Gamma12}, resolve_ops=[m.Gamma12])
    assert len(cr) == 8  # four edge states on each boundary
    for c in cr:
        s = np.sign(c["G12"])
        # Gamma12=+1: v>0 on the left, v<0 on the right; opposite for -1
        expected = (1 if c["edge"] == "L" else -1) * s
        assert np.sign(c["vy"]) == expected
    flow = spectral_flow(cr, "G12")
    assert flow == {("L", 1): 2, ("L", -1): -2, ("R", 1): -2, ("R", -1): 2}


def test_laughlin_pump_qah_realtime():
    r = flux_insertion(QAHModel(es=0.5).h, 16, 24, mu=-4.1, T=25.0, nsteps=200, n_checkpoints=2)
    dL = r["left"]["n"][-1] - r["left"]["n"][0]
    assert abs(dL + 1.0) < 2e-3


def test_qsh_pump_realtime_small():
    m = QSHModel(es=0.5)
    # the k_y step 2 pi/Ly must be small enough that v_y * 2pi/Ly << bulk gap,
    # otherwise the pumped particle/hole is pushed into the bulk bands
    r = flux_insertion(m.h, 16, 32, mu=-4.2, T=25.0, nsteps=200, ops={"G12": m.Gamma12}, n_checkpoints=2)
    dG = r["left"]["G12"][-1] - r["left"]["G12"][0]
    dN = r["left"]["n"][-1] - r["left"]["n"][0]
    assert abs(dN) < 1e-6
    assert abs(dG - 4.0) < 0.02  # finite-size deviation only (-> 4 exactly for large cylinders)


def test_rgf_equals_mode_count_and_plateau():
    m = QSHModel(es=0.5)
    for E in (-8.0, -4.2, -3.5, 1.0):
        assert abs(rgf_transmission(m.h, 10, 3, E) - mode_count(m.h, 10, [E], nk=2001)[0]) < 1e-6
    assert mode_count(m.h, 16, [-4.2])[0] == 4  # G = 4 e^2/h  (Eq. 24)


def test_plateau_robust_to_gamma12_conserving_disorder():
    m = QSHModel(es=0.5)
    rng = np.random.default_rng(1)
    G = [rgf_transmission(m.h, 16, 40, -4.2, W=2.0, rng=rng) for _ in range(3)]
    assert np.allclose(G, 4.0, atol=1e-3)
