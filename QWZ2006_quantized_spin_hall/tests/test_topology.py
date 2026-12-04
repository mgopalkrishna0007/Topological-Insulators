"""Quantised responses: Eqs. (4)-(8), (17), (19) and the Appendix."""
import numpy as np
import pytest

from qwz.models import QAHModel, QSHModel
from qwz.topology import (fhs_chern, indirect_gap, kubo_sigma_xy, kubo_two_band_projector,
                          sigma_xy_from_eq6, skyrmion_number_lattice, skyrmion_number_quadrature,
                          spin_chern_sectors)


def eq8(es):
    return 1.0 if 0 < es < 2 else (-1.0 if 2 < es < 4 else 0.0)


@pytest.mark.parametrize("es", [-0.5, 0.5, 1.5, 2.5, 3.7, 4.5])
def test_eq8_four_ways(es):
    m = QAHModel(es=es)
    target = eq8(es)
    assert abs(2 * np.pi * kubo_sigma_xy(m.h, 64) - target) < 1e-6
    assert abs(2 * np.pi * kubo_two_band_projector(m, 64) - target) < 1e-6
    assert abs(2 * np.pi * sigma_xy_from_eq6(m, 128) - target) < 1e-6
    assert abs(-fhs_chern(m.h, 32) - target) < 1e-9
    assert abs(-skyrmion_number_lattice(m, 48) - target) < 1e-9
    assert m.winding_prediction() == int(round(-target))


def test_kubo_independent_of_eps_and_V():
    """Eq. (A3): sigma_xy does not depend on eps(k) or V as long as Eq. (5) holds."""
    for V, t in ((3.0, 1.0), (10.0, 1.0), (3.0, 0.0), (1.0, 0.2)):
        m = QAHModel(es=0.5, V=V, t=t)
        assert indirect_gap(m.h, 64) > 0
        assert abs(2 * np.pi * kubo_sigma_xy(m.h, 64) - 1.0) < 1e-6


def test_fig1_winding_number():
    m = QAHModel(es=3.7, c=1.0)
    assert abs(skyrmion_number_quadrature(m, 200) - 1.0) < 1e-6


def test_insulator_condition_boundary():
    # t/V = 1/3 (Fig. 2) is an insulator; t/V = 0.6 at e_s = 1 is not
    assert indirect_gap(QAHModel(es=0.5, V=3.0, t=1.0).h, 64) > 0
    assert indirect_gap(QAHModel(es=1.0, V=1.0, t=0.6).h, 64) < 0


@pytest.mark.parametrize("es,expect", [(-0.5, 0.0), (0.5, -2.0), (2.0, -2.0), (3.5, -2.0), (4.5, 0.0)])
def test_eq19_gamma_spin_hall(es, expect):
    m = QSHModel(es=es)
    assert abs(np.pi * kubo_sigma_xy(m.h, 64, nocc=2, spin_op=m.Gamma12) - expect) < 1e-6
    assert abs(kubo_sigma_xy(m.h, 64, nocc=2)) < 1e-10  # charge Hall vanishes (TR)
    ch = spin_chern_sectors(QSHModel(es=es, basis="block"), 48)
    # pi sigma^Gamma = -(C+ - C-)/2 with C- = -C+  ->  C+ = -pi sigma^Gamma
    assert abs(ch[+1] + expect) < 1e-9 and abs(ch[-1] - expect) < 1e-9


def test_sz_spin_hall_not_quantised():
    vals = [np.pi * kubo_sigma_xy((m := QSHModel(es=e)).h, 64, nocc=2, spin_op=m.Sz) for e in (0.5, 2.0)]
    assert abs(vals[0] - vals[1]) > 0.01
    # decomposition S_z = -Gamma12/2 - Gamma34 holds for the responses
    m = QSHModel(es=0.5)
    sSz = kubo_sigma_xy(m.h, 64, nocc=2, spin_op=m.Sz)
    sG = kubo_sigma_xy(m.h, 64, nocc=2, spin_op=m.Gamma12)
    s34 = kubo_sigma_xy(m.h, 64, nocc=2, spin_op=m.Gamma34)
    assert abs(sSz - (-0.5 * sG - s34)) < 1e-10


def test_fig3_caption_parameters():
    """t/V = 4 as printed closes the gap; V/t = 4 is an insulator."""
    assert indirect_gap(QSHModel(es=0.5, V=0.25).h, 64, nocc=2) < 0
    assert indirect_gap(QSHModel(es=0.5, V=4.0).h, 64, nocc=2) > 3.0
