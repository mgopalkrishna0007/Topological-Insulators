"""
Topological invariants and Hall responses.

Units: e = hbar = 1 and lattice constant a = 1, exactly as in the paper, so a
Hall conductivity of 1/(2 pi) equals one conductance quantum e^2/h.

Four independent routes to the same number are implemented:

1. ``kubo_sigma_xy``      - Kubo formula, Eqs. (2) and (A2), for any number of
                            bands, with the charge current J_x = dH/dk_x or a
                            spin current  J^S_x = {S, J_x}/2.
2. ``kubo_two_band_projector`` - the last line of Eq. (A2) literally, using the
                            band projectors P_pm = (1 pm d.sigma)/2.
3. ``skyrmion_number_quadrature`` - the integral of Eq. (6) evaluated with
                            the analytic derivatives of d(k)  (n = int/4pi).
4. ``skyrmion_number_lattice`` - Berg-Luscher geometric charge: the signed
                            solid angles of the image of every lattice
                            triangle; an exact integer whenever the grid
                            resolves the texture.
5. ``fhs_chern``           - Fukui-Hatsugai-Suzuki lattice Chern number of the
                            occupied bands (gauge invariant, exact integer).

Sign conventions (all verified numerically in tests/):
  * C  = (1/2pi) int F,  F = dAy/dkx - dAx/dky,  A = i <u|grad u>  (occupied bands)
  * n  = (1/4pi) int dhat.(dx dhat x dy dhat)   (skyrmion number of Eq. 6)
  * For two bands n = C_lower, and the paper's Kubo formula gives
        sigma_xy = -C / 2pi = -n / 2pi       (Eq. 6 and text below it).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


# ------------------------------------------------------------------ k grids
def kgrid(N: int, start: float = -np.pi):
    """Uniform N x N grid on the Brillouin zone (periodic, endpoint excluded)."""
    k = start + 2 * np.pi * np.arange(N) / N
    KX, KY = np.meshgrid(k, k, indexing="ij")
    return KX, KY


def bands_on_grid(h, N: int, start: float = -np.pi):
    KX, KY = kgrid(N, start)
    H = h(KX, KY)
    E, U = np.linalg.eigh(H)
    return KX, KY, E, U


def indirect_gap(h, N: int = 128, nocc: Optional[int] = None) -> float:
    """min_k E_{nocc}(k) - max_k E_{nocc-1}(k); Eq. (5) holds iff this is > 0."""
    _, _, E, _ = bands_on_grid(h, N)
    if nocc is None:
        nocc = E.shape[-1] // 2
    return float(E[..., nocc].min() - E[..., nocc - 1].max())


def direct_gap(h, N: int = 128, nocc: Optional[int] = None) -> float:
    _, _, E, _ = bands_on_grid(h, N)
    if nocc is None:
        nocc = E.shape[-1] // 2
    return float((E[..., nocc] - E[..., nocc - 1]).min())


# --------------------------------------------------------------- Kubo (A2)
def kubo_sigma_xy(h, N: int = 96, nocc: Optional[int] = None, mu: Optional[float] = None,
                  spin_op: Optional[np.ndarray] = None, degeneracy_tol: float = 1e-9) -> float:
    """
    Static Hall conductivity from the Kubo formula (2), in the form derived in
    the Appendix (second-to-last line of Eq. A2) for an arbitrary number of
    bands:

        sigma_xy = -(i/Omega) sum_k sum_{s,t} (n_t - n_s)
                   <t|J_x|s><s|J_y|t> / (E_t - E_s)^2
                 = (2/Omega) sum_k sum_{t occ, s empty}
                   Im[<t|J_x|s><s|J_y|t>] / (E_s - E_t)^2 .

    Occupation: the lowest ``nocc`` bands at every k (band insulator,
    n_- = 1, n_+ = 0 as in the paper) unless a chemical potential ``mu`` is
    given (T = 0 Fermi function).

    spin_op : if given (e.g. Gamma^{12}), J_x is replaced by the spin current
              J^S_x = {S, J_x}/2  ->  spin Hall conductivity sigma^S_xy.
    """
    # Step 1: Bloch Hamiltonian and current operators J_i = dH/dk_i (Eq. 3)
    #         on an N x N grid; optionally the spin current {S, J_x}/2 (Eq. 16).
    KX, KY = kgrid(N)
    H = h(KX, KY)
    Jx, Jy = h.grad(KX, KY)
    if spin_op is not None:
        Jx = 0.5 * (spin_op @ Jx + Jx @ spin_op)
    # Step 2: diagonalise and rotate the currents into the eigenbasis.
    E, U = np.linalg.eigh(H)
    Ud = np.conj(np.swapaxes(U, -1, -2))
    Jx_e = Ud @ Jx @ U
    Jy_e = Ud @ Jy @ U
    nb = E.shape[-1]
    if mu is None:
        if nocc is None:
            nocc = nb // 2
        occ = np.zeros(E.shape, bool)
        occ[..., :nocc] = True
    else:
        occ = E <= mu
    # Step 3: occupations n_t (band insulator or T = 0 Fermi function).
    f = occ.astype(float)
    # Step 4: sum over occupied/empty pairs of <t|Jx|s><s|Jy|t>/(E_t-E_s)^2.
    # pair weights (n_t - n_s) for t (row), s (col)
    dE = E[..., None, :] - E[..., :, None]  # [t, s] -> E_s - E_t
    df = f[..., :, None] - f[..., None, :]  # n_t - n_s
    mask = (np.abs(df) > 0.5) & (np.abs(dE) > degeneracy_tol)
    num = Jx_e * np.swapaxes(Jy_e, -1, -2)  # <t|Jx|s><s|Jy|t>
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(mask, df * num / dE ** 2, 0.0)
    sigma = -1j * term.sum() / (N * N)
    return float(np.real(sigma))


def kubo_two_band_projector(model, N: int = 96) -> float:
    """
    Literal implementation of the last line of Eq. (A2) for a two-band model
    H = eps + V d.sigma, using P_pm = (1 pm dhat.sigma)/2 and n_- = 1, n_+ = 0:

        sigma_xy = -(i/Omega) sum_k (n_- - n_+)/(4 V^2 d^2)
                   { tr[J_x P_+ J_y P_-] - h.c. }.
    """
    from .matrices import PAULI, s0

    KX, KY = kgrid(N)
    d = model.dvec(KX, KY)
    dn = np.linalg.norm(d, axis=-1)
    dh = d / dn[..., None]
    sig = np.array(PAULI)
    dsig = np.einsum("...a,aij->...ij", dh, sig)
    Pp = 0.5 * (s0 + dsig)
    Pm = 0.5 * (s0 - dsig)
    Jx, Jy = model.h.grad(KX, KY)
    tr = np.einsum("...ij,...jk,...kl,...li->...", Jx, Pp, Jy, Pm)
    val = (tr - np.conj(tr)) / (4 * model.V ** 2 * dn ** 2)
    return float(np.real(-1j * val.sum() / (N * N)))


# ------------------------------------------------------- Skyrmion number, Eq. (6)
def skyrmion_density(model, KX, KY):
    """dhat . (d_x dhat  x  d_y dhat)  with analytic derivatives."""
    d = model.dvec(KX, KY)
    gx, gy = model.dvec_grad(KX, KY)
    dn = np.linalg.norm(d, axis=-1)[..., None]
    dh = d / dn
    # derivative of a unit vector: (grad d - dhat (dhat.grad d)) / |d|
    dhx = (gx - dh * np.sum(dh * gx, -1, keepdims=True)) / dn
    dhy = (gy - dh * np.sum(dh * gy, -1, keepdims=True)) / dn
    return np.sum(dh * np.cross(dhx, dhy), axis=-1)


def skyrmion_number_quadrature(model, N: int = 200) -> float:
    """n = (1/4pi) int_FBZ dkx dky dhat.(dx dhat x dy dhat)  (rectangle rule)."""
    KX, KY = kgrid(N)
    dens = skyrmion_density(model, KX, KY)
    integral = dens.sum() * (2 * np.pi / N) ** 2
    return float(integral / (4 * np.pi))


def sigma_xy_from_eq6(model, N: int = 200) -> float:
    """Eq. (6):  sigma_xy = -(1/8 pi^2) int dkx dky dhat.(dx dhat x dy dhat)."""
    KX, KY = kgrid(N)
    dens = skyrmion_density(model, KX, KY)
    return float(-dens.sum() * (2 * np.pi / N) ** 2 / (8 * np.pi ** 2))


def _solid_angle(a, b, c):
    """Signed solid angle of the spherical triangle (a, b, c) (Oosterom-Strackee)."""
    num = np.sum(a * np.cross(b, c), -1)
    den = 1 + np.sum(a * b, -1) + np.sum(b * c, -1) + np.sum(c * a, -1)
    return 2 * np.arctan2(num, den)


def skyrmion_number_lattice(model, N: int = 64) -> float:
    """Berg-Luscher lattice skyrmion number: exact integer for fine enough N."""
    KX, KY = kgrid(N)
    d = model.dvec(KX, KY)
    n = d / np.linalg.norm(d, axis=-1, keepdims=True)
    n1 = n
    n2 = np.roll(n, -1, axis=0)  # k + x
    n3 = np.roll(np.roll(n, -1, axis=0), -1, axis=1)  # k + x + y
    n4 = np.roll(n, -1, axis=1)  # k + y
    omega = _solid_angle(n1, n2, n3) + _solid_angle(n1, n3, n4)
    return float(omega.sum() / (4 * np.pi))


# --------------------------------------------------------------- FHS Chern
def fhs_chern(h, N: int = 64, nocc: Optional[int] = None, bands=None) -> float:
    """
    Fukui-Hatsugai-Suzuki Chern number of a set of bands (default: lowest
    nocc = dim/2).  Returned with the convention C = (1/2pi) int F,
    F = dAy/dkx - dAx/dky, A = i<u|grad u>.
    """
    KX, KY = kgrid(N)
    E, U = np.linalg.eigh(h(KX, KY))
    nb = E.shape[-1]
    if bands is None:
        if nocc is None:
            nocc = nb // 2
        bands = list(range(nocc))
    V = U[..., :, bands]  # (N, N, dim, m)

    # Step 1: U(1) link variables U_mu(k) = det<u(k)|u(k+mu)> / |det| along x and y.

    def link(Va, Vb):
        M = np.conj(np.swapaxes(Va, -1, -2)) @ Vb
        det = np.linalg.det(M)
        return det / np.abs(det)

    Vx = np.roll(V, -1, axis=0)
    Vy = np.roll(V, -1, axis=1)
    U1 = link(V, Vx)
    U2 = link(V, Vy)
    # Step 2: plaquette product = exp(-i F dk^2); summing its phase over the
    #         BZ gives an exactly integer Chern number for any gauge.
    U2x = np.roll(U2, -1, axis=0)
    U1y = np.roll(U1, -1, axis=1)
    plaq = U1 * U2x * np.conj(U1y) * np.conj(U2)
    # arg(plaquette) = -F dk^2 with A = i<u|du>  ->  C = -(1/2pi) sum arg
    return float(-np.angle(plaq).sum() / (2 * np.pi))


def spin_chern_sectors(model, N: int = 64):
    """Chern numbers of the occupied bands in the Gamma^{12} = +1 and -1 sectors."""
    out = {}
    for s in (+1, -1):
        out[s] = fhs_chern(model.sector_model(s).h, N)
    return out
