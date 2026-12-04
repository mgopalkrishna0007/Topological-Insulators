r"""Topological invariants used in the BHZ paper and in the extensions.

* :func:`skyrmion_number`  -- N = (1/4pi) int d^.(dx d^ x dy d^)  computed as a
  sum of signed solid angles of grid triangles (exactly integer on a closed
  torus for any grid fine enough to resolve d^).
* :func:`eq7_integral`     -- the paper's Eq. (7) evaluated literally by
  quadrature, including its prefactor -1/(8 pi^2).
* :func:`chern_fhs`        -- Fukui-Hatsugai-Suzuki Chern number of a set of
  bands of an arbitrary Bloch Hamiltonian.
* :func:`meron_number`     -- winding of the *continuum* d-vector inside a disc
  |k| < K, analytic.
* :func:`z2_parity`        -- Fu-Kane parity criterion (needs inversion).
* :func:`wannier_centers`  -- hybrid Wannier charge centres (Wilson loop along
  ky) whose flow over half the BZ gives Z2 without any symmetry other than TRS.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- d-vector
def _solid_angle(a, b, c):
    """Signed solid angle of the spherical triangle (a, b, c) (unit vectors)."""
    num = np.einsum("...i,...i->...", a, np.cross(b, c))
    den = 1 + np.einsum("...i,...i->...", a, b) + np.einsum("...i,...i->...", b, c) \
        + np.einsum("...i,...i->...", c, a)
    return 2 * np.arctan2(num, den)


def skyrmion_number(dfunc, nk=200, kmin=-np.pi, kmax=np.pi, periodic=True):
    """Skyrmion number of d^(k) over [kmin,kmax]^2 (torus if periodic)."""
    ks = np.linspace(kmin, kmax, nk, endpoint=not periodic)
    KX, KY = np.meshgrid(ks, ks, indexing="ij")
    d = np.moveaxis(np.array(dfunc(KX, KY)), 0, -1)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    if periodic:
        d1 = np.roll(d, -1, 0)
        d2 = np.roll(np.roll(d, -1, 0), -1, 1)
        d3 = np.roll(d, -1, 1)
        q = d
    else:
        q, d1 = d[:-1, :-1], d[1:, :-1]
        d2, d3 = d[1:, 1:], d[:-1, 1:]
    om = _solid_angle(q, d1, d2) + _solid_angle(q, d2, d3)
    return om.sum() / (4 * np.pi)


def eq7_integral(dfunc, nk=400, kmin=-np.pi, kmax=np.pi):
    """Paper Eq. (7) evaluated literally: -1/(8 pi^2) int dk d^.(dx d^ x dy d^)."""
    ks = np.linspace(kmin, kmax, nk, endpoint=False)
    dk = ks[1] - ks[0]
    KX, KY = np.meshgrid(ks, ks, indexing="ij")
    d = np.moveaxis(np.array(dfunc(KX, KY)), 0, -1)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    dx = (np.roll(d, -1, 0) - np.roll(d, 1, 0)) / (2 * dk)
    dy = (np.roll(d, -1, 1) - np.roll(d, 1, 1)) / (2 * dk)
    dens = np.einsum("...i,...i->...", d, np.cross(dx, dy))
    return -dens.sum() * dk * dk / (8 * np.pi ** 2)


def meron_number(K, A, B, M):
    """Winding N(K) of the continuum d = (A kx, A ky, M - B k^2) in |k| < K.

    N(K) = (sgn A^2 orientation) * (1/2)[ d3(0)/|d(0)| - d3(K)/|d(K)| ],
    with the orientation of (d1, d2) = A (kx, ky) giving +1 for any real A.
    As K -> infinity: N -> (sgn M + sgn B)/2;  for B = 0: N -> sgn(M)/2 (meron).
    """
    K = np.asarray(K, float)
    d3K = M - B * K ** 2
    return 0.5 * (np.sign(M) - d3K / np.sqrt(A ** 2 * K ** 2 + d3K ** 2))


# ---------------------------------------------------------------- Chern
def chern_fhs(Hfunc, bands, nk=60, kmin=-np.pi, kmax=np.pi):
    """FHS lattice Chern number of the (possibly degenerate) set ``bands``."""
    ks = np.linspace(kmin, kmax, nk, endpoint=False)
    U = None
    vecs = np.empty((nk, nk), dtype=object)
    for i, kx in enumerate(ks):
        for j, ky in enumerate(ks):
            w, v = np.linalg.eigh(Hfunc(kx, ky))
            vecs[i, j] = v[:, bands]

    def link(a, b):
        return np.linalg.det(a.conj().T @ b)

    F = 0.0
    for i in range(nk):
        for j in range(nk):
            ip, jp = (i + 1) % nk, (j + 1) % nk
            u1 = link(vecs[i, j], vecs[ip, j])
            u2 = link(vecs[ip, j], vecs[ip, jp])
            u3 = link(vecs[ip, jp], vecs[i, jp])
            u4 = link(vecs[i, jp], vecs[i, j])
            F += np.angle(u1 * u2 * u3 * u4)
    return F / (2 * np.pi)


def hall_conductance_from_d(dfunc, nk=200):
    """sigma_xy of a 2x2 block in units e^2/h, with the sign convention of
    Eq. (7) (sigma = -N, N = skyrmion number of d^)."""
    return -skyrmion_number(dfunc, nk)


# ---------------------------------------------------------------- Z2
TRIM = [(0.0, 0.0), (np.pi, 0.0), (0.0, np.pi), (np.pi, np.pi)]


def z2_parity(Hfunc, P, n_occ, a=1.0):
    """Fu-Kane parity criterion.

    (-1)^nu = prod_{Gamma_i} delta_i,  delta_i = prod over Kramers pairs of the
    parity eigenvalue.  Because both members of a pair share the parity, delta_i
    is the square root of the product over all occupied states, computed here as
    the product of every second sorted eigenvalue of P restricted to the
    occupied subspace.
    """
    prod = 1
    deltas = []
    for kx, ky in TRIM:
        w, v = np.linalg.eigh(Hfunc(kx / a, ky / a))
        occ = v[:, :n_occ]
        Pm = occ.conj().T @ P @ occ
        xi = np.sort(np.linalg.eigvalsh(0.5 * (Pm + Pm.conj().T)))
        delta = int(np.prod(np.sign(xi[::2])))
        deltas.append(delta)
        prod *= delta
    return (0 if prod > 0 else 1), deltas


def wannier_centers(Hfunc, n_occ, nkx=41, nky=101, a=1.0, kxs=None):
    """Hybrid Wannier centres theta_n(kx)/(2pi) in [0,1) from the Wilson loop
    along ky, for kx in [0, pi/a] (or for the given ``kxs``)."""
    if kxs is None:
        # stay 1e-6 away from the TRIM lines kx = 0, pi/a: exactly on them the
        # occupied pair is degenerate along the whole ky loop and the
        # numerical Wilson loop is ill-conditioned (measure-zero lines).
        kxs = np.linspace(1e-6, np.pi / a - 1e-6, nkx)
    kys = np.linspace(0, 2 * np.pi / a, nky, endpoint=False)
    out = []
    # For every kx: Step 1 - occupied eigenvectors on a closed ky loop;
    # Step 2 - ordered product of (SVD-unitarised) overlap matrices = Wilson
    # loop W(kx); Step 3 - its eigenphases / 2pi are the hybrid Wannier centres.
    for kx in kxs:
        W = np.eye(n_occ, dtype=complex)
        vs = []
        for ky in kys:
            w, v = np.linalg.eigh(Hfunc(kx, ky))
            vs.append(v[:, :n_occ])
        vs.append(vs[0])
        for j in range(nky):
            Mj = vs[j].conj().T @ vs[j + 1]
            u, s, vh = np.linalg.svd(Mj)
            W = W @ (u @ vh)          # ordered product M_0 M_1 ... M_{N-1}
        th = np.angle(np.linalg.eigvals(W)) / (2 * np.pi) % 1.0
        out.append(np.sort(th))
    return kxs, np.array(out)


def unwrap_wcc(wcc):
    """Continuous Wannier-centre trajectories from sorted centres in [0, 1).

    Centres at consecutive k are matched by minimal circular displacement and
    unwrapped to real numbers.  Returns (trajectories, max |step|).
    """
    from itertools import permutations
    n = wcc.shape[1]
    traj = np.zeros_like(wcc, dtype=float)
    traj[0] = wcc[0]
    maxstep = 0.0
    for i in range(1, len(wcc)):
        best, bp = None, None
        for perm in permutations(range(n)):
            step = (wcc[i, list(perm)] - traj[i - 1] + 0.5) % 1.0 - 0.5
            cost = np.sum(step ** 2)
            if best is None or cost < best:
                best, bp = cost, step
        traj[i] = traj[i - 1] + bp
        maxstep = max(maxstep, np.abs(bp).max())
    return traj, maxstep


def z2_from_wcc(kxs, wcc, refs=(0.137, 0.413, 0.731)):
    """Z2 index from Wannier-centre flow over half the BZ.

    Z2 = parity of the number of times the continuous centre trajectories
    cross a horizontal reference line (any line, mod 1; Yu et al., PRB 84,
    075119 (2011)).  Several reference lines are used and must agree.
    Returns (z2, trajectories).
    """
    traj, maxstep = unwrap_wcc(wcc)
    if maxstep > 0.2:
        raise ValueError(f"k grid too coarse for Wannier-centre tracking (step {maxstep:.2f})")
    counts = []
    for c in refs:
        f = np.floor(traj - c)
        counts.append(int(np.abs(np.diff(f, axis=0)).sum()) % 2)
    if len(set(counts)) != 1:
        raise ValueError(f"reference lines disagree: {counts}")
    return counts[0], traj
