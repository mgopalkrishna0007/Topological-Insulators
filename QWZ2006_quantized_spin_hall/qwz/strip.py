"""
Ribbon (strip / cylinder) geometry: open boundary conditions along x with
sites ix = 1..Lx (psi = 0 at ix = 0 and Lx+1, as in the paper), periodic
along y so that k_y is a good quantum number.

Tools to
  * build H(k_y) and dH/dk_y for any lattice model (via its MatrixFourier),
  * compute the ribbon spectrum E_m(k_y)  (Figs. 2a, 3a),
  * locate every Fermi-level crossing, and characterise the state there by
    its edge (left = small ix), group velocity v_y (Hellmann-Feynman) and any
    site-local operator (e.g. Gamma^{12}),
  * compute site-resolved densities  |phi(ix)|^2   (Fig. 2b).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.optimize import brentq


def ribbon_hamiltonian(h, Lx: int, ky: float, dky: bool = False) -> np.ndarray:
    """(Lx*dim) x (Lx*dim) ribbon Hamiltonian; block (ix, ix+Rx) = h_{Rx}(ky)."""
    blocks = h.x_hoppings_dky(ky) if dky else h.x_hoppings(ky)
    d = h.dim
    H = np.zeros((Lx * d, Lx * d), dtype=complex)
    for Rx, B in blocks.items():
        for ix in range(Lx):
            jx = ix + Rx
            if 0 <= jx < Lx:
                H[ix * d:(ix + 1) * d, jx * d:(jx + 1) * d] += B
    return H


def ribbon_bands(h, Lx: int, kys, return_vectors: bool = False):
    kys = np.atleast_1d(kys)
    Es, Vs = [], []
    for ky in kys:
        H = ribbon_hamiltonian(h, Lx, ky)
        if return_vectors:
            E, V = np.linalg.eigh(H)
            Es.append(E)
            Vs.append(V)
        else:
            Es.append(np.linalg.eigvalsh(H))
    if return_vectors:
        return np.array(Es), np.array(Vs)
    return np.array(Es)


def site_weights(vec: np.ndarray, Lx: int, dim: int) -> np.ndarray:
    """|phi(ix)|^2 summed over orbitals; vec may be (Lx*dim,) or (Lx*dim, n)."""
    v = vec.reshape(Lx, dim, -1)
    return np.sum(np.abs(v) ** 2, axis=1).squeeze()


def local_operator(op: np.ndarray, Lx: int) -> np.ndarray:
    """Site-diagonal operator  1_{Lx} (x) op."""
    return np.kron(np.eye(Lx), op)


def _expect(vec, M):
    return float(np.real(np.vdot(vec, M @ vec)))


def resolve_degenerate(E, V, ops, tol=1e-8):
    """
    Inside each group of (near-)degenerate eigenvectors, rotate the basis so
    that the operators in ``ops`` (applied in order) are diagonal.  Used to
    separate e.g. the degenerate (Gamma12=+1, left) and (Gamma12=-1, right)
    edge states of the QSH ribbon.
    """
    V = V.copy()
    n = len(E)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(E[j] - E[i]) < tol:
            j += 1
        if j - i > 1:
            sub = V[:, i:j]
            for M in ops:
                A = sub.conj().T @ M @ sub
                w, u = np.linalg.eigh(0.5 * (A + A.conj().T))
                sub = sub @ u
            V[:, i:j] = sub
        i = j
    return V


def fermi_crossings(h, Lx: int, mu: float, nk: int = 2001,
                    ops: Optional[Dict[str, np.ndarray]] = None,
                    resolve_ops=None, ky_range=(-np.pi, np.pi)):
    """
    All solutions of E_m(k_y) = mu of the ribbon, refined by root finding.

    Returns a list of dicts with keys
      ky, E, vy (= dE/dky), xmean (1-based), edge ('L' or 'R'),
      wL (weight in the left half), and <O> for every operator in ``ops``.
    ``ops`` are orbital (dim x dim) operators, promoted to site-local ones.
    """
    ops = ops or {}
    big_ops = {k: local_operator(v, Lx) for k, v in ops.items()}
    res_ops = [local_operator(o, Lx) for o in (resolve_ops or [])]
    X = local_operator(np.eye(h.dim), Lx) * 0  # placeholder for shape
    xs = np.repeat(np.arange(1, Lx + 1), h.dim)
    X = np.diag(xs.astype(float))

    kys = np.linspace(ky_range[0], ky_range[1], nk)
    E = ribbon_bands(h, Lx, kys)
    out = []
    nb = E.shape[1]
    for m in range(nb):
        f = E[:, m] - mu
        idx = np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]
        for i in idx:
            g = lambda k: np.linalg.eigvalsh(ribbon_hamiltonian(h, Lx, k))[m] - mu  # noqa: E731
            k0 = brentq(g, kys[i], kys[i + 1], xtol=1e-13)
            H = ribbon_hamiltonian(h, Lx, k0)
            w, vecs = np.linalg.eigh(H)
            if res_ops:
                vecs = resolve_degenerate(w, vecs, res_ops + [X])
            dH = ribbon_hamiltonian(h, Lx, k0, dky=True)
            # among (possibly degenerate) states at mu, pick each one once:
            deg = np.where(np.abs(w - w[m]) < 1e-8)[0]
            for j in deg:
                if any(abs(c["ky"] - k0) < 1e-9 and c["_j"] == j for c in out):
                    continue
                vec = vecs[:, j]
                wts = site_weights(vec, Lx, h.dim)
                rec = {
                    "ky": k0,
                    "E": w[j],
                    "vy": _expect(vec, dH),
                    "xmean": float(np.sum(np.arange(1, Lx + 1) * wts)),
                    "wL": float(wts[: Lx // 2].sum()),
                    "_j": j,
                }
                rec["edge"] = "L" if rec["wL"] > 0.5 else "R"
                for k, M in big_ops.items():
                    rec[k] = _expect(vec, M)
                out.append(rec)
    for r in out:
        r.pop("_j", None)
    out.sort(key=lambda r: (r["ky"], r["edge"]))
    return out


def classify_states(E, V, Lx, dim, edge_frac: float = 0.25, thresh: float = 0.8):
    """
    Label ribbon eigenstates as 'L', 'R' (edge) or 'B' (bulk): a state is an
    edge state if more than ``thresh`` of its weight sits within ``edge_frac``*Lx
    sites of one boundary.
    """
    ncut = max(1, int(round(edge_frac * Lx)))
    labels = []
    for j in range(V.shape[1]):
        w = site_weights(V[:, j], Lx, dim)
        if w[:ncut].sum() > thresh:
            labels.append("L")
        elif w[-ncut:].sum() > thresh:
            labels.append("R")
        else:
            labels.append("B")
    return np.array(labels)
