r"""E1/H1 subbands of a HgTe quantum well and extraction of the BHZ model.

Given a :class:`~bhz2006.kane.QuantumWell`, this module

1. finds the k=0 states |E1,+>, |H1,+> in the exactly decoupled m_J sectors
   (m_J = +1/2: G6 + LH + SO components; m_J = +3/2: HH),
2. builds their Kramers partners |E1,->, |H1,-> = Theta |E1,+>, Theta |H1,+>,
3. fixes the gauge so that the projected Hamiltonian has the BHZ form
   (SOM Eq. 19) with a real A,
4. extracts the BHZ parameters A, B, C, D, M in three ways:

   * ``first_order``  : the projection of SOM Eq. (16), i.e. first-order
     degenerate perturbation theory in the 4-state basis (what the SOM
     describes),
   * ``lowdin``       : quasi-degenerate (Lowdin) perturbation theory to second
     order, including the coupling of E1/H1 to *all* remote subbands,
   * ``fit``          : least-squares fit of the 4-band BHZ dispersion to the
     exact 8-band subband dispersion for k <= k_max.

BHZ effective Hamiltonian (upper block, basis |E1,+>, |H1,+>):

    h(k) = eps(k) + d.sigma,   eps = C - D k^2,
    d = (A kx, A ky, M - B k^2).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import cached_property

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import least_squares

from .kane import QuantumWell, time_reversal_j, parity


@dataclass
class BHZParams:
    """Parameters of the continuum BHZ model (SOM Eq. 19)."""
    A: float   # eV A
    B: float   # eV A^2
    C: float   # eV
    D: float   # eV A^2
    M: float   # eV

    def as_dict(self):
        return asdict(self)

    def h(self, kx, ky):
        """Upper 2x2 block h(k)."""
        k2 = kx * kx + ky * ky
        eps = self.C - self.D * k2
        m = self.M - self.B * k2
        return np.array([[eps + m, self.A * (kx - 1j * ky)],
                         [self.A * (kx + 1j * ky), eps - m]])

    def H4(self, kx, ky):
        """Full 4x4 BHZ Hamiltonian diag(h(k), h*(-k)) (SOM Eq. 19)."""
        H = np.zeros((4, 4), complex)
        H[:2, :2] = self.h(kx, ky)
        H[2:, 2:] = self.h(-kx, -ky).conj()
        return H

    def bands(self, k):
        """E_+(k), E_-(k) (each doubly degenerate)."""
        k = np.asarray(k, float)
        eps = self.C - self.D * k ** 2
        r = np.sqrt(self.A ** 2 * k ** 2 + (self.M - self.B * k ** 2) ** 2)
        return eps + r, eps - r


#: Table S1 of the BHZ supporting material (Hg0.32Cd0.68Te/HgTe), units eV, A
TABLE_S1 = {
    58.0: BHZParams(A=-3.62, B=-18.0, C=-0.0180, D=-0.594, M=0.00922),
    70.0: BHZParams(A=-3.42, B=-16.9, C=-0.0263, D=0.514, M=-0.00686),
}

#: Koenig et al., J. Phys. Soc. Jpn. 77, 031007 (2008), Table 1: 8-band k.p
#: parameters of a 7.0 nm well (C is not given there; set to 0).  The same
#: table gives the bulk-inversion-asymmetry coupling Delta = 1.6 meV.
KOENIG_2008 = {
    70.0: BHZParams(A=3.645, B=-68.6, C=0.0, D=-51.2, M=-0.010),
}
KOENIG_2008_BIA = 0.0016  # eV


class Subbands:
    """E1/H1 subbands of a quantum well and the BHZ reduction."""

    def __init__(self, qw: QuantumWell, A_sign: float = -1.0):
        self.qw = qw
        self.A_sign = A_sign
        self.T = time_reversal_j()[: qw.nb, : qw.nb]

    # ----------------------------------------------------------- k = 0
    def _sector(self, comps, nev=10):
        qw = self.qw
        comps = [c for c in comps if c < qw.nb]
        H = qw.sector_hamiltonian(comps)
        w, v = spla.eigsh(H, k=nev, sigma=0.0, which="LM")
        o = np.argsort(w)
        return comps, w[o], v[:, o]

    def _embed(self, comps, vsec):
        qw = self.qw
        f = np.zeros((qw.N, qw.nb), complex)
        f[:, comps] = vsec.reshape(qw.N, len(comps))
        return f.ravel()

    @cached_property
    def k0(self):
        """Dictionary with energies and full-space vectors of E1+, H1+."""
        qw = self.qw
        comps, w, v = self._sector([0, 3, 6], nev=10)
        # E1+: the m_J=+1/2 state with even G6 envelope and the largest G6 weight
        best, score = None, -1
        for i in range(len(w)):
            f = v[:, i].reshape(qw.N, len(comps))
            wt = np.sum(np.abs(f) ** 2, axis=0)
            wt = wt / wt.sum()
            if parity(qw, f[:, 0]) > 0.5 and abs(w[i]) < 0.2 and wt[0] > score:
                best, score = i, wt[0]
        e1 = self._embed(comps, v[:, best])
        E1 = w[best]
        compsh, wh, vh = self._sector([2], nev=4)
        ih = np.argmax(wh)                      # highest HH level = H1
        h1 = self._embed(compsh, vh[:, ih])
        H1 = wh[ih]
        return dict(E1=E1, H1=H1, e1=e1, h1=h1, wG6=score)

    def _tr(self, vec):
        f = self.qw.spinor(vec)
        return (f.conj() @ self.T.T).ravel()

    @cached_property
    def basis(self) -> np.ndarray:
        """(dim, 4) matrix with columns |E1,+>, |H1,+>, |E1,->, |H1,->."""
        k0 = self.k0
        e1 = k0["e1"] / np.linalg.norm(k0["e1"])
        h1 = k0["h1"] / np.linalg.norm(k0["h1"])
        # gauge: make <E1+|H1x|H1+> real with sign A_sign
        H1x = self.qw.blocks["H1x"]
        a = np.vdot(e1, H1x @ h1)
        h1 = h1 * (np.conj(a) / abs(a)) * self.A_sign
        e1m, h1m = self._tr(e1), self._tr(h1)
        return np.column_stack([e1, h1, e1m, h1m])

    # --------------------------------------------------- projected model
    def projected(self, kx, ky):
        """First-order projected 4x4 Hamiltonian (SOM Eq. 16)."""
        Bm = self.basis
        return Bm.conj().T @ (self.qw.hamiltonian(kx, ky) @ Bm)

    def first_order(self) -> BHZParams:
        Bm = self.basis
        b = self.qw.blocks
        P = {k: Bm.conj().T @ (v @ Bm) for k, v in b.items()}
        return self._params_from(P["H0"], P["H1x"], P["H2xx"])

    def _params_from(self, H0, H1x, H2xx) -> BHZParams:
        e1, h1 = H0[0, 0].real, H0[1, 1].real
        C, M = (e1 + h1) / 2, (e1 - h1) / 2
        A = H1x[0, 1].real                  # h_12 = A kx at ky = 0
        cE, cH = H2xx[0, 0].real, H2xx[1, 1].real
        # cE = -(B + D),  cH = -(D - B)
        B = -(cE - cH) / 2
        D = -(cE + cH) / 2
        return BHZParams(A=A, B=B, C=C, D=D, M=M)

    # ---------------------------------------------- second-order Lowdin
    def lowdin(self) -> BHZParams:
        """Second-order quasi-degenerate perturbation theory (all subbands)."""
        qw = self.qw
        H0 = qw.blocks["H0"].toarray()
        w, V = sla.eigh(H0)
        Bm = self.basis
        # remove the 4 model states from V
        ov = np.abs(Bm.conj().T @ V) ** 2
        model = np.argsort(ov.sum(axis=0))[-4:]
        mask = np.ones(len(w), bool)
        mask[model] = False
        Vr, wr = V[:, mask], w[mask]
        Em = np.real(np.diag(Bm.conj().T @ (qw.blocks["H0"] @ Bm)))
        H1x = qw.blocks["H1x"]
        X = Vr.conj().T @ (H1x @ Bm)          # <l|H1x|m>
        den = Em[None, :] - wr[:, None]
        second = 0.5 * (X.conj().T @ (X / den) + (X / den).conj().T @ X)
        P2 = Bm.conj().T @ (qw.blocks["H2xx"] @ Bm) + second
        P0 = Bm.conj().T @ (qw.blocks["H0"] @ Bm)
        P1 = Bm.conj().T @ (H1x @ Bm)
        return self._params_from(P0, P1, P2)

    # ------------------------------------------------------- dispersion
    def dispersion(self, ks, direction=(1.0, 0.0), nev=8):
        """Exact subband energies and E1/H1 character along a direction.

        Returns
        -------
        E : (nk, nev) energies sorted ascending
        wE, wH : (nk, nev) weights of the eigenvectors on span{E1+-} and
                 span{H1+-} of the k=0 basis
        """
        ux, uy = np.asarray(direction, float) / np.linalg.norm(direction)
        Bm = self.basis
        Es, wEs, wHs = [], [], []
        center = 0.5 * (self.k0["E1"] + self.k0["H1"])
        for k in ks:
            H = self.qw.hamiltonian(k * ux, k * uy)
            w, v = spla.eigsh(H, k=nev, sigma=center, which="LM")
            o = np.argsort(w)
            w, v = w[o], v[:, o]
            pr = np.abs(Bm.conj().T @ v) ** 2
            Es.append(w)
            wEs.append(pr[0] + pr[2])
            wHs.append(pr[1] + pr[3])
        return np.array(Es), np.array(wEs), np.array(wHs)

    def four_bands(self, ks, direction=(1.0, 0.0)):
        """The 4 eigenvalues with the largest E1/H1 weight at each k."""
        E, wE, wH = self.dispersion(ks, direction)
        out = []
        for e, a, b in zip(E, wE, wH):
            idx = np.argsort(a + b)[-4:]
            out.append(np.sort(e[idx]))
        return np.array(out)

    def fit(self, kmax=0.01, nk=21, direction=(1.0, 0.0), x0=None) -> BHZParams:
        """Fit A, B, D of the BHZ dispersion to the exact subbands (C, M fixed)."""
        ks = np.linspace(0, kmax, nk)
        E4 = self.four_bands(ks, direction)
        Eup = 0.5 * (E4[:, 2] + E4[:, 3])
        Elo = 0.5 * (E4[:, 0] + E4[:, 1])
        fo = self.first_order()
        C, M = fo.C, fo.M

        def res(p):
            A, B, D = p
            m = BHZParams(A=A, B=B, C=C, D=D, M=M)
            up, lo = m.bands(ks)
            return np.concatenate([up - Eup, lo - Elo]) * 1e3

        if x0 is None:
            lo = self.lowdin()
            x0 = [abs(lo.A), lo.B, lo.D]
        sol = least_squares(res, x0=x0)
        self.fit_rms_meV = float(np.sqrt(np.mean(sol.fun ** 2)))
        J = sol.jac
        dof = max(len(sol.fun) - len(sol.x), 1)
        s2 = np.sum(sol.fun ** 2) / dof
        try:
            cov = np.linalg.inv(J.T @ J) * s2
            self.fit_stderr = dict(zip("ABD", np.sqrt(np.diag(cov))))
        except np.linalg.LinAlgError:
            self.fit_stderr = dict(A=np.nan, B=np.nan, D=np.nan)
        A, B, D = sol.x
        return BHZParams(A=self.A_sign * abs(A), B=B, C=C, D=D, M=M)


# --------------------------------------------------------------------------
# convenience: k = 0 levels and the critical thickness
# --------------------------------------------------------------------------
def k0_levels(d, nbands=8, h=0.5, Lb=150.0, well=None, barrier=None):
    """(E1, H1) at k_par = 0 for well width d [A] from the exact k.p model."""
    kw = dict(d=d, nbands=nbands, h=h, Lb=Lb)
    if well is not None:
        kw["well"] = well
    if barrier is not None:
        kw["barrier"] = barrier
    sb = Subbands(QuantumWell(**kw))
    return sb.k0["E1"], sb.k0["H1"]


def critical_thickness(level_func, lo=50.0, hi=75.0, tol=1e-3):
    """Root of E1(d) - H1(d) for a function d -> (E1, H1)."""
    from scipy.optimize import brentq

    def f(d):
        e1, h1 = level_func(d)
        return e1 - h1
    dc = brentq(f, lo, hi, xtol=tol)
    return dc, level_func(dc)[1]
