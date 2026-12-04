"""Band parameters for HgTe, CdTe and the Hg(1-x)Cd(x)Te alloy.

All numbers are those of Novik et al., Phys. Rev. B 72, 035321 (2005), Table I,
which is the parameter set the BHZ supporting material cites (its Ref. S1).

Conventions (Novik 2005):

* The zero of energy is the Gamma_8 band edge of bulk HgTe.
* Eg = E(Gamma_6) - E(Gamma_8); it is *negative* for HgTe (inverted band order).
* Valence-band offset (VBO) between HgTe and CdTe is 570 meV and is
  interpolated linearly in x.
* All parameters except Eg are interpolated linearly in x.  Eg(x, T) uses the
  Laurenti et al. (1990) formula quoted by Novik.
* The Luttinger parameters gamma_1,2,3 and kappa are the *8-band* (modified)
  ones, i.e. the Gamma_6 contribution is removed because it is treated exactly.
"""
from dataclasses import dataclass, replace
import math

from .constants import E0


@dataclass(frozen=True)
class Material:
    """Bulk band parameters of a zinc-blende semiconductor in the Kane model."""
    name: str
    Eg: float      # E(Gamma6) - E(Gamma8)                 [eV]
    Delta: float   # spin-orbit splitting Gamma8 - Gamma7  [eV]
    EP: float      # Kane energy 2 m0 P^2 / hbar^2         [eV]
    F: float       # remote-band contribution to Gamma6 mass
    g1: float      # gamma_1
    g2: float      # gamma_2
    g3: float      # gamma_3
    kappa: float   # Luttinger kappa
    VBO: float     # Gamma8 band edge relative to HgTe Gamma8 [eV]

    # ------------------------------------------------------------ derived
    @property
    def Ev(self) -> float:
        """Gamma8 band edge [eV]."""
        return self.VBO

    @property
    def Ec(self) -> float:
        """Gamma6 band edge [eV]."""
        return self.VBO + self.Eg

    @property
    def Eso(self) -> float:
        """Gamma7 (split-off) band edge [eV]."""
        return self.VBO - self.Delta

    @property
    def P(self) -> float:
        """Kane matrix element P = sqrt(EP * hbar^2/2m0)  [eV A]."""
        return math.sqrt(self.EP * E0)

    @property
    def Aprime(self) -> float:
        """Free + remote kinetic coefficient of Gamma6: (1+2F) hbar^2/2m0 [eV A^2]."""
        return (1.0 + 2.0 * self.F) * E0


HGTE = Material("HgTe", Eg=-0.303, Delta=1.08, EP=18.8, F=0.0,
                g1=4.1, g2=0.5, g3=1.3, kappa=-0.4, VBO=0.0)

CDTE = Material("CdTe", Eg=1.606, Delta=0.91, EP=18.8, F=-0.09,
                g1=1.47, g2=-0.28, g3=0.03, kappa=-1.31, VBO=-0.57)


def eg_alloy(x: float, T: float = 0.0) -> float:
    """Band gap of Hg(1-x)Cd(x)Te (Laurenti et al. 1990, as used by Novik 2005)."""
    eg0 = -0.303 * (1 - x) + 1.606 * x - 0.132 * x * (1 - x)
    num = (6.3 * (1 - x) - 3.25 * x - 5.92 * x * (1 - x)) * 1e-4
    den = 11.0 * (1 - x) + 78.7 * x + T
    return eg0 + num * T ** 2 / den


def hgcdte(x: float, T: float = 0.0) -> Material:
    """Hg(1-x)Cd(x)Te alloy: linear interpolation except for Eg."""
    def lin(a, b):
        return (1 - x) * a + x * b
    h, c = HGTE, CDTE
    return Material(
        name=f"Hg{1 - x:.2f}Cd{x:.2f}Te",
        Eg=eg_alloy(x, T),
        Delta=lin(h.Delta, c.Delta),
        EP=lin(h.EP, c.EP),
        F=lin(h.F, c.F),
        g1=lin(h.g1, c.g1),
        g2=lin(h.g2, c.g2),
        g3=lin(h.g3, c.g3),
        kappa=lin(h.kappa, c.kappa),
        VBO=lin(h.VBO, c.VBO),
    )


def hgte_at(T: float) -> Material:
    """HgTe with temperature-dependent gap (x = 0 limit of :func:`eg_alloy`)."""
    return replace(HGTE, Eg=eg_alloy(0.0, T))


#: barrier used in all BHZ figures: Hg0.32Cd0.68Te
BARRIER_X = 0.68
BARRIER = hgcdte(BARRIER_X)
