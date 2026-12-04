# Topological quantization of the spin Hall effect: a numerical reproduction

This folder reproduces, from scratch, every result in

> **X.-L. Qi, Y.-S. Wu and S.-C. Zhang**, *Topological quantization of the spin Hall effect in two-dimensional paramagnetic semiconductors*, **Phys. Rev. B 74, 085308 (2006)**. [doi:10.1103/PhysRevB.74.085308](https://doi.org/10.1103/PhysRevB.74.085308) · [arXiv:cond-mat/0505308](https://arxiv.org/abs/cond-mat/0505308)

The paper's two-band lattice model of the quantum anomalous Hall (QAH) effect, Eq. (7), is the one now known as the **Qi–Wu–Zhang (QWZ) model**. Every figure has been regenerated. Every quantized conductance is computed in up to five independent ways. **All 45 numerical checks against the paper pass** ([validation report](results/validation_report.md)).

![Overview](results/figures/overview.png)

*(a) QAH model: 2πσ<sub>xy</sub> takes the quantized values of Eq. (8). (b) QSH ribbon: on each edge the Γ¹² = ±1 sectors move in opposite directions (Fig. 3). (c) The conserved Γ¹² spin Hall conductivity is quantized, |σ<sup>Γ</sup><sub>xy</sub>| = 2/π (Eq. 19). The conventional S<sub>z</sub> spin Hall conductivity is not. (d) In a real-time Laughlin–Halperin flux insertion, 2n = 4 units of Γ¹² and no charge cross the sample per flux quantum (Eq. 22).*

---

## Quick start

```bash
pip install -r requirements.txt          # numpy, scipy, matplotlib, pytest
```

```bash
python -m pytest -q tests                # 36 unit tests, ~10 s
```

```bash
python scripts/run_all.py                # every figure, the data and the validation (~15 min)
```

```bash
QWZ_FAST=1 python scripts/run_all.py     # smaller systems (~4 min)
```

```bash
python scripts/validate.py               # re-check the stored results against the paper
```

You can also use `make test | all | fast | validate | overview | tables | clean`. The code needs Python ≥ 3.9 and only NumPy, SciPy and Matplotlib.

## Paper → code map

| Paper | Physics | Script | Figure |
|---|---|---|---|
| Fig. 1 | skyrmion texture of **d̂**(k), n = 1 | `fig1_skyrmion.py` | [fig1](results/figures/fig1_skyrmion.png) |
| Eqs. (2)–(8), App. A | Kubo formula ⇒ σ<sub>xy</sub> = −n/2π; phase diagram | `eq8_qah_phase.py` | [eq8](results/figures/eq8_qah_phase.png) |
| Fig. 2 | QAH ribbon: chiral edge states | `fig2_qah_edge.py` | [fig2](results/figures/fig2_qah_edge.png) |
| Eqs. (9)–(15) | J = 3/2 Luttinger model, SO(5) Γ algebra | `luttinger_checks.py` | JSON only |
| Eqs. (16)–(19) | quantized Γ¹² spin Hall conductivity | `eq19_spin_hall.py` | [eq19](results/figures/eq19_spin_hall.png) |
| Fig. 3 | QSH ribbon: 4 helical edge states per boundary | `fig3_qsh_edge.py` | [fig3](results/figures/fig3_qsh_edge.png) |
| Eqs. (20)–(22) | Laughlin–Halperin flux insertion, in real time | `flux_insertion.py` | [flux](results/figures/flux_insertion.png) |
| Eq. (23) | mirror breaking ⇒ edge gap ∝ cV | `mirror_breaking.py` | [mirror](results/figures/mirror_breaking.png) |
| Fig. 4, Eq. (24) | residual ballistic conductance 4e²/h | `fig4_conductance.py` | [fig4](results/figures/fig4_conductance.png) |

<p align="center">
<img src="results/figures/fig2_qah_edge.png" height="360"> &nbsp;
<img src="results/figures/fig3_qsh_edge.png" height="300">
</p>

## Headline numbers

Units are e = ħ = a = 1, so 2πσ = 1 is one conductance quantum e²/h. Energies are in units of the hopping t.

| Quantity | Paper | This code |
|---|---|---|
| 2πσ<sub>xy</sub>, QAH (0<e<sub>s</sub><2 / 2<e<sub>s</sub><4 / else) | +1 / −1 / 0 | same to < 10⁻¹² (Kubo, Eq. 6, FHS, lattice skyrmion) |
| Skyrmion number, Fig. 1 | 1 | 1.0000000000 |
| Fig. 2 Fermi-level edge momenta | ±0.16π | ±0.1637π |
| Fig. 2(b) boundary-site density | ≈ 0.94 | 0.944 |
| \|πσ<sup>Γ</sup><sub>xy</sub>\|, 0<e<sub>s</sub><4 | 2 | 2.00000000 |
| Edge states per boundary (Fig. 3) | 4 | 4 |
| Γ¹² pumped per flux quantum (Eq. 22) | 2n = 4 | +4.000000 (40×48 cylinder, real time) |
| Charge pumped per flux quantum (QSH) | 0 | < 10⁻¹⁰ |
| Edge gap with mirror breaking | ∝ cV | 1.97 cV |
| Residual ballistic conductance | 4e²/h | 4e²/h (mode count and RGF agree to 10⁻⁸) |

## Errata and inferred parameters

Each item below is fixed by quantitative agreement with the paper and checked by a test.

1. **Kinetic term.** The paper never writes ε(k). The band edges of Figs. 2(a) and 3(a) fix it as ε(k) = −2t(cos k<sub>x</sub> + cos k<sub>y</sub>).
2. **Fig. 3 caption.** The caption prints "t/V = 4". It should read **V/t = 4**: the printed value gives a metal (indirect gap −7.0t), while V/t = 4 gives an insulator (gap +3.31t).
3. **Eq. (9) sign.** The Luttinger Hamiltonian needs **−(γ₂/m)(S·k)²**. With the printed "+" sign the eigenvalues miss Eq. (11) by about 92. With "−" they match to 10⁻¹⁴.
4. **Sign of Eqs. (17)/(19).** With the paper's own Eq. (6) convention, the Kubo formula gives σ<sup>Γ</sup><sub>xy</sub> = −2/π. The magnitude 2/π matches the paper. The real-time flux insertion confirms the sign independently.

## Beyond the paper

- **Z₂ view.** A time-reversal-symmetric λΓ¹ term also opens an edge gap (≈ √3 λ), and λ<sub>i</sub>Γ¹ disorder destroys the 4e²/h plateau. Disorder that conserves Γ¹² leaves the plateau exact. In other words, spin Chern number 2 is Z₂-trivial, as Kane–Mele and BHZ later showed.
- **Continuum vs lattice.** The continuum model (12) has a non-integer winding number (3/2 or −1/2). Only the lattice regularization (18) quantizes σ<sup>Γ</sup>.
- **Non-conserved spin.** σ<sup>S<sub>z</sub></sup><sub>xy</sub> = −½σ<sup>Γ</sup> − σ<sup>Γ³⁴</sup> is not quantized.

## Layout

```
qwz/                 the library (each module explains its role and equations at the top)
  fourier.py         exact Fourier-polynomial (tight-binding) form of H(k), current operators, ribbon hoppings
  matrices.py        Pauli, spin-3/2 and SO(5) Γ matrices; Γ^{ab}; time reversal; unitary of Eq. (14)
  models.py          QAHModel (Eq. 7), QSHModel (Eqs. 12/15/18, optional Eq. 23 term), continuum Luttinger
  topology.py        Kubo formula (A2), projector form, Eq. (6) quadrature, lattice skyrmion, FHS Chern
  strip.py           ribbon spectra, edge-state labelling, Fermi-level crossings
  pump.py            spectral flow and real-time flux insertion (Eqs. 20-22)
  transport.py       mode counting and recursive-Green's-function Landauer transmission
  plotting.py        shared figure style
scripts/             one script per paper result (commented step by step), plus
  run_all.py         the whole pipeline
  overview_figure.py the summary figure above
  validate.py        45 checks against the paper -> results/validation_report.md
  make_report_tables.py  LaTeX tables and macros for the report
tests/               pytest suite: algebra, invariants, edges, pump, transport
results/             figures/ (PDF+PNG), data/ (raw JSON), tables/ (LaTeX), validation_report.md
report/              LaTeX source and PDF of the full reproduction report
```

The full write-up, with derivations, conventions and every table, is in [`report/qwz2006_reproduction.pdf`](report/qwz2006_reproduction.pdf). To rebuild it, see `report/README_build.txt`.

## References

**Paper reproduced here**

- X.-L. Qi, Y.-S. Wu, S.-C. Zhang, *Topological quantization of the spin Hall effect in two-dimensional paramagnetic semiconductors*, Phys. Rev. B **74**, 085308 (2006). [doi:10.1103/PhysRevB.74.085308](https://doi.org/10.1103/PhysRevB.74.085308)

**Background and context**

- D. J. Thouless, M. Kohmoto, M. P. Nightingale, M. den Nijs, Phys. Rev. Lett. **49**, 405 (1982): TKNN invariant.
- F. D. M. Haldane, Phys. Rev. Lett. **61**, 2015 (1988): QAH effect without Landau levels.
- R. B. Laughlin, Phys. Rev. B **23**, 5632 (1981); B. I. Halperin, Phys. Rev. B **25**, 2185 (1982): flux-insertion argument.
- J. M. Luttinger, Phys. Rev. **102**, 1030 (1956): the J = 3/2 Hamiltonian.
- S. Murakami, N. Nagaosa, S.-C. Zhang, Phys. Rev. B **69**, 235206 (2004): SO(5) Γ-matrix form of the Luttinger model.
- C. L. Kane, E. J. Mele, Phys. Rev. Lett. **95**, 226801 and 146802 (2005): Z₂ topological order and the QSH effect.
- D. N. Sheng, Z. Y. Weng, L. Sheng, F. D. M. Haldane, Phys. Rev. Lett. **97**, 036808 (2006): spin Chern numbers.
- B. A. Bernevig, T. L. Hughes, S.-C. Zhang, Science **314**, 1757 (2006): QSH effect in HgTe quantum wells.
- M. König *et al.*, Science **318**, 766 (2007): experimental observation of the QSH effect.

**Numerical methods**

- T. Fukui, Y. Hatsugai, H. Suzuki, J. Phys. Soc. Jpn. **74**, 1674 (2005): lattice Chern number.
- B. Berg, M. Lüscher, Nucl. Phys. B **190**, 412 (1981): lattice topological charge.
- A. Van Oosterom, J. Strackee, IEEE Trans. Biomed. Eng. **BME-30**, 125 (1983): solid angle of a triangle.
- M. P. López Sancho, J. M. López Sancho, J. Rubio, J. Phys. F **15**, 851 (1985): surface Green's functions.
- D. S. Fisher, P. A. Lee, Phys. Rev. B **23**, 6851 (1981): transmission from Green's functions.

If you use this code, please cite the original paper above.
