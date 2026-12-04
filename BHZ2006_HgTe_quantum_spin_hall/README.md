# Quantum spin Hall effect in HgTe quantum wells: a numerical reproduction

This folder reproduces, from first principles, every figure and table in

> **B. A. Bernevig, T. L. Hughes and S.-C. Zhang**, *Quantum spin Hall effect and topological phase transition in HgTe quantum wells*, **Science 314, 1757 (2006)**. [doi:10.1126/science.1133734](https://doi.org/10.1126/science.1133734) · [arXiv:cond-mat/0611399](https://arxiv.org/abs/cond-mat/0611399) (including the Supporting Online Material, SOM)

The starting point is the eight-band Kane **k·p** theory of the HgTe/HgCdTe quantum well. The code then reduces it to the four-band **BHZ model**, puts that model on a lattice, computes its topological invariants and edge states, and simulates the proposed transport experiments with a Landauer–Büttiker code written from scratch. **All 36 numerical checks against the paper pass** ([validation report](results/validation_report.md)). Five of these checks confirm, by design, places where the paper as printed is inconsistent (see [Errata](#errata-found-in-the-paper)).

![Overview](results/figures/overview.png)

*(a) As the well widens, the E1 and H1 subbands cross at a critical thickness d<sub>c</sub>: the band inversion (paper Fig. 2A). (b) In the inverted well (70 Å), a ribbon carries helical edge states, with the two "spin" blocks moving in opposite directions on each edge. (c) The two-terminal conductance in the bulk gap is 2e²/h for 70 Å and zero for 58 Å (paper Fig. 3B). (d) Topology of the lattice model, Eq. (6): each block has a Hall conductance of ±1, and the Z₂ index is odd on the QSH side.*

---

## Quick start

```bash
pip install -r requirements.txt          # numpy, scipy, matplotlib, pytest
```

```bash
python -m pytest -q tests                # 45 unit tests, ~20 s
```

```bash
python scripts/run_all.py                # every figure, the data and the validation (~25 min on 4 cores)
```

```bash
python scripts/run_all.py --fast         # coarser transport grids (~14 min)
```

```bash
python scripts/validate.py               # re-check the stored results against the paper
```

You can also use `make test | all | fast | validate | overview`. To run a single step: `python scripts/run_all.py --only fig2a_levels_vs_d`. The code needs Python ≥ 3.9 and only NumPy, SciPy and Matplotlib.

## Paper → code map

| Paper | Physics | Script | Figure |
|---|---|---|---|
| Fig. 1A, 1B | bulk HgTe/CdTe bands; normal vs inverted well | `fig1_bulk_bands.py` | [fig1](results/figures/fig1_bulk_bands.png) |
| Fig. 2A | E1, H1 vs well width d; critical thickness d<sub>c</sub> | `fig2a_levels_vs_d.py` | [fig2a](results/figures/fig2a_levels_vs_d.png) |
| SOM Eqs. 9–15 | analytic E1/H1 (implemented literally) | `bhz2006/som_analytic.py` | used in Fig. 2A |
| SOM Table S1 | BHZ parameters A, B, C, D, M (four extraction methods) | `table_s1_params.py` | [params](results/figures/params_vs_d.png) |
| SOM Fig. 1, Fig. 2B | subband dispersions and E1/H1 "cones" | `fig2b_figS1_dispersion.py` | [S1](results/figures/figS1_dispersion.png), [cones](results/figures/fig2b_cones.png) |
| Fig. 2C, Eq. (7) | meron textures, winding N(K), role of B | `fig2c_topology.py` | [merons](results/figures/fig2c_merons.png) |
| Eq. (6) | lattice model: σ<sub>xy</sub> and Z₂ vs M/2B | `fig2c_topology.py` | [phase](results/figures/phase_diagram.png) |
| text | helical edge states (one Kramers pair per edge) | `fig_edge_states.py` | [edges](results/figures/edge_states.png) |
| Fig. 3 | two- and six-terminal transport, disorder | `fig3_transport.py` | [fig3](results/figures/fig3_transport.png) |
| beyond paper | Z₂ with bulk inversion asymmetry (Wannier flow) | `fig_z2_bia.py` | [z2](results/figures/z2_bia.png) |
| diagnostic | which model reproduces the published E1(d)? | `scan_e1_variants.py` | `e1_variants.csv` |

<p align="center">
<img src="results/figures/fig2a_levels_vs_d.png" width="49%">
<img src="results/figures/edge_states.png" width="49%">
</p>

## Headline numbers

Energies are measured from the Γ₈ edge of bulk HgTe. Conductances are in e²/h and resistances in h/e².

| Quantity | Paper | This code |
|---|---|---|
| Band order at Γ, HgTe / CdTe | inverted / normal | E(Γ₆)−E(Γ₈) = −0.30 / +1.61 eV |
| Critical thickness d<sub>c</sub> | 64 Å (text), 62.3 Å (Fig. 2A) | 60.3 Å (exact 8-band); 57.3 (6-band); 67.8 (SOM equations) |
| H1(d) vs published curve | — | within 0.25 meV |
| M at 58 / 70 Å | +9.22 / −6.86 meV | +3.15 / −10.86 meV (König 2008: −10 meV at 70 Å) |
| Edge velocity A<sub>eff</sub> at 70 Å | 3.39 eV Å | 3.33 eV Å |
| σ<sub>xy</sub> per block, lattice Eq. (6) | 0 (M/2B<0), 1 (0<M/2B<2) | exact to 10⁻¹⁶; FHS Chern agrees |
| Winding with B: 58 / 70 Å | 0 / 1 (Δσ = 1) | +0.002 / −0.999 |
| Helical edge states, 58 / 70 Å | none / one pair per edge | none / one pair per edge, gapless |
| G<sub>LR</sub> in gap, 58 / 70 Å | 0 / 2 e²/h | 0.01 (tunnelling, 120 nm) / 2.005 |
| R<sub>LR,LR</sub>, R<sub>LR,12</sub> (ordinary probes) | — / "vanishing" | 1.486 (ideal 3/2) / 0.492 (ideal 1/2) |
| R<sub>LR,12</sub> (weakly coupled probes) | vanishing | 0.025 |
| Z₂ with BIA (0–20 meV), 70 / 58 Å | — | 1 / 0 |

## Errata found in the paper

Each item is checked numerically; details are in Sec. 4 of the [report](report/bhz2006_reproduction.pdf).

1. **Eq. (7).** The prefactor −1/8π² gives σ in units of e²/ħ, not e²/h: a unit skyrmion gives 0.159 = 1/2π, not 1.
2. **SOM Eq. (19).** It writes A k₋ where the Kane basis it is derived from gives k₊, so the block labelling is reversed. A, B, C, D and M are unaffected.
3. **Table S1 units and widths.** Every column is labelled eV (A is in eV Å; B and D are in eV Å²). The text says the table is for 40 and 70 Å, but it lists 58 and 70 Å.
4. **Table S1, D.** D changes sign between 58 and 70 Å. No extraction method reproduces this.
5. **d<sub>c</sub>.** The paper quotes 64 Å in the text, draws the crossing at 62.3 Å in Fig. 2A, and its Table S1 implies 64.9 Å. The exact 8-band value is 60.3 Å.
6. **SOM Eq. (11).** It is not the exact solution of the six-band model: its E1 differs from the exact six-band level by 23–32 meV.
7. **"Vanishing" μ₁−μ₂.** This holds only for non-invasive probes. Ordinary probes give R = h/2e², as Roth *et al.* (2009) later confirmed experimentally.

## Beyond the paper

- **Z₂ with bulk inversion asymmetry.** BIA mixes the two blocks, so a "spin" Chern number no longer exists. The Z₂ index from Wannier-centre flow is still 1 (70 Å) and 0 (58 Å) for BIA up to 20 meV. BIA keeps the edge Kramers crossing, while an in-plane Zeeman field (which breaks time reversal) opens a 2 meV edge gap.
- **Disorder.** The 2e²/h plateau survives scalar disorder up to 120 meV. At 40 meV, time-reversal-odd (magnetic) disorder lowers G, and lowers it further in longer samples (1.96 → 1.86 between 120 and 480 nm). Time-reversal-even block mixing stays at 1.98–2.01 at every length. So time-reversal symmetry, not spin conservation, protects the edge. Only disorder far stronger than the ~7 meV gap (≳ 100 meV) destroys the plateau in both cases.

## Layout

```
bhz2006/              the library (each module explains its role at the top)
  constants.py        hbar^2/2m0 and units (eV, Angstrom)
  materials.py        Novik et al. (2005) parameters, Hg(1-x)Cd(x)Te interpolation
  kane.py             8/6-band Kane model: bulk H(k), QuantumWell (finite differences, Burt-Foreman)
  som_analytic.py     literal SOM Eqs. (9)-(15): analytic E1 and H1 at k = 0
  subbands.py         E1/H1 states, gauge fixing, BHZ parameters (first order, Lowdin, fit), d_c
  lattice.py          BHZ square lattice (paper Eq. 6), ribbons, BIA / Zeeman / disorder terms
  topology.py         skyrmion and meron numbers, literal Eq. (7), FHS Chern, Fu-Kane Z2, Wannier flow
  transport.py        Sancho-Rubio leads, sparse Green's functions, Landauer-Buttiker, Hall bar
  plotting.py         figure style and output folders
scripts/              one script per paper figure/table (commented step by step), plus
  run_all.py          the whole pipeline
  overview_figure.py  the summary figure above
  validate.py         36 checks against the paper -> results/validation_report.md
tests/                pytest suite (45 tests): Kane model limits, symmetries, invariants, transport
results/
  figures/            PDF + PNG
  data/               computed results (CSV), and data/digitized/ = curves digitised from paper Fig. 2A
  validation_report.md
report/               LaTeX source and PDF of the full reproduction report
```

## Conventions

- Basis (Novik 2005): |Γ6,±½⟩, |Γ8,±3/2⟩, |Γ8,±½⟩, |Γ7,±½⟩ (see `kane.BASIS_LABELS`). The BHZ basis is (|E1,+⟩, |H1,+⟩, |E1,−⟩, |H1,−⟩) with |·,−⟩ = Θ|·,+⟩, and the gauge makes A real with the sign used in Table S1.
- The σ<sub>xy</sub> of one block is −N, where N is the skyrmion number of d̂. This matches the sign of the paper's Eq. (7).

## References

**Paper reproduced here**

- B. A. Bernevig, T. L. Hughes, S.-C. Zhang, *Quantum spin Hall effect and topological phase transition in HgTe quantum wells*, Science **314**, 1757 (2006). [doi:10.1126/science.1133734](https://doi.org/10.1126/science.1133734)

**Inputs, experiments and context**

- E. G. Novik *et al.*, Phys. Rev. B **72**, 035321 (2005): band parameters (the SOM's Ref. S1).
- M. König *et al.*, Science **318**, 766 (2007): experimental observation of the QSH effect.
- M. König *et al.*, J. Phys. Soc. Jpn. **77**, 031007 (2008): BHZ parameters and BIA estimate.
- A. Roth *et al.*, Science **325**, 294 (2009): non-local transport in the QSH state.
- C. L. Kane, E. J. Mele, Phys. Rev. Lett. **95**, 146802 (2005): Z₂ topological order.
- X.-L. Qi, Y.-S. Wu, S.-C. Zhang, Phys. Rev. B **74**, 085308 (2006): QWZ model ([reproduced in this repository](../QWZ2006_quantized_spin_hall/)).

**Numerical methods**

- M. G. Burt, J. Phys.: Condens. Matter **4**, 6651 (1992); B. A. Foreman, Phys. Rev. B **56**, R12748 (1997): envelope-function operator ordering.
- T. Fukui, Y. Hatsugai, H. Suzuki, J. Phys. Soc. Jpn. **74**, 1674 (2005): lattice Chern number.
- L. Fu, C. L. Kane, Phys. Rev. B **76**, 045302 (2007): parity criterion for Z₂.
- A. A. Soluyanov, D. Vanderbilt, Phys. Rev. B **83**, 235401 (2011); R. Yu, X.-L. Qi, A. Bernevig, Z. Fang, X. Dai, Phys. Rev. B **84**, 075119 (2011): Z₂ from Wannier-centre flow.
- M. P. López Sancho, J. M. López Sancho, J. Rubio, J. Phys. F **15**, 851 (1985): lead surface Green's functions.
- M. Büttiker, Phys. Rev. Lett. **57**, 1761 (1986): multi-terminal Landauer–Büttiker formula.

If you use this code, please cite the original paper above.
