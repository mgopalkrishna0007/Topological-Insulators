# Topological Insulators: paper reproductions

Numerical reproductions of key papers on topological insulators. Each paper has its own self-contained folder, with its code, tests, figures, validation report and write-up.

| Folder | Paper | Status |
|---|---|---|
| [`QWZ2006_quantized_spin_hall/`](QWZ2006_quantized_spin_hall/) | X.-L. Qi, Y.-S. Wu, S.-C. Zhang, *Topological quantization of the spin Hall effect in two-dimensional paramagnetic semiconductors*, [Phys. Rev. B **74**, 085308 (2006)](https://doi.org/10.1103/PhysRevB.74.085308) | ✅ complete: all figures reproduced, 45/45 checks pass |
| [`BHZ2006_HgTe_quantum_spin_hall/`](BHZ2006_HgTe_quantum_spin_hall/) | B. A. Bernevig, T. L. Hughes, S.-C. Zhang, *Quantum spin Hall effect and topological phase transition in HgTe quantum wells*, [Science **314**, 1757 (2006)](https://doi.org/10.1126/science.1133734) | ✅ complete: all figures and SOM Table S1 reproduced, 36/36 checks pass |

The two papers form a natural pair. QWZ introduced the two-band lattice model of the quantum anomalous Hall effect and its time-reversed doubling into a spin Hall insulator. BHZ showed that HgTe quantum wells realize this physics (each BHZ block is a QWZ-type model), and predicted the quantum spin Hall phase observed by König *et al.* (2007).

| QWZ 2006 | BHZ 2006 |
|:---:|:---:|
| <img src="QWZ2006_quantized_spin_hall/results/figures/overview.png" width="400"> | <img src="BHZ2006_HgTe_quantum_spin_hall/results/figures/overview.png" width="400"> |

Each folder contains:

- `README.md`: the paper, a map from paper to code, headline numbers, errata and references
- `<package>/`: the library
- `scripts/`: one commented script per result, `run_all.py`, `validate.py` and `overview_figure.py`
- `tests/`: the pytest suite
- `results/`: figures, raw data and `validation_report.md`
- `report/`: the LaTeX source and PDF of the reproduction report

To get started, open a folder and follow its README:

```bash
cd QWZ2006_quantized_spin_hall      # or BHZ2006_HgTe_quantum_spin_hall
```

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q tests
```

```bash
python scripts/run_all.py
```
