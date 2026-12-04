# Topological Insulators: paper reproductions

Numerical reproductions of key papers on topological insulators. Each paper has its own self-contained folder, with its code, tests, figures, validation report and write-up.

| Folder | Paper | Status |
|---|---|---|
| [`QWZ2006_quantized_spin_hall/`](QWZ2006_quantized_spin_hall/) | X.-L. Qi, Y.-S. Wu, S.-C. Zhang, *Topological quantization of the spin Hall effect in two-dimensional paramagnetic semiconductors*, [Phys. Rev. B **74**, 085308 (2006)](https://doi.org/10.1103/PhysRevB.74.085308) | ✅ complete: all figures reproduced, 45/45 checks pass |

<p align="center"><img src="QWZ2006_quantized_spin_hall/results/figures/overview.png" width="720"></p>

To get started, open a folder and follow its README:

```bash
cd QWZ2006_quantized_spin_hall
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
