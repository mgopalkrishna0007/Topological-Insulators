"""
run_all.py - run the full reproduction pipeline of
Qi, Wu & Zhang, Phys. Rev. B 74, 085308 (2006), in order, and report timings.

Pipeline:  algebra checks -> Fig. 1 -> Eq. (8) -> Fig. 2 -> Eq. (19) -> Fig. 3
           -> flux insertion (Eq. 22) -> mirror breaking (Eq. 23)
           -> Fig. 4 / Eq. (24) -> overview figure -> LaTeX tables -> validation.
The last step (validate.py) exits non-zero if any reproduced number disagrees
with the paper, so the whole pipeline fails loudly.

    python scripts/run_all.py            # full accuracy (~15 min on 2 cores)
    QWZ_FAST=1 python scripts/run_all.py # quick smoke run (~4 min)
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "luttinger_checks.py",   # Sec. III algebra, Eqs. (9)-(15), (23)
    "fig1_skyrmion.py",      # Fig. 1
    "eq8_qah_phase.py",      # Eqs. (5), (6), (8), (A2)
    "fig2_qah_edge.py",      # Fig. 2
    "eq19_spin_hall.py",     # Eqs. (16)-(19)
    "fig3_qsh_edge.py",      # Fig. 3
    "flux_insertion.py",     # Eqs. (20)-(22)
    "mirror_breaking.py",    # Eq. (23)
    "fig4_conductance.py",   # Fig. 4, Eq. (24)
    "overview_figure.py",    # 2x2 summary figure used in the README
    "make_report_tables.py", # LaTeX tables/macros from results/data/*.json
    "validate.py",           # compare every number with the paper -> PASS/FAIL
]

if __name__ == "__main__":
    total = time.time()
    for s in SCRIPTS:
        t0 = time.time()
        print(f"\n=== {s} ===", flush=True)
        rc = subprocess.call([sys.executable, os.path.join(HERE, s)])
        if rc != 0:
            sys.exit(f"{s} failed with exit code {rc}")
        print(f"--- {s}: {time.time() - t0:.1f} s", flush=True)
    print(f"\nAll done in {time.time() - total:.1f} s. Figures in results/figures, data in results/data.")
