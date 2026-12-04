#!/usr/bin/env python3
"""run_all.py - regenerate every figure and data file of the reproduction of
Bernevig, Hughes & Zhang, Science 314, 1757 (2006), in order, with timings.

Pipeline: Fig. 1 -> Fig. 2A / d_c -> E1 diagnostics -> Table S1 -> Fig. 2B and
SOM Fig. 1 -> Fig. 2C and phase diagram -> edge states -> Fig. 3 transport ->
Z2 with BIA -> overview figure -> validation.  The last step (validate.py)
exits non-zero if any reproduced number disagrees with the paper, which stops
the pipeline with an error.

    python scripts/run_all.py            # full resolution (~25 min on 2 cores)
    python scripts/run_all.py --fast     # coarser transport grids (~14 min)
    python scripts/run_all.py --only fig1_bulk_bands fig2a_levels_vs_d

Each script writes results/figures/<name>.{pdf,png} and results/data/<name>*.csv.
"""
import subprocess
import sys
import time
import os

SCRIPTS = [
    "fig1_bulk_bands",          # paper Fig. 1
    "fig2a_levels_vs_d",        # paper Fig. 2A, critical thickness
    "scan_e1_variants",         # diagnostic: which variant matches the published E1
    "table_s1_params",          # SOM Table S1 + parameter sweep
    "fig2b_figS1_dispersion",   # paper Fig. 2B, SOM Fig. 1
    "fig2c_topology",           # paper Fig. 2C, meron, lattice phase diagram
    "fig_edge_states",          # helical edge states (paper text)
    "fig3_transport",           # paper Fig. 3 (Landauer-Buttiker)
    "fig_z2_bia",               # extension: Z2 with bulk inversion asymmetry
    "overview_figure",          # 2x2 summary figure used in the README
    "validate",                 # compare every result with the paper -> PASS/FAIL
]


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project root
    args = sys.argv[1:]
    only = args[args.index("--only") + 1:] if "--only" in args else None
    t0 = time.time()
    for name in SCRIPTS:
        if only and name not in only:
            continue
        cmd = [sys.executable, os.path.join(here, "scripts", f"{name}.py")]
        if name == "fig3_transport":
            if "--fast" in args:
                cmd.append("--fast")
            cmd.append("--recompute")
        t = time.time()
        print(f"=== {name}", flush=True)
        subprocess.run(cmd, check=True, cwd=here)
        print(f"    ({time.time() - t:.0f} s)", flush=True)
    print(f"all done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
