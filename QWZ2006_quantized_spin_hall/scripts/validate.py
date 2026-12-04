"""
validate.py - numerical validation of the reproduction against the paper
=======================================================================

Paper:  X.-L. Qi, Y.-S. Wu and S.-C. Zhang, "Topological quantization of the
        spin Hall effect in two-dimensional paramagnetic semiconductors",
        Phys. Rev. B 74, 085308 (2006).  doi:10.1103/PhysRevB.74.085308

What this script does
---------------------
It does NOT recompute anything.  It reads the raw numbers that the figure
scripts wrote to ``results/data/*.json`` and compares each one with the claim
made in the paper, using an explicit numerical tolerance.  The result is

  * printed as a PASS / FAIL table, and
  * written to ``results/validation_report.md`` (linked from the README).

The process exits with status 1 if any check fails, so it can be used in CI:

    python scripts/run_all.py      # produce results/data/*.json
    python scripts/validate.py     # check them

Each check is one line:  (paper item, claim, value obtained, tolerance, pass?).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "results", "data")
REPORT = os.path.join(ROOT, "results", "validation_report.md")


def load(name):
    with open(os.path.join(DATA, name + ".json")) as f:
        return json.load(f)


checks = []  # rows: (item, claim, obtained, criterion, ok)


def check(item, claim, obtained, ok, criterion):
    checks.append((item, claim, obtained, criterion, bool(ok)))


# ---------------------------------------------------------------------------
# Step 1 - J = 3/2 algebra (Sec. III, Eqs. 9-15, 23): exact identities.
#          Everything should hold to machine precision (< 1e-12).
# ---------------------------------------------------------------------------
L = load("luttinger_checks")
TOL_ALG = 1e-12
for key, item, claim in [
    ("clifford_max_violation", "Sec. III", "{Γᵃ,Γᵇ} = 2δₐᵦ (Clifford algebra)"),
    ("max|H_Gamma - H_Luttinger(minus sign)|", "Eq. (10)", "εI + V dₐΓᵃ = Luttinger H (−(S·k)² sign)"),
    ("max|eig - Eq.(11)|", "Eq. (11)", "eigenvalues (γ₁ ± 2γ₂)k²/2m, doubly degenerate"),
    ("max|[G12, G_alpha]|, alpha=3,4,5", "Eq. (13)", "[Γ¹², Γ^α] = 0, α = 3,4,5"),
    ("|[G12, H_2D(k)]| (random k)", "Eq. (13)", "[Γ¹², H₂D] = 0 (pseudospin conserved)"),
    ("Eq14_G12", "Eq. (14)", "U†Γ¹²U = diag(I, −I)"),
    ("Eq14_Galpha", "Eq. (14)", "U†Γ^αU = diag(σ, −σ)"),
    ("max offdiag block of H_2D in Eq.(15) basis", "Eq. (15)", "H block-diagonal in Γ¹² basis"),
    ("max|Sz + G12/2 + G34|", "Sec. III", "S_z = −Γ¹²/2 − Γ³⁴"),
    ("max|{G12, G_a}|, a=1,2 (Eq. 23)", "Eq. (23)", "{Γ¹², Γ^{1,2}} = 0 (mirror term mixes sectors)"),
    ("TR of H_2D: max|Theta H(k) Theta^-1 - H(-k)|", "Sec. III", "lattice model is time-reversal invariant"),
]:
    v = L[key]
    check(item, claim, f"{v:.1e}", v < TOL_ALG, f"< {TOL_ALG:g}")
v = L["max|eig(H with + sign as printed in Eq.9) - Eq.(11)|"]
check("Eq. (9) erratum", "printed '+(S·k)²' does NOT give Eq. (11)", f"{v:.2f}", v > 1.0, "> 1 (fails)")

# ---------------------------------------------------------------------------
# Step 2 - Fig. 1: skyrmion number of d̂(k) at c = 1, e_s = 3.7 is n = 1.
# ---------------------------------------------------------------------------
F1 = load("fig1_skyrmion")
for key, how in [("n_eq6_quadrature_N300", "Eq. (6) quadrature"),
                 ("n_berg_luscher_N64", "lattice (Berg–Lüscher)")]:
    v = F1[key]
    check("Fig. 1", f"n = 1 ({how})", f"{v:.10f}", abs(v - 1) < 1e-8, "|n−1| < 1e-8")

# ---------------------------------------------------------------------------
# Step 3 - Eq. (8): 2πσ_xy = +1 (0<e_s<2), −1 (2<e_s<4), 0 otherwise,
#          by four independent methods.
# ---------------------------------------------------------------------------
E8 = load("eq8_qah_phase")
dev = {k: max(abs(r[k] - r["eq8"]) for r in E8["table"])
       for k in ("kubo", "eq6", "minus_n_lattice", "minus_C_fhs")}
names = {"kubo": "Kubo formula (A2)", "eq6": "skyrmion integral Eq. (6)",
         "minus_n_lattice": "lattice skyrmion number", "minus_C_fhs": "FHS Chern number"}
for k, d in dev.items():
    check("Eq. (8)", f"2πσ_xy quantised — {names[k]}, 13 values of e_s",
          f"max dev {d:.1e}", d < 1e-8, "< 1e-8")

# ---------------------------------------------------------------------------
# Step 4 - Fig. 2: QAH ribbon, μ = −4.1t.  One chiral state per edge at
#          k_y ≈ ±0.16π, right edge v_y > 0, left edge v_y < 0;
#          boundary-site density ≈ 0.94.
# ---------------------------------------------------------------------------
F2 = load("fig2_qah_edge")
cr = F2["fermi_crossings_Lx50"]
check("Fig. 2(a)", "exactly one Fermi-level state per edge", f"{len(cr)} states", len(cr) == 2, "= 2")
kys = sorted(abs(c["ky"]) / np.pi for c in cr)
check("Fig. 2(a)", "edge momenta k_y = ±0.16π", f"±{kys[0]:.4f}π",
      all(abs(k - 0.16) < 0.01 for k in kys), "|k/π − 0.16| < 0.01")
chir = all((c["vy"] > 0) == (c["edge"] == "R") for c in cr)
check("Fig. 2(a)", "right edge v_y > 0, left edge v_y < 0", "yes" if chir else "no", chir, "sign")
dens = max(max(v["density"][0], v["density"][-1]) for v in F2["edge_densities_Lx20"].values())
check("Fig. 2(b)", "|φ|² on boundary site ≈ 0.94", f"{dens:.3f}", abs(dens - 0.94) < 0.01, "± 0.01")

# ---------------------------------------------------------------------------
# Step 5 - Eq. (19): |σ^Γ_xy| = 2/π for 0 < e_s < 4, zero outside;
#          charge Hall conductivity vanishes (time reversal).
# ---------------------------------------------------------------------------
E19 = load("eq19_spin_hall")
for r in E19["table"]:
    target = 2.0 if 0 < r["es"] < 4 else 0.0
    v = abs(r["pi_sigmaG_kubo"])
    check("Eq. (19)", f"|πσ^Γ_xy| = {target:.0f} at e_s = {r['es']}", f"{v:.8f}",
          abs(v - target) < 1e-6, "± 1e-6")
dmax = max(abs(r["two_pi_sigma_charge"]) for r in E19["table"])
check("Eq. (16)", "charge σ_xy = 0 (time reversal)", f"{dmax:.1e}", dmax < 1e-10, "< 1e-10")
cpm = all(abs(r["C_plus"] + r["C_minus"]) < 1e-8 for r in E19["table"])
check("Eq. (15)", "C₊ = −C₋ (two time-reversed QAH copies)", "yes" if cpm else "no", cpm, "< 1e-8")
v = E19["indirect_gap_es0.5_V0.25_caption_literal"]
check("Fig. 3 caption erratum", "'t/V = 4' as printed gives a metal", f"gap {v:.2f} t", v < 0, "< 0")
v = E19["indirect_gap_es0.5_V4"]
check("Fig. 3", "V/t = 4 gives an insulator", f"gap {v:.2f} t", v > 0, "> 0")

# ---------------------------------------------------------------------------
# Step 6 - Fig. 3: four edge states per boundary; spectral flow of Eq. (22).
# ---------------------------------------------------------------------------
F3 = load("fig3_qsh_edge")
cr = F3["fermi_crossings"]
nL = sum(c["edge"] == "L" for c in cr)
nR = sum(c["edge"] == "R" for c in cr)
check("Fig. 3", "4 edge states on each boundary", f"L={nL}, R={nR}", nL == 4 and nR == 4, "= 4")
flow = F3["spectral_flow_per_edge_and_G12"]
ok = flow == {"L,+1": 2, "L,-1": -2, "R,+1": -2, "R,-1": 2}
check("Eq. (22)", "spectral flow: left gains n=2 (Γ¹²=+1), loses 2 (Γ¹²=−1)", str(flow), ok, "exact")

# ---------------------------------------------------------------------------
# Step 7 - Eqs. (20)-(22): real-time flux insertion.
# ---------------------------------------------------------------------------
FI = load("flux_insertion")
v = FI["QAH"]["dN_left"]
check("Laughlin", "QAH: one electron pumped per flux quantum", f"{v:+.6f}", abs(abs(v) - 1) < 5e-3, "± 5e-3")
d = FI["QSH"]["deltas"]
check("Eq. (22)", "QSH: ΔΓ¹²_L = +2n = +4", f"{d['G12']['L']:+.6f}", abs(d["G12"]["L"] - 4) < 0.02, "± 0.02")
check("Eq. (22)", "QSH: ΔΓ¹²_R = −4", f"{d['G12']['R']:+.6f}", abs(d["G12"]["R"] + 4) < 0.02, "± 0.02")
check("Eq. (22)", "QSH: no net charge pumped", f"{d['n']['L']:+.1e}", abs(d["n"]["L"]) < 1e-6, "< 1e-6")
fs = FI.get("QSH_finite_size_T50") or []
if fs:
    big = max(fs, key=lambda r: r["Lx"] * r["Ly"])
    check("Eq. (22)", f"ΔΓ¹²_L → 4 on largest cylinder ({big['Lx']}×{big['Ly']})",
          f"{big['dG12_L']:+.6f}", abs(big["dG12_L"] - 4) < 1e-3, "± 1e-3")

# ---------------------------------------------------------------------------
# Step 8 - Eq. (23): mirror breaking opens an edge gap E_edge ∝ cV.
# ---------------------------------------------------------------------------
MB = load("mirror_breaking")
g = MB["edge_gap_c"]
check("Eq. (23)", "no edge gap at c = 0", f"{g[0]:.3f} t", g[0] < 0.05, "< 0.05 t")
s = MB["slope_Eedge_over_cV"]
check("Eq. (23)", "E_edge ∝ cV (linear, O(1) slope)", f"E_edge ≈ {s:.3f} cV", 1.0 < s < 3.0, "slope in (1,3)")

# ---------------------------------------------------------------------------
# Step 9 - Fig. 4 / Eq. (24): residual ballistic conductance 4e²/h.
# ---------------------------------------------------------------------------
F4 = load("fig4_conductance")
v = F4["G_in_gap_4e2h"]
check("Eq. (24)", "G in bulk gap = 4e²/h", f"{4 * v:.0f} e²/h", v == 1.0, "exact")
dev = float(np.max(np.abs(np.array(F4["G_rgf_4e2h"]) - np.array(F4["G_modecount_at_rgf_4e2h"]))))
check("Fig. 4", "RGF transmission = mode count (clean)", f"{dev:.1e}", dev < 1e-6, "< 1e-6")
pot = np.array(F4["disorder"]["potential"])
W = np.array(F4["disorder"]["W"])
m = W <= 4
dev = float(np.max(np.abs(pot[m, 0] - 4.0)))
check("Fig. 4 (robustness)", "4e²/h survives Γ¹²-conserving disorder W ≤ 4t", f"max dev {dev:.1e}", dev < 1e-2, "< 1e-2")

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
npass = sum(c[4] for c in checks)
lines = ["# Validation report", "",
         "Reproduction of Qi, Wu & Zhang, *Phys. Rev. B* **74**, 085308 (2006).",
         "Generated by `scripts/validate.py` from `results/data/*.json`.", "",
         f"**{npass} / {len(checks)} checks passed.**", "",
         "| # | paper item | claim | this code | criterion | status |",
         "|---|---|---|---|---|---|"]
for i, (item, claim, obt, crit, ok) in enumerate(checks, 1):
    lines.append(f"| {i} | {item} | {claim} | `{obt}` | {crit} | {'✅ PASS' if ok else '❌ FAIL'} |")
with open(REPORT, "w") as f:
    f.write("\n".join(lines) + "\n")

w = max(len(c[1]) for c in checks)
for item, claim, obt, crit, ok in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {item:<22} {claim:<{w}}  {obt}")
print(f"\n{npass}/{len(checks)} checks passed  ->  {os.path.relpath(REPORT, ROOT)}")
sys.exit(0 if npass == len(checks) else 1)
