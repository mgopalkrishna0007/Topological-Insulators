"""
validate.py - numerical validation of the reproduction against the paper
=======================================================================

Paper:  B. A. Bernevig, T. L. Hughes and S.-C. Zhang, "Quantum spin Hall
        effect and topological phase transition in HgTe quantum wells",
        Science 314, 1757 (2006).  doi:10.1126/science.1133734
        arXiv:cond-mat/0611399 (includes the Supporting Online Material, SOM)

What this script does
---------------------
It does NOT recompute anything.  It reads the numbers that the figure scripts
wrote to ``results/data/`` and compares each one with the corresponding claim
of the paper (claims C1-C8 of the report, plus the SOM Table S1 and the
extensions), using an explicit numerical criterion.  The result is

  * printed as a PASS / FAIL table, and
  * written to ``results/validation_report.md`` (linked from the README).

The process exits with status 1 if any check fails:

    python scripts/run_all.py      # produce results/data/*
    python scripts/validate.py     # check them

Two kinds of rows appear:
  * "reproduces"  - the paper's claim is confirmed numerically;
  * "erratum"     - the check confirms a documented *disagreement* with the
                    paper as printed (e.g. the prefactor of Eq. 7), so that a
                    future change of the code that hid the discrepancy would
                    also be flagged.
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "results", "data")
REPORT = os.path.join(ROOT, "results", "validation_report.md")


def path(name):
    return os.path.join(DATA, name)


def table(name):
    """Numeric CSV whose header line starts with '#'."""
    return np.loadtxt(path(name), delimiter=",")


def records(name):
    """CSV with a plain header line -> list of dicts."""
    with open(path(name)) as fh:
        return list(csv.DictReader(fh))


checks = []  # rows: (item, claim, obtained, criterion, ok, kind)


def check(item, claim, obtained, ok, criterion, kind="reproduces"):
    checks.append((item, claim, obtained, criterion, bool(ok), kind))


# ---------------------------------------------------------------------------
# Step 1 - Fig. 1A (claim C1): HgTe has an inverted band order (Γ6 below Γ8),
#          CdTe a normal one.  Read the k = 0 energies of the band with
#          dominant Γ6 / Γ8 character from the computed 8-band bulk bands.
# ---------------------------------------------------------------------------
b = table("fig1_bulk_bands.csv")           # band_pair, k, E, w_G6, w_G8, w_G7
n_per_mat = len(b) // 2
for name, rows in (("HgTe", b[:n_per_mat]), ("CdTe", b[n_per_mat:])):
    k0 = rows[np.abs(rows[:, 1]) < 1e-9]
    e6 = k0[np.argmax(k0[:, 3]), 2]
    e8 = k0[np.argmax(k0[:, 4]), 2]
    inverted = e6 < e8
    want = name == "HgTe"
    check("Fig. 1A", f"{name}: {'inverted' if want else 'normal'} band order",
          f"E(Γ6)−E(Γ8) = {e6 - e8:+.3f} eV", inverted == want,
          "< 0" if want else "> 0")

# ---------------------------------------------------------------------------
# Step 2 - Fig. 2A (claim C2): E1 and H1 cross at a critical thickness d_c.
# ---------------------------------------------------------------------------
lv = table("fig2a_levels_vs_d.csv")         # d, E1_8, H1_8, E1_6, H1_6, E1_SOM, H1_SOM
d = lv[:, 0]
i40, i70 = np.argmin(abs(d - 40)), np.argmin(abs(d - 70))
check("Fig. 1B / 2A", "d = 40 Å is normal (E1 above H1)",
      f"{1e3 * (lv[i40, 1] - lv[i40, 2]):+.1f} meV", lv[i40, 1] > lv[i40, 2], "E1 − H1 > 0")
check("Fig. 1B / 2A", "d = 70 Å is inverted (H1 above E1)",
      f"{1e3 * (lv[i70, 1] - lv[i70, 2]):+.1f} meV", lv[i70, 1] < lv[i70, 2], "E1 − H1 < 0")

dig_h = np.loadtxt(path("digitized/fig2a_H1.csv"), delimiter=",", skiprows=1)
m = (d >= dig_h[0, 0]) & (d <= dig_h[-1, 0])
dev = np.max(np.abs(lv[m, 2] - np.interp(d[m], dig_h[:, 0], dig_h[:, 1])))
check("Fig. 2A", "H1(d) matches the published curve (exact 8-band)",
      f"max dev {1e3 * dev:.2f} meV", dev < 1e-3, "< 1 meV")

dc = {r["method"]: float(r["d_c_A"]) for r in records("critical_thickness.csv")}
v = dc["exact 8-band k.p"]
check("Fig. 2A (C2)", "critical thickness d_c ≈ 64 Å (paper text)", f"{v:.1f} Å",
      abs(v - 64) < 5, "|d_c − 64| < 5 Å")
v = dc["paper Fig. 2A (digitised)"]
check("Fig. 2A", "E1/H1 crossing of the published figure", f"{v:.1f} Å",
      abs(dc["exact 8-band k.p"] - v) < 3, "8-band within 3 Å")
spread = max(dc["paper text"], dc["paper Table S1 (M interpolated)"], v) - min(
    dc["paper text"], dc["paper Table S1 (M interpolated)"], v)
check("d_c erratum", "paper quotes three different d_c (text / Fig. 2A / Table S1)",
      f"spread {spread:.1f} Å", spread > 2, "> 2 Å", kind="erratum")

# ---------------------------------------------------------------------------
# Step 3 - SOM Table S1 (claim C3): BHZ parameters from the Kane model.
#          M, C and A are reproduced; B and D are method-dependent (erratum).
# ---------------------------------------------------------------------------
ts = {(float(r["d_A"]), r["method"]): r for r in records("table_s1_comparison.csv")}
for dd in (58.0, 70.0):
    me, pa = ts[(dd, "first-order (SOM Eq. 16)")], ts[(dd, "paper Table S1")]
    M, Mp = float(me["M_eV"]), float(pa["M_eV"])
    check("Table S1", f"sign of M at {dd:g} Å ({'normal' if Mp > 0 else 'inverted'})",
          f"{1e3 * M:+.2f} meV (paper {1e3 * Mp:+.2f})", np.sign(M) == np.sign(Mp), "same sign")
    C, Cp = float(me["C_eV"]), float(pa["C_eV"])
    check("Table S1", f"C at {dd:g} Å", f"{1e3 * C:.1f} meV (paper {1e3 * Cp:.1f})",
          abs(C - Cp) < 3e-3, "± 3 meV")
    A, Ap = abs(float(me["A_eVA"])), abs(float(pa["A_eVA"]))
    check("Table S1", f"|A| at {dd:g} Å", f"{A:.2f} eV Å (paper {Ap:.2f})",
          abs(A / Ap - 1) < 0.1, "± 10 %")
fit, pa = ts[(70.0, "fit to 8-band (k<0.01/A)")], ts[(70.0, "paper Table S1")]
a1, a2 = float(fit["Aeff_eVA"]), float(pa["Aeff_eVA"])
check("Table S1", "edge velocity A_eff = √(A²−2MB) at 70 Å", f"{a1:.2f} eV Å (paper {a2:.2f})",
      abs(a1 / a2 - 1) < 0.03, "± 3 %")
Ds = [float(ts[(dd, "paper Table S1")]["D_eVA2"]) for dd in (58.0, 70.0)]
check("Table S1 erratum", "D changes sign between 58 and 70 Å in Table S1 (not reproducible)",
      f"{Ds[0]:+.3f}, {Ds[1]:+.3f} eV Å²", np.sign(Ds[0]) != np.sign(Ds[1]), "sign change",
      kind="erratum")

# ---------------------------------------------------------------------------
# Step 4 - Fig. 2C (claim C4): meron texture; with B the winding inside a
#          large disk is integer (0 normal, 1 inverted); without B it is ±1/2.
# ---------------------------------------------------------------------------
mn = table("meron_N_of_K.csv")              # K, N58_B, N58_B0, N70_B, N70_B0
last = mn[-1]
check("Fig. 2C", "Dirac (B = 0) meron: |N| = 1/2 for both widths",
      f"{last[2]:+.3f}, {last[4]:+.3f}",
      abs(abs(last[2]) - 0.5) < 0.01 and abs(abs(last[4]) - 0.5) < 0.01, "± 0.01")
check("Fig. 2C", "with B: N → 0 (58 Å) and |N| → 1 (70 Å)", f"{last[1]:+.3f}, {last[3]:+.3f}",
      abs(last[1]) < 0.01 and abs(abs(last[3]) - 1) < 0.01, "± 0.01")
check("Fig. 2C (C4)", "Δσ_xy = 1 per block across d_c", f"{abs(last[3] - last[1]):.3f}",
      abs(abs(last[3] - last[1]) - 1) < 0.01, "± 0.01")

# ---------------------------------------------------------------------------
# Step 5 - Eq. (6)/(7) lattice model (claims C5, C6): phase diagram versus
#          M/2B, Z2 index, and the literal Eq. (7) prefactor.
# ---------------------------------------------------------------------------
pd = table("phase_diagram.csv")             # r, sigma, Eq7, Z2, gaps
r = pd[:, 0]
far = np.min(np.abs(r[:, None] - np.array([0, 2, 4])[None, :]), axis=1) > 0.1
expect = np.where((r > 0) & (r < 2), 1, np.where((r > 2) & (r < 4), -1, 0))
dev = np.max(np.abs(pd[far, 1] - expect[far]))
check("Eq. (6) (C5)", "σ_xy = 0 (M/2B<0), 1 (0<M/2B<2); −1 for 2<M/2B<4; 0 above",
      f"max dev {dev:.1e}", dev < 1e-6, "< 1e-6")
z2_ok = np.all(pd[far, 3] == np.abs(expect[far]))
check("Eq. (6) (C6)", "Z2 = 1 exactly where σ_xy ≠ 0 (time-reversed blocks)",
      "yes" if z2_ok else "no", z2_ok, "exact")
fhs = records("phase_diagram_fhs.csv")
dev = max(abs(float(x["FHS_Chern_lower_band_upper_block"]) -
              {-0.5: 0, 1.0: 1, 3.0: -1, 4.5: 0}[float(x["M_over_2B"])]) for x in fhs)
check("Eq. (6)", "independent FHS Chern number agrees", f"max dev {dev:.1e}", dev < 1e-6, "< 1e-6")
v = np.max(np.abs(np.abs(pd[far & (expect != 0), 2]) - 1 / (2 * np.pi)))
check("Eq. (7) erratum", "Eq. (7) as printed gives |σ| = 1/2π, not 1 (units e²/ħ)",
      f"max |σ|−1/2π = {v:.1e}", v < 1e-3, "< 1e-3", kind="erratum")

# ---------------------------------------------------------------------------
# Step 6 - helical edge states (claim C6): none in the gap at 58 Å, one
#          Kramers pair per edge crossing the gap at 70 Å.
# ---------------------------------------------------------------------------
e58 = table("edge_states_58.csv")           # kx, E-C, polarisation, w_upper
e70 = table("edge_states_70.csv")
n58 = int(np.sum(np.abs(e58[:, 1]) < 0.005))
check("Edge states", "58 Å: no states inside the gap (|E−C| < 5 meV)", f"{n58} states", n58 == 0, "= 0")
g70 = e70[np.abs(e70[:, 1]) < 0.005]
top = g70[g70[:, 2] > 0.6]
both = top.size and (top[:, 3] > 0.5).any() and (top[:, 3] < 0.5).any()
check("Edge states (C6)", "70 Å: gapless edge states, both blocks on one edge",
      f"{len(g70)} in-gap, min |E−C| {1e3 * np.abs(g70[:, 1]).min():.2f} meV",
      len(g70) > 0 and both and np.abs(g70[:, 1]).min() < 1e-3, "crossing + 2 blocks")

# ---------------------------------------------------------------------------
# Step 7 - Fig. 3B (claim C7): two-terminal conductance in the bulk gap.
# ---------------------------------------------------------------------------
tt = table("fig3_two_terminal.csv")         # E-C, G58, G70
gap = np.abs(tt[:, 0]) < 0.004
v70, v58 = tt[gap, 2], tt[gap, 1]
check("Fig. 3B (C7)", "G_LR = 2e²/h in the gap, inverted 70 Å",
      f"{v70.min():.3f}–{v70.max():.3f}", np.all(np.abs(v70 - 2) < 0.05), "± 0.05")
# The 58 Å device of Fig. 3B is only 120 nm long, so a small evanescent
# tunnelling current (~1e-2 e^2/h) remains in the gap; it must fall off
# exponentially with length (the 240 nm device of the disorder study, W = 0).
check("Fig. 3B (C7)", "G_LR ≈ 0 in the gap, normal 58 Å (L = 120 nm, tunnelling only)",
      f"max {v58.max():.1e}", np.all(v58 < 0.05), "< 0.05")
g240 = table("fig3_disorder.csv")[0, 7]
check("Fig. 3B (C7)", "58 Å, L = 240 nm: tunnelling suppressed exponentially",
      f"{g240:.1e}", g240 < 1e-3 and g240 < v58.min() / 100, "< 1e-3 and ≪ 120 nm value")

# ---------------------------------------------------------------------------
# Step 8 - Fig. 3C (claim C8): six-terminal resistances at E_F = C.
#          Landauer-Büttiker for an ideal helical edge: R_LR,LR = 3h/2e²,
#          R_LR,12 = h/2e² with ordinary probes; ≈ 0 only for weak probes.
# ---------------------------------------------------------------------------
st = table("fig3_six_terminal.csv")
c0 = st[np.argmin(np.abs(st[:, 0]))]
check("Fig. 3C", "two-probe R_LR,LR = 3h/2e² (ordinary probes, ideal edge)",
      f"{c0[1]:.3f} h/e²", abs(c0[1] - 1.5) < 0.03, "± 0.03")
check("C8 qualified", "non-local R_LR,12 = h/2e² with ordinary probes (not 'vanishing')",
      f"{c0[2]:.3f} h/e²", abs(c0[2] - 0.5) < 0.02, "± 0.02", kind="erratum")
check("Fig. 3C (C8)", "R_LR,12 nearly vanishes with weakly coupled probes",
      f"{c0[5]:.3f} h/e²", abs(c0[5]) < 0.05, "< 0.05")

# ---------------------------------------------------------------------------
# Step 9 - robustness (beyond the paper): disorder and bulk inversion
#          asymmetry (BIA).  TR-even disorder keeps 2e²/h; Z2 is unchanged
#          by BIA; a TR-odd Zeeman term gaps the edge.
# ---------------------------------------------------------------------------
dis = table("fig3_disorder.csv")            # W, Gs, e, Gb, e, Gm, e, G58, e
v = np.max(np.abs(dis[:, 1] - 2))
check("Extension", "2e²/h plateau survives scalar disorder up to W = 120 meV",
      f"max dev {v:.3f}", v < 0.02, "< 0.02")
v = np.max(dis[:, 7])
check("Extension", "58 Å stays insulating under the same disorder", f"max {v:.3f}", v < 0.05, "< 0.05")
z2 = records("z2_vs_bia.csv")
ok = all(int(x["Z2"]) == (1 if float(x["d_A"]) == 70.0 else 0) for x in z2)
check("Extension", "Z2 (Wannier flow) = 1 (70 Å), 0 (58 Å) for BIA 0–20 meV",
      ", ".join(f"{float(x['d_A']):g}Å/{1e3 * float(x['BIA_eV']):g}meV→{x['Z2']}" for x in z2[:2]) + ", …",
      ok, "all 8 cases")
eg = {row[0][:3]: float(row[1]) for row in csv.reader(open(path("edge_gap_bia_zeeman.csv"))) if row[0][:3] in ("BIA", "in-")}
check("Extension", "BIA (TR-even) keeps the edge Kramers crossing", f"gap {eg['BIA']:.4f} meV",
      eg["BIA"] < 0.01, "< 0.01 meV")
check("Extension", "in-plane Zeeman (TR-odd) opens an edge gap", f"gap {eg['in-']:.2f} meV",
      eg["in-"] > 1.0, "> 1 meV")

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
npass = sum(c[4] for c in checks)
lines = ["# Validation report", "",
         "Reproduction of Bernevig, Hughes & Zhang, *Science* **314**, 1757 (2006).",
         "Generated by `scripts/validate.py` from `results/data/`.", "",
         f"**{npass} / {len(checks)} checks passed.**", "",
         "Rows marked *erratum* confirm a documented disagreement with the paper as printed "
         "(see the README and Sec. 4 of the report).", "",
         "| # | paper item | claim | this code | criterion | type | status |",
         "|---|---|---|---|---|---|---|"]
for i, (item, claim, obt, crit, ok, kind) in enumerate(checks, 1):
    lines.append(f"| {i} | {item} | {claim} | `{obt}` | {crit} | {kind} | "
                 f"{'✅ PASS' if ok else '❌ FAIL'} |")
with open(REPORT, "w") as f:
    f.write("\n".join(lines) + "\n")

w = max(len(c[1]) for c in checks)
for item, claim, obt, crit, ok, kind in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {item:<18} {claim:<{w}}  {obt}")
print(f"\n{npass}/{len(checks)} checks passed  ->  {os.path.relpath(REPORT, ROOT)}")
sys.exit(0 if npass == len(checks) else 1)
