# TorsionTuner

The **TorsionTuner** is a specialized machine learning tool designed to bridge the gap between "idealized" static protein structures (like those from AlphaFold) and "dynamic" solution-state experimental data (SAXS/NMR).

By utilizing a JAX-based Graph Neural Network (GNN) and a differentiable kinematics layer, the model applies subtle adjustments to the backbone dihedral angles ($\phi/\psi$) to minimize the discrepancy between the predicted structure and real experimental observables.

---

## 🔬 Key Features

*   **Torsional Prediction Strategy**: Predicts $\Delta\phi/\Delta\psi$ to maintain chemical constraints.
*   **Differentiable Kinematics**: Natural Extension Reference Frame (NeRF) implemented in JAX.
*   **Multi-Objective Loss**: Integrates SAXS, NMR, and Ramachandran geometry regularization.
*   **GNN-Based**: Captures spatial and sequential relationships via an Equinox-based GNN.

---

## 🧪 Scientific Validation

TorsionTuner is validated at three levels:

1. **Internal parity** — physics engines (CS predictor, Debye SAXS) verified against independent implementations
2. **NESG benchmark** — Cα CSRMSD reduction on NESG targets using authentic BMRB experimental shifts
3. **External quality** — structural quality tracked via MolProbity, PSVS, and ANSURR (planned)

**Current benchmark results²:**

All nine blind NMR targets of Li et al. 2023, whole-protein, every Cα shift the
BMRB entry holds. One protocol for all nine — same optimizer, learning rate,
300 steps, loss weights, architecture and five seeds — so no target is tuned:

| Target | NESG | BMRB | Residues (shifts) | Initial CSRMSD | Final CSRMSD (mean ± SD, n=5) | Δ |
|--------|------|------|-------------------|----------------|-------------------------------|---|
| 2HEQ | SR399   | 7175³ | 70 (68)   | 1.450 ppm | 1.379 ± 0.006 ppm | −4.9% |
| 2KBN | MaR214A | 16051 | 100 (98)  | 1.278 ppm | 1.190 ± 0.001 ppm | −6.9% |
| 2KHD | VcR52   | 16238 | 100 (96)  | 1.354 ppm | 1.317 ± 0.002 ppm | −2.8% |
| 2KIW | ShR105F | 16298 | 103 (101) | 1.826 ppm | 1.790 ± 0.010 ppm | −2.0% |
| 2KJR | FR629A  | 16338 | 85 (83)   | 1.267 ppm | 1.217 ± 0.003 ppm | −3.9% |
| 2KOB | QlR8A   | 16498 | 100 (98)  | 2.034 ppm | 1.981 ± 0.004 ppm | −2.6% |
| 2KZV | CvR118A | 17020 | 83 (81)   | 1.563 ppm | 1.516 ± 0.003 ppm | −3.1% |
| 2MA6 | HR8700A | 19329 | 58 (56)   | 1.953 ppm | 1.868 ± 0.004 ppm | −4.4% |
| 2RN7 | SfR125  | 11017 | 108 (91)  | 1.671 ppm | 1.521 ± 0.004 ppm | −9.0%¹ |

**9 of 9 targets improve, on every one of five seeds.** Mean reduction
−4.4% ± 2.3%. The roadmap's §2.1 criterion was ≥5 of 9.

These are whole-protein figures over every available Cα shift, which is a
stricter test than a subset of well-ordered residues. The shift count in
brackets is every Cα shift in the BMRB entry bar those at the two chain
termini, which have no φ/ψ pair and cannot be scored. Per-target data
provenance is in `tests/scientific_benchmarks/data/README.md`.

**The separate 2KHD helical-core benchmark**, which `test_2khd.py` measures and
which earlier versions of this page reported as the headline result:

| Target | BMRB | Residues (with shifts) | Initial CSRMSD | Final CSRMSD (mean ± SD, n=5) | Δ |
|--------|------|------------------------|----------------|-------------------------------|---|
| 2KHD, residues 4–20 | 16238 | 100 (17) | 0.427 ppm | 0.223 ± 0.000 ppm | −47.8% ± 0.1%⁴ |

> ¹ 2RN7's −9.0% is the largest of the nine, and it is close to the ceiling rather than a
> weak result: its CSRMSD is bounded below by the residue-agnostic CS predictor floor, and
> the refined figure sits about 0.02 ppm above the predictor-to-predictor RMSD of 1.504 ppm.
> Nearly all of the residual is predictor error rather than structural error. This is the
> likely reason the whole set improves by only a few percent — a residue-specific predictor
> (SPARTA+, §1.1) is what would raise the ceiling, not more optimizer steps.

> ³ Li et al. 2023 Table 1 prints BMRB **7155** for 2HEQ. That entry is a different
> molecule — a 14-residue peptide, "helix G (lys 124-137)". The correct accession is
> **7175** (B. subtilis YorP). 2HEQ is the one target of the nine missing from BMRB's
> own matched PDB/BMRB id mapping, which is how the error went unnoticed.

> ⁴ **−47.8% and −2.8% are the same protein and the same refinement**, measured against
> different data. The −47.8% figure uses 17 of the 97 Cα shifts in BMRB 16238, covering
> residues 4–20 — a well-ordered helical core, which flatters the result. The other 80
> shifts were always in the deposition and are now used. On the whole protein 2KHD
> improves by 2.8%, in line with the other eight targets. The subset figure is kept
> because it is what `test_2khd.py` has always measured and what earlier releases
> published, not because it is the better measure of the method. See VALIDATION_ROADMAP §2.2.

> ² Averaged over five seeds (42, 0, 1, 2, 3 — see `tests/scientific_benchmarks/seed_statistics.py`),
> 200 steps for 2KHD's subset benchmark and 300 for the nine-target run, each
> run to a step-to-step change below 1e-3. **Both
> targets improve on every seed**, which at n=5 is the strongest result an exact one-sided
> signed-rank test can give (p = 0.03125, its floor); the one-sided t-test gives p < 1e-5 for
> both. The spread across seeds is smaller than the ~0.5% run-to-run spread seen before these
> runs were taken to convergence, which is what a converged optimum should look like.
> Measured 2027-01-02 on Python 3.12 / NumPy 2.3.5 / JAX 0.12.2. Earlier published figures
> (2KHD 0.430 → 0.287 ppm, −33%, before the φ/ψ pairing fix; 0.248 ppm before the torsion
> deltas were bounded; 2RN7 2.404 ppm, i.e. worse than its baseline) are superseded.

For the full validation plan, benchmark methodology, and status of each item see
**[docs/VALIDATION_ROADMAP.md](VALIDATION_ROADMAP.md)**.

---

## 📖 Key References
*   **NeRF Kinematics:** Parsons, J., et al. (2005). *J. Comput. Chem.*, 26(10), 1063–1068.
*   **Chemical Shift Index (CSI):** Wishart, D. S., & Sykes, B. D. (1994). *J. Biomol. NMR*, 4(2), 171–180.
*   **Ramachandran Statistics:** Lovell, S. C., et al. (2003). *Proteins*, 50(3), 437–450.
*   **RPF Scores:** Huang, Y. J., et al. (2005). *J. Am. Chem. Soc.*, 127(5), 1665–1674.
*   **Rosetta Refinement:** Mao, B., et al. (2014). *J. Am. Chem. Soc.*, 136(5), 1893–1906.
*   **AlphaFold-NMR Assessment:** Li, E. H., et al. (2023). *J. Magn. Reson.*, 352, 107481.
*   **Debye Formula for SAXS:** Debye, P. (1915). *Annalen der Physik*, 351(6), 809-876.
