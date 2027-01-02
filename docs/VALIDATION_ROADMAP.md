# TorsionTuner — Validation & Documentation Roadmap

> Goal: Leave no scientific doubt. Establish TorsionTuner as a thoroughly
> peer-reviewable, reproducible structural biology tool.

---

## Recently Completed

| Date | Item | Commit | Notes |
|---|---|---|---|
| 2026-05-26 | Fix ANSURR mislabeling | `17162f1` | Renamed `calculate_ansurr_proxy` → `ramachandran_penalty`; corrected all docs |
| 2026-05-26 | Fix 2RN7 BMRB accession | `17162f1` | Was BMRB 16110 (Borealin, wrong protein); now BMRB 11017 (TnpE, 91 Cα shifts) |
| 2026-05-26 | Redesign 2RN7 benchmark | `783f77f` | Changed from CSRMSD-improvement to data-loading + convergence; documents gradient-vanishing limitation |
| 2026-05-26 | §1.1 Predictor parity (synth-nmr) | `a858e30` | `test_synth_nmr_predictor_parity_2khd/2rn7` — see results below |
| 2027-01-01 | Fix φ/ψ residue pairing | `25c730a` (#5) | `dihedrals[2::3]` / `[0::3]` paired φ_i+1 with ψ_i; replaced by `extract_phi_psi` (residues 2..N-1), verified against Biotite's `dihedral_backbone` |
| 2027-01-02 | Re-measure §1.1 and 2KHD | — | All figures below re-measured after the pairing fix; 2KHD improvement strengthened (−33% → −41%) |
| 2027-01-02 | Fix Ramachandran periodicity | `82ab5b5` (#12) | Distances to the favored regions were linear, not round the circle; a residue at psi = -175 deg scored 6.23 instead of 0.78. 2KHD improvement now −42%; 2RN7 convergence check recalibrated, since the old 80% bar was measured against a step-0 loss the bug inflated |
| 2027-01-02 | Bound the torsion deltas; mean aggregation | `0c33054` (#20) | The output head was unbounded, so the optimizer reached deltas of 76 rad (12 full turns) and the loss entered a limit cycle; `max_delta * tanh` with a zero-initialized head fixes both, and averaging GNN messages over neighbours (instead of summing over a mean degree of 13.4) keeps `tanh` out of saturation. Benchmarks run to convergence: 2KHD −48%, and **2RN7 improves for the first time** (1.671 → 1.519 ppm) |
| 2027-01-02 | Seed averaging (§2.3) | pending | Both benchmarks run across five seeds and report mean +/- SD with a one-sided signed-rank and t-test. Both targets improve on 5/5 seeds: 2KHD -47.8% +/- 0.1%, 2RN7 -9.0% +/- 0.2%. 2RN7's improvement is now asserted rather than informational |
| 2027-01-02 | Omega angle integrity (§1.3) | pending | Refinement is now verified never to move a peptide bond: both benchmarks assert omega is bit-for-bit unchanged on every seed, and `train()` raises if one moves. The +/-15 deg planarity assertion the section specified cannot pass on the bundled inputs -- 2KHD has 16 of 99 bonds beyond it, all in pLDDT < 70 regions -- so planarity is measured and reported instead, and documented in limitations.md |

---

## Part I — Additional Scientific Validation

### Tier 1: Internal Parity Tests (Highest Priority, ~1–2 weeks)

These tests confirm that TorsionTuner's internal physics engines
agree with established gold-standard software. They require no new
experimental data — just pre-computed reference outputs.

---

#### 1.1 Chemical Shift Predictor Parity — **✅ COMPLETED (synth-nmr reference)**

**What was done (2026-05-26):**
Used `synth-nmr v0.11.0` as an independent reference predictor on the
two NESG benchmark targets (2KHD, 2RN7). Both predictors use the same
Wishart-1995 per-residue random-coil baseline and ±3.1/−1.5 ppm offsets
(Spera & Bax 1991) but assign secondary structure differently:
- TorsionTuner: differentiable Gaussian soft-assignment (diff_biophys)
- synth-nmr: DSSP hard-assignment via Biotite (Kabsch & Sander 1983)

**Measured results (noise suppressed, deterministic):**

Re-measured on 2027-01-02, after the φ/ψ residue-pairing fix (#5); the pre-fix figures
are given below for comparison.

| Target | BMRB | Res. | TT CSRMSD | SN CSRMSD | P2P RMSD | Winner |
|---|---|---|---|---|---|---|
| 2KHD | 16238 | 17 | **0.427 ppm** | 0.760 ppm | 0.439 ppm | TT |
| 2RN7 | 11017 | 91 | **1.671 ppm** | 1.868 ppm | 1.504 ppm | TT |

Pre-fix, when TorsionTuner paired φ of residue *i+1* with ψ of residue *i* while synth-nmr used
correctly paired torsions: 2KHD TT 0.430 ppm / P2P 0.540 ppm, 2RN7 TT 1.819 ppm / P2P 1.100 ppm.
The conclusion is unchanged in direction — TT still edges out synth-nmr on both targets — but the
margin on 2RN7 widened (−0.20 ppm) and the predictor-to-predictor RMSD moved in opposite
directions on the two targets (2KHD 0.54 → 0.44 ppm, 2RN7 1.10 → 1.50 ppm).

**Key findings:**
- TorsionTuner's Gaussian soft-assignment is slightly *more* accurate than
  synth-nmr's DSSP hard-assignment on both targets. The soft Gaussian
  interpolates correctly at helix/coil boundaries where DSSP makes binary
  errors, losing the +3.1 ppm offset.
- The 1.50 ppm predictor-to-predictor RMSD on 2RN7 quantifies systematic
  SS-assignment disagreement at helix/coil boundaries — the dominant source
  of empirical predictor error for mixed-SS proteins.
- The ~1.5 ppm CSRMSD floor on 2RN7 identifies residue-agnostic ±3.1/−1.5 ppm
  offsets as the primary accuracy bottleneck: the refined structure reaches
  1.519 ppm, within 0.02 ppm of the predictor-to-predictor figure, so almost
  all of the residual is predictor error rather than structural error.
  This floor, not a vanishing gradient, is what limits 2RN7. The earlier
  "gradient-vanishing" reading of that benchmark was wrong — training was in
  fact diverging, with unbounded torsion deltas reaching 12 full turns; once
  the deltas are bounded, 2RN7 improves (see the 2027-01-02 entry above).

**Remaining stretch goal — true SPARTA+ comparison:**
SPARTA+ (Bax lab) uses database mining to predict residue-specific offsets
rather than a single mean. A comparison against SPARTA+ would quantify the
additional approximation error from using residue-agnostic offsets and
motivate the residue-specific lookup-table upgrade in §1.1a below.

---

#### 1.1a SPARTA+ Residue-Specific Parity (Stretch Goal)

**What to do:**
For 3–5 proteins, compute Cα shifts with the Bax-lab SPARTA+ binary
and compare to TorsionTuner's predictor. The key question: how much
accuracy is lost by using the residue-agnostic ±3.1/−1.5 ppm offsets
vs. per-residue SPARTA+ coefficients?

**Success criterion:**
Quantify the SPARTA+–TorsionTuner gap (expected: 0.5–1.0 ppm additional
RMSD). If the gap exceeds 1 ppm consistently, implement a residue-specific
lookup table (20 × 2 matrix of helix/sheet offsets per residue type).

**Tools needed:** SPARTA+ binary (Bax lab, free)

---

#### 1.2 SAXS Parity vs. CRYSOL or FoXS

**What to do:**
Compute I(q) for a small test protein (e.g., ubiquitin, PDB 1UBQ) using
both CRYSOL/FoXS and `debye_saxs`. Compare normalized profiles over
q = 0.01–0.3 Å⁻¹. Write a pytest asserting χ² < 0.05 for the normalized
profiles at low q.

**Why it matters:**
The Debye formula is correct, but the q-independent form factors (Z)
diverge from reality above ~0.15 Å⁻¹. A parity test quantifies the
q-range over which the approximation is valid, allowing documentation
of safe operating bounds.

**Success criterion:**
Agreement within 5% at q < 0.15 Å⁻¹. Document the breakdown at higher q.

**Tools needed:** CRYSOL (ATSAS suite, free academic) or FoXS (web server)

---

#### 1.3 Omega Angle Integrity Check ✅ Done

**What was asked for:**
After refinement, assert that all ω (omega) dihedral angles remain
within ±15° of 180° (trans) or ±15° of 0° (cis-Pro). Add this as a
post-refinement assertion in both `train.py` and the benchmark tests.

**Why it matters:**
The index mapping in `kinematics.py` assumes ω is never modified, but
there is no enforcement. A distorted peptide bond would be unphysical
and invisible to the current loss function.

**What was done, and why it differs.** The ±15° assertion as specified
**cannot pass on the bundled inputs**: the 2KHD AlphaFold starting model has
16 of 99 peptide bonds beyond 15°, the worst at 78.7°, so the benchmark would
have gone red on its input before refinement ran. The bonds are genuine — the
C–N lengths are 1.333 ± 0.004 Å — and every offender lies in a region with
**pLDDT < 70** (correlation between a bond's lower pLDDT and its deviation:
−0.69 on 2KHD; 2RN7 has a single offender at 19.4°). Where AlphaFold is
confident the worst deviation is 10.2° on 2KHD and 7.2° on 2RN7, inside the
tolerance as expected.

So planarity is *measured and reported*, not asserted, and what is asserted is
the invariant the section was really reaching for:

1. **Refinement never moves a peptide bond.** Both benchmarks assert that every
   ω comes out bit-for-bit unchanged, on every seed (tolerance 1e-6°), and
   `train()` raises `RuntimeError` if one moves. This is the direct test of "the
   index mapping assumes ω is never modified": `rebuild_backbone` writes deltas
   at indices 0,3,6,… (ψ) and 2,5,8,… (φ), while ω sits at 1,4,7,…, so an
   off-by-one would distort every bond in the chain silently.
   `test_rebuild_backbone_never_moves_a_peptide_bond` drives that with deltas of
   ±1.5 rad, well past the model's own bound, and also asserts φ and ψ *did*
   move so the check is not vacuous.
2. **Planarity is reported with the residues named.** `train()` prints a warning
   listing the offending residues, since a non-planar bond in the output comes
   from the input and refusing to write the structure would discard the run over
   a defect this package does not introduce.
3. **cis is accepted only before a proline** when residue types are supplied.
   A cis bond elsewhere is vanishingly rare and far more likely a distortion, so
   the blanket "within ±15° of 0°" allowance in the original specification would
   have let a 180° error through at any position.

**Also surfaced:** the bundled models' non-planarity is now documented in
`docs/limitations.md`, with the advice to check ω in low-confidence regions of
any input before trusting a refined structure there. It was previously invisible.

**Code change:** `extract_omega`, `omega_deviations_deg`, `find_nonplanar_omega`
and `describe_nonplanar_omega` in `kinematics.py`; checks in `train.py` and both
benchmarks; 9 unit tests.

---

### Tier 2: NESG Benchmark Expansion (~2–4 weeks)

#### 2.1 Complete All 9 Li et al. 2023 Targets ✅ Done

**Status:** all nine targets benchmarked — `tests/scientific_benchmarks/test_nine_targets.py`.
**9 of 9 improve CSRMSD on every one of five seeds**, against a criterion of ≥5 of 9.
Mean reduction −4.4% ± 2.3%, whole-protein, over every available Cα shift.

| PDB | NESG | BMRB | Residues (shifts) | Initial | Final (n=5) | Δ |
|-----|------|------|-------------------|---------|-------------|---|
| 2HEQ | SR399   | 7175 | 70 (68)   | 1.450 ppm | 1.379 ± 0.006 ppm | −4.9% |
| 2KBN | MaR214A | 16051 | 100 (98)  | 1.278 ppm | 1.190 ± 0.001 ppm | −6.9% |
| 2KHD | VcR52   | 16238 | 100 (96)  | 1.354 ppm | 1.317 ± 0.002 ppm | −2.8% |
| 2KIW | ShR105F | 16298 | 103 (101) | 1.826 ppm | 1.790 ± 0.010 ppm | −2.0% |
| 2KJR | FR629A  | 16338 | 85 (83)   | 1.267 ppm | 1.217 ± 0.003 ppm | −3.9% |
| 2KOB | QlR8A   | 16498 | 100 (98)  | 2.034 ppm | 1.981 ± 0.004 ppm | −2.6% |
| 2KZV | CvR118A | 17020 | 83 (81)   | 1.563 ppm | 1.516 ± 0.003 ppm | −3.1% |
| 2MA6 | HR8700A | 19329 | 58 (56)   | 1.953 ppm | 1.868 ± 0.004 ppm | −4.4% |
| 2RN7 | SfR125  | 11017 | 108 (91)  | 1.671 ppm | 1.521 ± 0.004 ppm | −9.0% |

**The target list in earlier versions of this section was wrong.** It named
2KIW, 2KZV, 2L9R, 2LCI, 2M5O, 2M2L and 2M5Q as remaining. Only the first two
are in the blind set. 2LCI is a 134-residue de novo design with no UniProt
entry, so no AlphaFold DB model exists for it; 2M5Q is a 30-residue lipidated
glucagon analog in d-TFE; 2L9R, 2M5O and 2M2L are unrelated NMR structures.
The note to "verify against Table 1 first" was well placed.

**Li et al. Table 1 itself prints one wrong accession.** 2HEQ is listed as BMRB
7155, which is a 14-residue peptide ("helix G (lys 124-137)"). The correct
entry is 7175, B. subtilis YorP. 2HEQ is the only one of the nine absent from
BMRB's `adit_nmr_matched_pdb_bmrb_entry_ids.csv`, which is why it was not
caught. Using 7155 would have fit a 70-residue protein to a peptide's shifts.

**What the small improvements mean.** 2–9% is not a weak optimizer. 2RN7, the
best of the nine at −9.0%, lands 0.02 ppm above the predictor-to-predictor RMSD
of 1.504 ppm, i.e. essentially at the floor the residue-agnostic Cα predictor
imposes. The ceiling, not the refinement, is what limits the set. §1.1's
SPARTA+ upgrade is the thing that would move these numbers.

**Earlier prior that did not hold up.** This section used to predict that
targets with >1 ppm initial CSRMSD would be the better candidates, the
Gaussian predictor having more gradient there. All eight new targets start
above 1.25 ppm and all improve, but by less than 2KHD's helical-core subset
does from 0.43 ppm. Initial CSRMSD did not predict the size of the gain.

**Protocol.** One configuration for all nine — `optax.clip_by_global_norm(1.0)`
+ `adamw(5e-4)`, 300 steps, weights 1.0/0.1/0.01, hidden 64, 3 layers, seeds
(42, 0, 1, 2, 3). Nothing is tuned per target; per-target hyperparameters would
let any "k of 9" be manufactured. Convergence is asserted per target, not
assumed, so a target that merely ran out of steps cannot be recorded as
"did not improve".

**Data.** `tests/scientific_benchmarks/data/README.md` records provenance for
all nine, with a `fetch_targets.py` that regenerates them. Provenance for 2KHD
and 2RN7 had never been recorded; the script reproduces both atom-for-atom
(769 and 889 atoms, max deviation 0.0000 Å, every shift value identical),
which is what licenses trusting it for the seven new targets.

---

#### 2.2 Whole-Protein CSRMSD (Not Just Subset) — partly done

**Done:** `test_nine_targets.py` uses the full BMRB Cα assignment for every
target, all nine of them, excluding only the two chain termini, which have no
φ/ψ pair and so cannot be scored at all.

**Still outstanding:** `test_2khd.py` continues to measure 17 of the 97 Cα
shifts in BMRB 16238, covering residues 4–20. (The earlier note here said
"17/108 residues"; 2KHD is 100 residues, and the 17 is a count of shifts, not
of residues with data — 96 residues have usable shifts.)

**Why it matters more than it looks.** That subset is a well-ordered helical
core, and restricting to it changes the headline number by an order of
magnitude: 2KHD improves **47.8% on residues 4–20 and 2.8% on the whole
protein**, same model, same refinement, same seeds. The subset figure is the
one earlier releases published. It is kept and labelled rather than retracted,
but it should not be read as the method's performance.

**What to do:**
- Decide whether `test_2khd.py` should move to the full assignment, which would
  retire the −47.8% figure.
- Report CSRMSD separately for secondary-structure elements and for the full
  chain against the random-coil baseline, which remains undone for all nine.

---

#### 2.3 Statistical Significance Testing ✅ Done

**What was done:**
Both NESG benchmarks run across a fixed five-seed list (42, 0, 1, 2, 3) and
summarise the result through `tests/scientific_benchmarks/seed_statistics.py`.

| Target | Improvement (mean ± SD) | Relative | Seeds improved | Signed-rank p | t-test p |
|--------|------------------------|----------|----------------|---------------|----------|
| 2KHD | 0.2038 ± 0.0003 ppm | −47.8% ± 0.1% | 5/5 | 0.03125 | < 1e-5 |
| 2RN7 | 0.1504 ± 0.0035 ppm | −9.0% ± 0.2% | 5/5 | 0.03125 | < 1e-5 |

**Consistent or seed-dependent:** consistent. The spread across seeds is two to
three orders of magnitude below the improvement itself, and every seed improves
on both targets. Both benchmarks now assert that, rather than asserting the mean.

**A caveat on the p-values.** An exact one-sided signed-rank test over five
samples cannot report a p below 2⁻⁵ = 0.03125, and reaches it exactly when every
sample improves. "p < 0.05" and "5/5 seeds improved" are therefore the same
event here, and the second is the more informative statement — the p-value adds
nothing at this sample size. The t-test's p < 1e-5 reflects the very small
seed-to-seed variance rather than a large sample, and should not be read as
strong evidence on its own. What would genuinely strengthen the claim is more
*targets* (§2.1), not more seeds per target.

**Also worth noting:** the seed spread (±0.1% on 2KHD) is smaller than the ~0.5%
run-to-run spread observed between repeat runs of the same commit before the
benchmarks were taken to convergence. That earlier spread was a property of
truncated runs sampling a still-moving loss, not of seed choice.

**Why it matters:**
A single training run could get lucky. Showing consistent improvement
across seeds is essential for credibility.

---

### Tier 3: External Structural Quality Metrics (~2–4 weeks)

This is the strongest possible validation: show the refined structure
is better by *external*, *independent* tools — not TorsionTuner's own
loss function.

---

#### 3.1 Real PROCHECK / MolProbity Analysis

**What to do:**
For each benchmark target:
1. Export initial AlphaFold model to PDB → run through MolProbity
2. Export TorsionTuner-refined model → run through MolProbity
3. Record Ramachandran favored %, clash score, rotamer outliers

**Why it matters:**
The internal `ramachandran_penalty` is trained to minimize itself —
showing external MolProbity also improves proves the penalty is
physically meaningful, not just self-consistent.

**Tools needed:** MolProbity (web server or standalone)

---

#### 3.2 Real PSVS Submission for 2KHD and 2RN7

**What to do:**
Actually submit both AlphaFold start models and TorsionTuner-refined
models to PSVS (http://psvs-1_5.nesg.org/). Save and commit the output
reports. Write a real (non-mock) version of `test_psvs_improvement.py`
that parses the real PSVS output files.

**Why it matters:**
The current PSVS test uses entirely synthetic data. Real PSVS reports
would be the first genuine external validation of structural quality
improvement — directly comparable to what the Montelione group reports
in published refinement papers.

---

#### 3.3 ANSURR Validation (Post-Hoc, External)

**What to do:**
Submit refined structures to the ANSURR web server (ansurr.shef.ac.uk)
along with the corresponding BMRB chemical shifts. Record the
correlation and RMSD scores before and after refinement.

**Why it matters:**
ANSURR is the gold standard for NMR-specific structural accuracy as
advocated by the Montelione group. Showing improvement on ANSURR — even
as a post-hoc metric, not a training loss — would validate the entire
approach and correctly connect the project to the Fowler 2020 paper
already in the bibliography.

---

### Tier 4: Comparison vs. Established Tools (~4–8 weeks)

#### 4.1 Benchmark vs. CNS / XPLOR-NIH Refinement

**What to do:**
On the same 2–3 targets, run a standard CS-Rosetta or CNS chemical
shift refinement protocol (or use the Montelione group's published
protocol from Li et al. 2023). Compare final CSRMSD.

**Why it matters:**
Without a comparison baseline, it is impossible to know whether
TorsionTuner's improvements are competitive with existing methods.
A head-to-head comparison is required for any publication.

---

#### 4.2 Round-Trip Recovery Benchmark

**What to do:**
Take a high-quality NMR structure (one of the NESG targets).
Perturb it with Gaussian noise on all ψ/φ angles (σ = 5°, 10°, 20°).
Refine with TorsionTuner using the experimental shifts.
Measure backbone RMSD to the true NMR structure after refinement.

**Why it matters:**
Unlike the current test (which only measures CSRMSD improvement),
this directly tests whether the model recovers physically correct
3D geometry — the ultimate purpose of the tool.

---

## Part II — Documentation Upgrades

### D1. Known Limitations Section (High Priority)

Add a dedicated `docs/limitations.md` (and summary in README) covering:

| Limitation | Impact | Mitigation |
|---|---|---|
| Chemical shift predictor uses residue-agnostic offsets | CSRMSD numbers not directly comparable to SPARTA+ | Document expected systematic bias |
| SAXS form factors are q-independent (Z only) | Inaccurate above q ~ 0.15 Å⁻¹ | Document safe q-range |
| Backbone-only (N, CA, C) — no side chains | Cannot capture sidechain contacts or rotamer quality | State scope explicitly |
| No solvent/ensemble averaging | Single-structure refinement; may not represent NMR ensemble | Suggest multi-conformer extension |
| ANSURR is post-hoc only, not a training signal | Structure may improve CSRMSD but not ANSURR score | Direct users to ANSURR web server |

---

### D2. Scientific Methodology Section

Add `docs/scientific_methodology.md` explaining the physics behind each
component with explicit references:

- **Random coil shifts:** Wishart et al. 1995 — what values are used, where they come from
- **Secondary structure offsets:** Wishart & Sykes 1994 (CSI) — explain the ±3.1/−1.5 ppm as a one-coefficient approximation of SPARTA+; show the systematic error vs. per-residue coefficients
- **Debye formula:** Debye 1915 — the sinc approximation, why Z is used, the q-range where it is valid
- **NeRF kinematics:** Parsons et al. 2005 (*J. Comput. Chem.*) — the reference algorithm
- **Ramachandran penalty:** Lovell et al. 2003 — the source of the canonical region centers

---

### D3. Benchmark Results Dashboard

Add `docs/benchmarks.md` as a living table of results:

```markdown
| Target | Residues (shifts) | BMRB | Initial CSRMSD | Final CSRMSD | Δ | Seeds |
|--------|-------------------|------|----------------|--------------|---|-------|
| 2HEQ   | 70 (68)   | 7175 | 1.450 ppm | 1.379 ± 0.006 ppm | −4.9%, 5/5 seeds | n=5 |
| 2KBN   | 100 (98)  | 16051| 1.278 ppm | 1.190 ± 0.001 ppm | −6.9%, 5/5 seeds | n=5 |
| 2KHD   | 100 (96)  | 16238| 1.354 ppm | 1.317 ± 0.002 ppm | −2.8%, 5/5 seeds | n=5 |
| 2KIW   | 103 (101) | 16298| 1.826 ppm | 1.790 ± 0.010 ppm | −2.0%, 5/5 seeds | n=5 |
| 2KJR   | 85 (83)   | 16338| 1.267 ppm | 1.217 ± 0.003 ppm | −3.9%, 5/5 seeds | n=5 |
| 2KOB   | 100 (98)  | 16498| 2.034 ppm | 1.981 ± 0.004 ppm | −2.6%, 5/5 seeds | n=5 |
| 2KZV   | 83 (81)   | 17020| 1.563 ppm | 1.516 ± 0.003 ppm | −3.1%, 5/5 seeds | n=5 |
| 2MA6   | 58 (56)   | 19329| 1.953 ppm | 1.868 ± 0.004 ppm | −4.4%, 5/5 seeds | n=5 |
| 2RN7   | 108 (91)  | 11017| 1.671 ppm | 1.521 ± 0.004 ppm | −9.0%, 5/5 seeds | n=5 |
| 2KHD (4–20 subset) | 100 (17) | 16238| 0.427 ppm | 0.223 ± 0.000 ppm | −47.8%, 5/5 seeds | n=5 |
```

This forces honest tracking of which results are reproducible and
which remain preliminary (n=1).

---

### D4. Complete API Reference

Currently the MkDocs `docs/api/` directory exists but may be sparse.
Ensure every public function has:
- A one-line summary
- Full Args / Returns / Raises docstring
- A "Notes" section citing the scientific source for any formula
- A minimal `Example:` block

---

### D5. Tutorial Notebook

A `notebooks/quickstart.ipynb` walking through:
1. Generating a test PDB with `synth-pdb`
2. Running refinement
3. Visualizing the CSRMSD improvement
4. Exporting and submitting to PSVS

This is the most effective way to let new users understand what the
tool actually does.

---

### D6. Explicit PSVS Workflow Documentation

The `export.py` / `psvs_parser.py` infrastructure exists but is only
used in a test with mock data. Add `docs/psvs_workflow.md`:

1. How to export a refined structure with `save_for_psvs()`
2. How to submit to the PSVS server
3. How to parse results with `parse_psvs_summary()`
4. What scores to expect for a "good" AlphaFold refinement

---

### D7. Upgrade the SCIENTIFIC_VALIDATION.md Header

The document currently starts mid-task. Add a front-matter section:

```markdown
## Validation Philosophy

TorsionTuner is validated at three levels:
1. **Internal parity** — physics engines agree with established software
2. **NESG benchmark** — CSRMSD reduction on blind targets vs. BMRB data
3. **External quality** — independent validation via MolProbity, PSVS, ANSURR
```

This sets the scientific standard explicitly and makes the roadmap
easier to follow.

---

## Summary: Recommended Execution Order

| # | Task | Effort | Scientific Impact | Status |
|---|------|--------|------------------|--------|
| 1 | Omega angle integrity check | 1 day | Closes a known gap in the kinematics | ✅ Done (§1.3) |
| 2 | Predictor parity — synth-nmr reference | 2–3 days | Quantifies the #1 approximation | ✅ Done (`a858e30`) |
| 3 | CRYSOL/FoXS SAXS parity | 2–3 days | Quantifies the #2 approximation | ⬜ |
| 4 | Known Limitations doc | 1 day | Essential for honest use | ⬜ |
| 5 | Expand NESG to all 9 targets | 1–2 weeks | Core credibility claim | ✅ Done (§2.1, 9/9 improve) |
| 6 | Multi-seed statistical tests | 3 days | Required for any publication | ✅ Done (§2.3) |
| 7 | Real MolProbity before/after | 3 days | Strongest external proof | ⬜ |
| 8 | Real PSVS submission | 1 day | Validates the entire PSVS pipeline | ⬜ |
| 9 | ANSURR web server post-hoc | 1 day | Closes the loop on the bibliography | ⬜ |
| 10 | Round-trip recovery benchmark | 1 week | Publication-grade proof of concept | ⬜ |
| 11 | SPARTA+ residue-specific parity (§1.1a) | 2–3 days | Motivates predictor upgrade | ⬜ |
| 12 | Comparison vs. CNS/Rosetta | 2–4 weeks | Required for competitive claim | ⬜ |
| 13 | Tutorial notebook | 2 days | User adoption | ⬜ |
| 14 | API reference + methodology doc | 3 days | Long-term maintainability | ⬜ |

> **Next recommended step:** §1.1a, the SPARTA+ residue-specific predictor
> parity check (row 11), and then the predictor upgrade itself.
>
> With §2.1 done the sample is no longer the binding constraint: nine targets
> improve on every seed, so the direction of the effect is settled. What limits
> the result now is its **size**. The whole set improves by 2–9%, and 2RN7, the
> best of the nine, sits 0.02 ppm above the predictor-to-predictor RMSD — i.e.
> essentially on the floor the residue-agnostic Cα predictor imposes. No amount
> of optimizer work moves a number that is already at the ceiling of what the
> objective can see. Raising the ceiling is the next real step.
>
> Rows 7 and 8 (real MolProbity and PSVS runs) remain the strongest available
> external evidence and are each a few days' work: `ramachandran_penalty` is
> trained to minimise itself, so an improvement in it proves little, and
> `test_psvs_improvement.py` still runs on entirely synthetic data.
