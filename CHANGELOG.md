# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **All nine Li et al. 2023 blind NMR targets are benchmarked** (VALIDATION_ROADMAP section 2.1),
  adding 2HEQ, 2KBN, 2KIW, 2KJR, 2KOB, 2KZV and 2MA6 to the two already present.
  `test_nine_targets.py` runs one protocol over all of them -- same optimizer, learning rate,
  300 steps, loss weights, architecture and five seeds, nothing tuned per target, since
  per-target hyperparameters would let any "k of 9" be manufactured. **CSRMSD improves on 9 of
  9 targets on every one of five seeds**, against a criterion of 5 of 9; mean reduction
  -4.4% +/- 2.3%, whole-protein, over every available Ca shift. Convergence is asserted per
  target so a target that merely ran out of steps cannot be recorded as not improving.
- **Data provenance, which did not exist.** `tests/scientific_benchmarks/data/README.md` and a
  committed `fetch_targets.py` that regenerates all nine targets from AlphaFold DB and BMRB.
  Neither bundled target had recorded where it came from. The script reproduces both
  atom-for-atom -- all 769 atoms of 2KHD and all 889 of 2RN7, maximum coordinate deviation
  0.0000 A, every shift value identical -- which is what licenses trusting it for the seven new
  targets. The two original directories are kept as they were rather than regenerated.
  AlphaFold DB no longer serves v4; v6 coordinates are byte-identical for all nine, so no figure
  changes because of the version.

### Changed
- **2KHD is scored against the full BMRB 16238 assignment** (VALIDATION_ROADMAP section 2.2).
  The benchmark used 17 of the 97 Ca shifts, covering residues 4-20 -- a well-ordered helical
  core -- and reported a 47.8% CSRMSD reduction. On the whole protein the same model, refinement
  and seeds give **1.354 -> 1.320 ppm, -2.5%**, in line with the other eight blind targets. The
  47.8% figure is retired rather than reported alongside: there is no question the subset answers
  better. The improvement bar drops from 20% to 1%, set low enough not to fail on seed-to-seed
  variation and deliberately not fitted just under the observation, and convergence is now
  asserted rather than inherited from the subset's step-count calibration.
- **A parity conclusion reversed with it.** `test_parity.py` reads the same file, so section
  1.1's 2KHD comparison is whole-protein too. On residues 4-20 TorsionTuner was the more
  accurate predictor (0.427 vs synth-nmr's 0.760 ppm); over all 96 scoreable residues synth-nmr
  is, by 0.46 ppm (0.894 vs 1.354 ppm), and the predictor-to-predictor RMSD nearly triples
  (0.44 -> 1.13 ppm). Neither predictor changed. A well-ordered helix is the case a soft Gaussian
  handles best and a DSSP hard assignment handles worst, so that subset was the most favourable
  possible ground for TorsionTuner. The claim that the Gaussian soft-assignment is "slightly more
  accurate on both targets" is withdrawn: which wins depends on the residue mix.

### Fixed in the documentation
- **The roadmap's list of remaining targets was wrong.** It named 2KIW, 2KZV, 2L9R, 2LCI, 2M5O,
  2M2L and 2M5Q; only the first two are in the blind set. 2LCI is a 134-residue de novo design
  with no UniProt entry, so no AlphaFold model exists for it, and 2M5Q is a 30-residue lipidated
  glucagon analog. Its own note to "verify against Li et al. Table 1 first" was well placed.
- **Li et al. Table 1 prints the wrong BMRB accession for 2HEQ**: 7155 is a 14-residue peptide,
  "helix G (lys 124-137)". The correct entry is 7175, B. subtilis YorP. 2HEQ is the only one of
  the nine missing from BMRB's own matched PDB/BMRB id mapping, which is how it went unnoticed;
  using the printed value would have fit a 70-residue protein to a peptide's shifts.
- **2KHD's -47.8% is a 17-shift subset, and is now labelled as one.** BMRB 16238 holds 97 Ca
  shifts; `test_2khd.py` uses 17 of them, covering residues 4-20, a well-ordered helical core.
  On the whole protein the same model and refinement give 1.354 -> 1.317 ppm, **-2.8%**, in line
  with the other eight targets. The subset figure is kept because it is what that benchmark has
  always measured and what earlier releases published, not because it is the better measure; the
  docs now print both and say what each one measures. See section 2.2.
- The roadmap's prediction that targets starting above 1 ppm CSRMSD would improve most did not
  hold: all eight new targets start above 1.25 ppm and all improve, but by less than 2KHD's
  subset does from 0.43 ppm. Initial CSRMSD did not predict the size of the gain.
- The stale note claiming 2RN7 cannot improve for want of gradient is removed along with the old
  section 2.1 text; it was already contradicted by the bounded-delta work.
- **Refinement is verified never to move a peptide bond** (VALIDATION_ROADMAP section 1.3).
  `rebuild_backbone` writes the predicted deltas only at the phi and psi indices, so omega should
  come out bit-for-bit unchanged; that was assumed but never enforced, and an off-by-one in the
  mapping would have distorted every bond in the chain with nothing in the loss to notice. Both
  benchmarks now assert it on every seed, `train()` raises if a bond moves, and
  `test_rebuild_backbone_never_moves_a_peptide_bond` drives it with deltas of +/-1.5 rad -- past
  the model's own bound -- while also asserting phi and psi did move, so the check is not vacuous.
- `extract_omega`, `omega_deviations_deg`, `find_nonplanar_omega` and `describe_nonplanar_omega`
  in `kinematics.py`, with nine unit tests. Deviations are measured the short way round the
  circle, so +179 deg and -179 deg both read as 1 deg from trans, and a cis bond is accepted only
  where the following residue is a proline when residue types are supplied.
- **The bundled AlphaFold models are not as planar as assumed**, which the section 1.3 check
  surfaced. 2KHD has 16 of 99 peptide bonds more than 15 deg from planar, the worst at 78.7 deg;
  2RN7 has one, at 19.4 deg. The bond lengths are textbook (C-N 1.333 +/- 0.004 A), and every
  offender falls in a region with pLDDT below 70 (correlation -0.69 on 2KHD between a bond's lower
  pLDDT and its deviation). Where AlphaFold is confident the worst is 10.2 deg. Because refinement
  preserves these bonds exactly, a refined structure inherits them; `train()` warns and names the
  residues, and `docs/limitations.md` records it. The blanket "+/-15 deg" assertion the roadmap
  specified is therefore not asserted -- it would have failed on the input before refinement ran.
- **Both NESG benchmarks run across five seeds** (42, 0, 1, 2, 3) and report mean +/- SD with a
  one-sided signed-rank test and t-test, as VALIDATION_ROADMAP section 2.3 asks. Every figure
  published before this was a single draw from a distribution. Both targets improve on **5/5
  seeds**: 2KHD 0.427 -> 0.223 +/- 0.000 ppm (-47.8% +/- 0.1%) and 2RN7 1.671 -> 1.521 +/- 0.004
  ppm (-9.0% +/- 0.2%). The benchmarks assert that every seed improves rather than that the mean
  does, since a mean can hide a seed that made the structure worse. At five seeds that assertion
  is the same event as the exact signed-rank test reaching its 0.03125 floor, so it is the
  clearer way to state it; the p-values are reported because the roadmap asks for them, not
  because they carry information beyond the sign count at this sample size.
- 2RN7's CSRMSD improvement is now **asserted** rather than printed for information. It was left
  unasserted pending exactly this measurement.
- `tests/scientific_benchmarks/seed_statistics.py`, with unit tests, holds the summary and the
  significance tests. `scipy` is declared in the dev extra; it arrived transitively through jax
  before, but the tests now import it directly.

### Changed
- **Predicted torsion deltas are bounded.** The output head is now `max_delta * tanh(raw)` with
  `max_delta` configurable on `Config` (default 1.0 rad), and is initialized to zero so that step 0
  reproduces the input structure instead of a randomly perturbed one. Previously the head was
  unbounded and the L2 regularizer was the only thing discouraging large deltas; because that term
  penalizes the raw delta rather than the delta modulo 2*pi, it priced a full turn as a large
  adjustment instead of as the identity. On 2RN7 the optimizer reached deltas of 76 rad -- about 12
  full turns -- and the loss settled into a limit cycle, oscillating twofold between adjacent steps
  with the regularizer contributing 59% of the total. Bounding the head removes the cycle (tail
  standard deviation 2.39 -> 0.009) and turns 2RN7 from worse-than-baseline into an improvement.
- **GNN messages are averaged over neighbours rather than summed.** Spatial adjacency gives a mean
  degree near 13, and summing across three layers drove activations to a scale where the new `tanh`
  head saturated: on 2KHD the loss froze after about ten steps with roughly 95% of residues pinned
  to the bound. With mean aggregation no residue pins and the benchmarks train smoothly.
- The benchmarks run to convergence: 2KHD 51 -> 200 steps and 2RN7 101 -> 300 steps, each chosen so
  the step-to-step change in the loss falls below 1e-3. The published figures now describe a
  converged refinement rather than a truncated one: 2KHD 0.427 -> 0.223 ppm (-48%, was -42%) and
  **2RN7 improves for the first time**, 1.671 -> 1.519 ppm (-9.1%, previously 2.404 ppm).
- 2RN7's convergence criterion no longer measures the loss drop from step 0. With the head
  initialized to zero, step 0 is the AlphaFold model itself, so the old "80% reduction" bar had been
  measuring the optimizer undoing its own random initialization. It now asserts a 5% improvement on
  that meaningful baseline plus bounds on the tail's spread.
- The roadmap's "gradient-vanishing" explanation of the 2RN7 benchmark is corrected: training was
  diverging, not stalling. What limits 2RN7 is the residue-agnostic predictor floor, which its
  refined CSRMSD now sits within 0.02 ppm of.

### Fixed
- `ramachandran_penalty` measures the distance to each favored region the short way round the
  circle. Torsions are periodic, but the distances were linear, so a residue at psi = -175 deg read
  as 310 deg from the beta-strand center at +135 deg instead of 50 deg: its penalty was 6.23 rather
  than 0.78, and the gradient pushed it across the whole Ramachandran plot. Angles inside the
  regions are unaffected. `predict_ca_shifts` in diff-biophys already wrapped its angle differences;
  the regularizer now matches. 2KHD's refined CSRMSD improves slightly as a result
  (0.251 → 0.248 ppm, −41% → −42%); the parity figures are unchanged, since the shift
  predictor never used this term.
- The refined structure keeps the starting model's chain ID and residue numbering. It was written
  out as chain A renumbered from 1, which broke comparison against data keyed by residue number.
- `load_pdb` groups residues by chain ID, residue ID and insertion code, in file order, instead of
  by residue ID alone. Previously residue 5 of chain A and residue 5 of chain B were merged into one
  group, which then failed the "exactly one N, CA and C" check and was dropped without a word;
  residues 52 and 52A were merged the same way, and `np.unique` re-sorted any chain whose numbering
  was not ascending.
- `load_pdb` loads one chain at a time, since refinement rebuilds a single continuous N-CA-C chain.
  It takes an optional `chain` argument and raises `ValueError` when a file holds several chains and
  none is named, rather than concatenating them into one coordinate array. It also raises when the
  file holds no backbone atoms, or no complete N/CA/C residue, instead of returning empty arrays.
- **φ/ψ are now paired by residue.** `dihedrals[2::3]` and `dihedrals[0::3]` returned φ of residue
  *i+1* alongside ψ of residue *i*, so every torsion pair handed to the chemical shift predictor and
  to `ramachandran_penalty` described two different residues. The new
  `torsiontuner.kinematics.extract_phi_psi` returns matched (φ, ψ) for residues 2..N-1 and is used by
  the training loop, all benchmarks and the tutorial notebook. Verified against Biotite's own
  backbone dihedral assignment in `test_phi_psi_pairing_matches_biotite`. The 2KHD and
  predictor-parity figures have been re-measured on the corrected pairing: 2KHD CSRMSD now falls
  0.427 → 0.251 ppm (−41%, was −33%) and the 2RN7 predictor floor is 1.671 ppm (was 1.819 ppm).
- `ramachandran_penalty` no longer produces a NaN gradient for a residue sitting exactly on one of
  the favored region centers: the squared distances are computed directly instead of squaring a
  `jnp.sqrt(...)`, whose gradient is infinite at zero. Penalty values are unchanged.
- `ramachandran_penalty` now calls `jax.scipy.special.logsumexp` instead of `jax.nn.logsumexp`, an
  alias deprecated in JAX 0.4.27 and since removed. Available in every JAX version this project
  tests against.
- Corrected stale documentation: the broken `docs/SCIENTIFIC_VALIDATION.md` link in the README, the
  `src/*.py` module paths and `w_quality` loss term in the architecture page, the wrong clone URL,
  directory and `python src/train.py` command in the getting-started page, and the claim that
  refinement covers carbonyl oxygens (only N, CA and C are modelled).
- Documented the chemical shift predictor's effective offset ceiling (~±1.55/−0.75 ppm, half the
  nominal ±3.1/−1.5 ppm) in the limitations page.
- Added the limitations page and validation roadmap to the MkDocs navigation; they previously built
  as orphan pages.
- On Python 3.14, NumPy 2.3.2 or later is now required. Older versions do not support Python 3.14 and can silently overwrite arrays that are still in use, giving wrong results ([numpy/numpy#28681](https://github.com/numpy/numpy/issues/28681)).

### Added
- `torsiontuner.kinematics.map_res_ids_to_phi_psi` resolves PDB residue numbers against the residues
  actually loaded, returning positions into the phi/psi arrays plus a validity mask. The benchmarks
  mapped residue number to array position as `number - 2`, which is right only for a chain numbered
  contiguously from 1 and silently misaligns experimental data for any other numbering.
- `train()` takes `pdb_path`, `output_path` and `chain` instead of hardcoding `test_helix.pdb` and
  `refined_helix.pdb` relative to the working directory. `output_path=None` returns the trained
  model without writing a file. `python -m torsiontuner.train` gained `--pdb`, `--output`,
  `--chain` and `--steps`; both paths keep their former defaults, so the documented command still
  works unchanged.
- `requires-python = ">=3.10"`. The package uses PEP 604 unions in annotations that are evaluated at
  import (`Config | None`), so installing on 3.9 failed at import instead of at install time. Also
  added the missing 3.13 and 3.14 classifiers, both of which CI tests.
- `load_pdb` returns `res_ids` (the residue numbers kept, in order) and `chain_id`, so experimental
  data keyed by residue number can be mapped without assuming contiguous numbering from 1.

### Changed
- The 2RN7 convergence check asserts that the best loss of the run is at least 80% below step 0 and
  that the mean of the last ten steps stays below half of step 0, instead of testing the loss at
  step 100. The loss oscillates by a factor of two between neighbouring steps near the end, so the
  old check tested the phase of that oscillation. The 80% figure had also been calibrated against a
  step-0 loss that the Ramachandran periodicity bug inflated roughly twenty-fold.
- CI no longer tests NumPy 2.2.6 on Python 3.14, a combination NumPy does not support.

## [0.1.3] - 2026-06-29

### Added
- Added API documentation pages for `export.py`, `psvs_parser.py`, and `train.py`.

### Fixed
- Fixed strict type annotations across the test suite for `mypy` compatibility.
- Fixed an unused loop variable in `examples/multi_modal_refinement.ipynb`.
- Excluded `synth_nmr` from `mypy` missing imports checking.

## [0.1.2] - 2026-06-07

### Security
- Removed compromised `polyfill.io` CDN script from MkDocs configuration to resolve supply-chain vulnerability.
