# Benchmark target data

The nine blind NMR targets of Li et al. 2023, *Blind assessment of monomeric
AlphaFold2 protein structure models with experimental NMR data*
([J Magn Reson 352:107481](https://doi.org/10.1016/j.jmr.2023.107481),
[PMC10659763](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10659763)), Table 1.
All nine are Northeast Structural Genomics (NESG) targets. They were chosen in
that paper as solution NMR structures that were not in the AlphaFold2 training
set and had no PDB homologs at the time of training, which is what makes the
AlphaFold model a genuine blind prediction rather than recall.

Each directory holds:

- `starting_model.pdb` — the AlphaFold DB model, trimmed to the residue range
  the NMR structure covers and renumbered into the BMRB construct's numbering.
- `shifts.csv` — experimental Cα chemical shifts, `residue,atom,shift`, where
  `residue` indexes `starting_model.pdb` directly.

| PDB | NESG | BMRB | UniProt | UniProt range | Residues | Cα shifts |
|-----|------|------|---------|---------------|----------|-----------|
| 2HEQ | SR399   | 7175  | O31898     | 2–71      | 70  | 70  |
| 2KBN | MaR214A | 16051 | Q8Q045     | 67–166    | 100 | 99  |
| 2KHD | VcR52   | 16238 | Q9KL30     | 1–100     | 100 | 97  |
| 2KIW | ShR105F | 16298 | Q4L7R3     | 64–166    | 103 | 103 |
| 2KJR | FR629A  | 16338 | A1ZBM2     | 8–92      | 85  | 85  |
| 2KOB | QlR8A   | 16498 | A7VTE5     | 61–160    | 100 | 100 |
| 2KZV | CvR118A | 17020 | Q7P141     | 175–257   | 83  | 83  |
| 2MA6 | HR8700A | 19329 | Q5XPI4     | 1247–1304 | 58  | 58  |
| 2RN7 | SfR125  | 11017 | A0A0H2VTH7 | 1–108     | 108 | 91  |

## Two corrections to Table 1

**2HEQ's BMRB accession is 7175, not 7155.** Table 1 lists 7155, which is a
different molecule entirely: a 14-residue peptide, "helix G (lys 124-137)".
BMRB 7175 is "Backbone 1H, 13C, and 15N Chemical Shift Assignments for Bacillus
Subtilis YorP", which is the protein 2HEQ contains (NESG SR399, B. subtilis
YorP). The other eight accessions agree with BMRB's own
`adit_nmr_matched_pdb_bmrb_entry_ids.csv` mapping; 2HEQ is absent from that
mapping, which is why the error survived.

**2MA6 is 58 residues**, below the 70–108 range the abstract states. Table 1's
own residue column says 58, so the abstract's range is the loose description.

## Why residue numbers had to be derived, not copied

The BMRB constructs are not the UniProt sequence. They carry non-native
expression tags — an added N-terminal Met, a C-terminal `LEHHHHHH`, and so on —
and the NMR structure often covers an internal UniProt range (2KZV is UniProt
175–257; 2MA6 is 1247–1304). So a BMRB residue index is not a UniProt position
and not an index into the AlphaFold model.

`fetch_targets.py` therefore aligns by sequence. It scans every ungapped offset
of the BMRB construct against the AlphaFold (UniProt) sequence and takes the one
with the most identities. For seven of the nine targets that offset reproduces
Table 1's stated UniProt range exactly, with no use of the range as input —
an independent check that the alignment is right.

The span is then clamped to Table 1's UniProt range. Trimming by sequence
agreement alone is not enough: for 2KIW and 2KOB a His-tag residue happens to
match the UniProt sequence continuing past the construct, which stops a
naive end-trim early and leaves most of the tag in the model.

## Regenerating

```sh
python3 fetch_targets.py download raw     # curl AlphaFold DB + BMRB
python3 fetch_targets.py build raw .      # align and write the nine targets
```

Downloading uses `curl` rather than `urllib` so it works where Python's `ssl`
module is unavailable.

The models are AlphaFold DB **v6**. v4 was used originally but is no longer
served; for all nine targets the v6 coordinates are byte-identical to v4, so
the version bump is metadata only and no figure changes because of it.

### Verified against the original two targets

`2khd/` and `2rn7/` predate this script and were produced by a process that was
never recorded. Their `starting_model.pdb` files are kept exactly as they were
rather than regenerated. The script's output for them was checked atom-for-atom
against those committed files: all 769 atoms of 2KHD and all 889 of 2RN7 are
present with a maximum coordinate deviation of **0.0000 Å**, and every shift
value agreed. That agreement is what licenses trusting the script for the seven
new targets.

`2khd/shifts.csv` is the one file that changed. It held 17 of the 97 Cα shifts
in BMRB 16238, covering residues 4–20 — a well-ordered helical core. The subset
was never a property of the deposition; the other 80 shifts were always there,
and this script extracts them. It is now the full assignment, like every other
target, which is what closed VALIDATION_ROADMAP §2.2. That change took 2KHD's
benchmark figure from −47.8% to −2.5% and reversed §1.1's parity conclusion for
this target, so it is worth knowing which of the two a quoted 2KHD number is.
