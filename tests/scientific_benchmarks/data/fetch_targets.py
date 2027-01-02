"""Build benchmark data for the nine Li et al. 2023 blind NMR targets.

For each target this reads an AlphaFold DB model and a BMRB NMR-STAR file
(already downloaded) and writes `starting_model.pdb` + `shifts.csv`.

The BMRB constructs are not the UniProt sequence: they carry non-native
expression tags (an extra N-terminal Met, a C-terminal LEHHHHHH, and so on),
and the NMR structure often covers an internal UniProt range.  So residue
numbers cannot be used to relate the two.  Everything here is aligned by
sequence: an ungapped offset scan finds where the construct sits on the
UniProt sequence, and only positions whose residue type agrees are kept.
Tag residues have no counterpart in UniProt and drop out by themselves.

The written model is the AlphaFold backbone over the matched native span,
renumbered into the BMRB construct's own numbering, so the residue ids in
shifts.csv index the model directly.
"""

from __future__ import annotations

import csv
import pathlib
import re
import sys
from collections.abc import Iterator
from typing import Any

THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

# Uniprot, NESG id, PDB, BMRB, uniprot range -- Li et al. 2023 Table 1.
TARGETS = [
    ("O31898", "SR399", "2HEQ", 7175, (2, 71)),
    ("Q8Q045", "MaR214A", "2KBN", 16051, (67, 166)),
    ("Q9KL30", "VcR52", "2KHD", 16238, (1, 100)),
    ("Q4L7R3", "ShR105F", "2KIW", 16298, (64, 166)),
    ("A1ZBM2", "FR629A", "2KJR", 16338, (8, 92)),
    ("A7VTE5", "QlR8A", "2KOB", 16498, (61, 160)),
    ("Q7P141", "CvR118A", "2KZV", 17020, (175, 257)),
    ("Q5XPI4", "HR8700A", "2MA6", 19329, (1247, 1304)),
    ("A0A0H2VTH7", "SfR125", "2RN7", 11017, (1, 108)),
]


# ---------------------------------------------------------------- NMR-STAR


def _tokens(text: str) -> Iterator[tuple[str, bool]]:
    """Yield (value, was_quoted) tokens from an NMR-STAR fragment."""
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in " \t\r\n":
            i += 1
            continue
        if c == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == ";" and (i == 0 or text[i - 1] == "\n"):
            end = text.find("\n;", i + 1)
            end = n if end == -1 else end
            yield text[i + 1 : end].strip(), True
            i = end + 2
            continue
        if c in "'\"":
            j = i + 1
            while j < n:
                if text[j] == c and (j + 1 >= n or text[j + 1] in " \t\r\n"):
                    break
                j += 1
            yield text[i + 1 : j], True
            i = j + 1
            continue
        j = i
        while j < n and text[j] not in " \t\r\n":
            j += 1
        yield text[i:j], False
        i = j


def star_value(text: str, tag: str) -> str | None:
    """Read a single free (non-loop) tag's value.

    Indentation varies between BMRB entries, and one tag name can be a prefix
    of another (`..._one_letter_code` of `..._one_letter_code_can`), so the tag
    is matched at a line start and must be followed by whitespace.
    """
    pattern = re.compile(r"^[ \t]*" + re.escape(tag) + r"(?=[ \t\r\n])", re.M)
    match = pattern.search(text)
    if match is None:
        return None
    for value, _ in _tokens(text[match.end() :]):
        return value
    return None


def star_loop(text: str, prefix: str) -> list[dict[str, str]]:
    """Read the first loop_ whose tags start with `prefix` (e.g. '_Atom_chem_shift.')."""
    search = 0
    while True:
        start = text.find("loop_", search)
        if start == -1:
            return []
        body_start = start + len("loop_")
        stop = text.find("stop_", body_start)
        if stop == -1:
            return []
        body = text[body_start:stop]
        tags: list[str] = []
        pos = 0
        for value, quoted in _tokens(body):
            if not quoted and value.startswith("_"):
                tags.append(value)
                pos = body.find(value, pos) + len(value)
            else:
                break
        if not tags or not tags[0].startswith(prefix):
            search = stop + 5
            continue
        values = [v for v, _ in _tokens(body[pos:])]
        rows = []
        width = len(tags)
        for k in range(0, len(values) - width + 1, width):
            rows.append(dict(zip(tags, values[k : k + width])))
        return rows


# ---------------------------------------------------------------- alignment


def best_offset(construct: str, reference: str) -> tuple[int, int]:
    """Ungapped offset of `construct` on `reference` maximising identities.

    Returns (offset, identities).  construct[k] aligns to reference[k + offset].
    """
    best = (0, -1)
    for offset in range(-len(construct), len(reference)):
        hits = 0
        for k, aa in enumerate(construct):
            j = k + offset
            if 0 <= j < len(reference) and reference[j] == aa:
                hits += 1
        if hits > best[1]:
            best = (offset, hits)
    return best


# ---------------------------------------------------------------- PDB


Residue = dict[str, Any]


def read_backbone(path: pathlib.Path) -> list[Residue]:
    """Residues with a complete N/CA/C, in file order, from the first model."""
    residues: dict[int, Residue] = {}
    order: list[int] = []
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM"):
            continue
        name = line[12:16].strip()
        num = int(line[22:26])
        if num not in residues:
            residues[num] = {"resname": line[17:20].strip(), "atoms": {}, "order": []}
            order.append(num)
        if name not in residues[num]["atoms"]:
            residues[num]["order"].append(name)
        residues[num]["atoms"][name] = line
    return [residues[n] for n in order if {"N", "CA", "C"} <= set(residues[n]["atoms"])]


def write_model(
    path: pathlib.Path,
    residues: list[Residue],
    numbers: list[int],
    header: list[str],
) -> None:
    out = list(header)
    serial = 1
    for res, num in zip(residues, numbers, strict=True):
        for name in res["order"]:
            line = res["atoms"][name]
            out.append(f"{line[:6]}{serial:5d}{line[11:22]}{num:4d}{line[26:]}".rstrip())
            serial += 1
    out.append("TER")
    out.append("END")
    path.write_text("\n".join(out) + "\n")


# ---------------------------------------------------------------- build


def build(raw: pathlib.Path, dest: pathlib.Path, verbose: bool = True) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for acc, nesg, pdb_id, bmrb, uni_range in TARGETS:
        af_path = raw / f"AF-{acc}-F1-model_v6.pdb"
        star_path = raw / f"bmr{bmrb}.str"
        if not af_path.exists() or not star_path.exists():
            print(f"{pdb_id}: MISSING DOWNLOAD", file=sys.stderr)
            continue

        af_residues = read_backbone(af_path)
        af_seq = "".join(THREE_TO_ONE.get(r["resname"], "X") for r in af_residues)

        star = star_path.read_text()
        construct = star_value(star, "_Entity.Polymer_seq_one_letter_code") or ""
        construct = "".join(construct.split())

        offset, identities = best_offset(construct, af_seq)

        # The alignment is a single fixed offset, so construct position k (1-based)
        # corresponds to AlphaFold residue k - 1 + offset wherever that is in range.
        first = max(1, 1 - offset)
        last = min(len(construct), len(af_seq) - offset)
        if first > last:
            raise SystemExit(f"{pdb_id}: construct does not overlap the UniProt sequence")

        def agrees(k: int) -> bool:
            return construct[k - 1] == af_seq[k - 1 + offset]

        # Clamp to the UniProt range the NMR structure covers (Li et al. Table 1).
        # The expression tags fall outside it.  Trimming by sequence agreement
        # alone is not enough: a tag residue can match the UniProt sequence that
        # continues past the construct by chance, which stops the trim early and
        # keeps the rest of a His-tag (2KIW and 2KOB both do this).
        first = max(first, uni_range[0] - offset)
        last = min(last, uni_range[1] - offset)
        if first > last:
            raise SystemExit(f"{pdb_id}: UniProt range does not overlap the construct")

        # Any remaining end mismatch is a genuine disagreement, not a tag.
        while first <= last and not agrees(first):
            first += 1
        while last >= first and not agrees(last):
            last -= 1

        numbers = list(range(first, last + 1))
        mapping = {k: k - 1 + offset for k in numbers}
        mismatched = {k for k in numbers if not agrees(k)}
        residues = [af_residues[mapping[k]] for k in numbers]

        header = [
            f"REMARK   1 TARGET {pdb_id} (NESG {nesg}), BMRB {bmrb}, UniProt {acc}",
            f"REMARK   1 SOURCE AlphaFold DB AF-{acc}-F1-model_v6",
            f"REMARK   1 UNIPROT RESIDUE RANGE OF NMR STRUCTURE {uni_range[0]}-{uni_range[1]}",
            "REMARK   1 NUMBERED IN THE BMRB CONSTRUCT'S OWN NUMBERING; SEE data/README.md",
        ]
        tdir = dest / pdb_id.lower()
        tdir.mkdir(parents=True, exist_ok=True)
        write_model(tdir / "starting_model.pdb", residues, numbers, header)

        # Shifts
        rows = star_loop(star, "_Atom_chem_shift.")
        kept = []
        dropped_outside = 0
        dropped_mismatch = 0
        present = set(numbers)
        for row in rows:
            if row.get("_Atom_chem_shift.Atom_ID") != "CA":
                continue
            raw_idx = row.get("_Atom_chem_shift.Comp_index_ID", ".")
            val = row.get("_Atom_chem_shift.Val", ".")
            if raw_idx in (".", "?") or val in (".", "?"):
                continue
            idx = int(raw_idx)
            if idx not in present:
                dropped_outside += 1
                continue
            comp = row.get("_Atom_chem_shift.Comp_ID", "")
            expect = THREE_TO_ONE.get(comp, "X")
            got = THREE_TO_ONE.get(residues[numbers.index(idx)]["resname"], "X")
            if expect != got:
                dropped_mismatch += 1
                continue
            kept.append((idx, float(val)))
        kept.sort()

        with open(tdir / "shifts.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["residue", "atom", "shift"])
            for res_num, shift in kept:
                w.writerow([res_num, "CA", f"{shift:g}"])

        info: dict[str, Any] = {
            "pdb": pdb_id,
            "nesg": nesg,
            "bmrb": bmrb,
            "acc": acc,
            "construct_len": len(construct),
            "af_len": len(af_seq),
            "offset": offset,
            "identities": identities,
            "model_residues": len(residues),
            "span": (numbers[0], numbers[-1]),
            "interior_mismatches": sorted(mismatched),
            "shifts": len(kept),
            "dropped_outside": dropped_outside,
            "dropped_mismatch": dropped_mismatch,
        }
        summary.append(info)
        if verbose:
            print(
                f"{pdb_id} {nesg:<9} construct={len(construct):>4} "
                f"offset={offset:>5} id={identities:>4}/{len(construct):<4} "
                f"model={len(residues):>4} ({numbers[0]}-{numbers[-1]})  "
                f"CA shifts={len(kept):>4} (tag {dropped_outside}, mismatch {dropped_mismatch}, interior-mm {sorted(mismatched)})"
            )
    return summary


def download(raw: pathlib.Path) -> None:
    """Fetch the AlphaFold models and BMRB shift files with curl.

    curl rather than urllib: this runs where Python's ssl module may be
    unavailable, and AlphaFold DB refuses requests without a User-Agent.
    """
    import subprocess

    raw.mkdir(parents=True, exist_ok=True)
    agent = "torsion-tuner-benchmark-data/1.0"
    for acc, _nesg, pdb_id, bmrb, _range in TARGETS:
        jobs = [
            (
                f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v6.pdb",
                raw / f"AF-{acc}-F1-model_v6.pdb",
            ),
            (
                f"https://bmrb.io/ftp/pub/bmrb/entry_lists/nmr-star3.1/bmr{bmrb}.str",
                raw / f"bmr{bmrb}.str",
            ),
        ]
        for url, dest in jobs:
            if dest.exists() and dest.stat().st_size > 0:
                continue
            result = subprocess.run(
                ["curl", "-sS", "--max-time", "120", "-f", "-A", agent, url, "-o", str(dest)],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                print(f"{pdb_id}: FAILED {url}\n  {result.stderr.strip()}", file=sys.stderr)
        print(f"{pdb_id}: downloaded")


def _usage() -> None:
    print(
        "usage:\n"
        "  python3 fetch_targets.py download <raw-dir>\n"
        "  python3 fetch_targets.py build <raw-dir> <dest-dir>",
        file=sys.stderr,
    )
    raise SystemExit(2)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "download":
        download(pathlib.Path(sys.argv[2]))
        raise SystemExit(0)
    if len(sys.argv) >= 4 and sys.argv[1] == "build":
        build(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
        raise SystemExit(0)
    _usage()
