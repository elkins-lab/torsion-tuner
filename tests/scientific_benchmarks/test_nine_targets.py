"""Scientific benchmark across all nine Li et al. 2023 blind NMR targets.

VALIDATION_ROADMAP section 2.1. Two proteins is not a sample; this runs the
same refinement on every target in the published blind set and reports how many
improve.

Two properties make the "k of 9 improved" count mean something:

* **One protocol, fixed across targets.** Same optimizer, learning rate, step
  count, loss weights, architecture and seeds for all nine. Nothing is tuned
  per target. Per-target hyperparameters would let any count be manufactured by
  searching until each target cooperated.
* **Every seed, not the best one.** A target counts as improved only when all
  of `BENCHMARK_SEEDS` improve it, the criterion section 2.3 settled on.

The protocol is 2RN7's, the more conservative of the two existing benchmarks
(gradient clipping, learning rate 5e-4, 300 steps). 2KHD's own benchmark uses
1e-3 over 200 steps and is left alone, so the figures here and in
`test_2khd.py` are not the same measurement -- see the note on 2KHD below.
"""

from __future__ import annotations

import csv
import os
from typing import Any, NamedTuple

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest
from diff_biophys.nmr.chemical_shifts import predict_ca_shifts

from torsiontuner.data import get_graph_features, load_pdb
from torsiontuner.kinematics import (
    extract_omega,
    extract_phi_psi,
    map_res_ids_to_phi_psi,
    rebuild_backbone,
)
from torsiontuner.model import FineTunerGNN
from torsiontuner.montelione_utils import get_residue_rc_shifts, ramachandran_penalty

from .seed_statistics import BENCHMARK_SEEDS, SeedSummary, summarize_improvements

# One protocol for every target. Do not give a target its own values.
LEARNING_RATE = 5e-4
N_STEPS = 300
W_CS, W_RAMA, W_REG = 1.0, 0.1, 0.01
HIDDEN_DIM, N_LAYERS = 64, 3


class Target(NamedTuple):
    """A blind target: directory name, NESG id, BMRB accession, fold."""

    key: str
    nesg: str
    bmrb: int
    fold: str


# Li et al. 2023 Table 1, with 2HEQ's accession corrected from the 7155 printed
# there to 7175 -- 7155 is a 14-residue peptide, a different molecule. See
# data/README.md.
TARGETS = (
    Target("2heq", "SR399", 7175, "alpha/beta"),
    Target("2kbn", "MaR214A", 16051, "alpha/beta"),
    Target("2khd", "VcR52", 16238, "alpha/beta"),
    Target("2kiw", "ShR105F", 16298, "alpha/beta"),
    Target("2kjr", "FR629A", 16338, "alpha/beta"),
    Target("2kob", "QlR8A", 16498, "alpha/beta"),
    Target("2kzv", "CvR118A", 17020, "alpha/beta"),
    Target("2ma6", "HR8700A", 19329, "alpha/beta"),
    Target("2rn7", "SfR125", 11017, "alpha/beta"),
)


class TargetResult(NamedTuple):
    target: Target
    summary: SeedSummary
    n_residues: int
    n_shifts: int
    n_unusable: int
    omega_max_shift_deg: float
    tail_motion: float


def _load(target: Target) -> dict[str, Any]:
    data_dir = os.path.join(os.path.dirname(__file__), "data", target.key)
    # Every target contributes every Ca shift its BMRB entry holds, so that the
    # targets are comparable with each other. 2KHD is the one target whose
    # shifts.csv is a subset (17 of 97, residues 4-20, a choice made when
    # test_2khd.py was written), so it carries the full set alongside. Using the
    # subset here would make 2KHD's figure a different measurement from the
    # other eight -- see data/README.md and VALIDATION_ROADMAP section 2.2.
    shifts_path = os.path.join(data_dir, "shifts_full.csv")
    if not os.path.exists(shifts_path):
        shifts_path = os.path.join(data_dir, "shifts.csv")
    with open(shifts_path) as fh:
        rows = list(csv.DictReader(fh))
    res_ids = np.array([int(r["residue"]) for r in rows], dtype=int)
    shifts = np.array([float(r["shift"]) for r in rows], dtype=float)
    data = load_pdb(os.path.join(data_dir, "starting_model.pdb"))
    return {"data": data, "target_res_ids": res_ids, "target_shifts": shifts}


def refine(target: Target) -> TargetResult:
    """Run the fixed protocol on one target over every seed."""
    loaded = _load(target)
    data = loaded["data"]
    node_features, adj, edge_features = get_graph_features(data)

    # Residue numbers are resolved against the residues actually loaded. Several
    # of these targets are not numbered from 1 -- 2KJR starts at 11, 2KZV at 2,
    # 2MA6 at 4 -- because the NMR structure covers an internal UniProt range.
    positions, valid = map_res_ids_to_phi_psi(data["res_ids"], loaded["target_res_ids"])

    # The first and last residue of a chain have no phi/psi pair, so a shift
    # measured there cannot be used. Nothing else may drop: a shift that fails
    # to resolve anywhere else means the model and the shift file disagree.
    res_ids = np.asarray(data["res_ids"], dtype=int)
    termini = {int(res_ids.min()), int(res_ids.max())}
    unusable = {int(r) for r in np.asarray(loaded["target_res_ids"])[~np.asarray(valid)]}
    assert unusable <= termini, (
        f"{target.key}: shifts for residues {sorted(unusable - termini)} "
        f"do not resolve against the model, and they are not chain termini"
    )

    positions = np.asarray(positions)[np.asarray(valid)]
    target_shifts = jnp.array(loaded["target_shifts"][np.asarray(valid)])
    rc_subset = get_residue_rc_shifts(data["res_indices"])[positions + 1]

    def cs_rmsd(phi: Any, psi: Any) -> Any:
        pred = predict_ca_shifts(phi[positions], psi[positions], rc_subset)
        return jnp.sqrt(jnp.mean((pred - target_shifts) ** 2))

    phi_init, psi_init = extract_phi_psi(data["dihedrals"])
    baseline = float(cs_rmsd(phi_init, psi_init))

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=LEARNING_RATE)
    )

    def loss_fn(model: Any) -> Any:
        deltas = model(node_features, adj, edge_features)
        _, updated = rebuild_backbone(
            data["init_coords"], data["lengths"], data["angles"], data["dihedrals"], deltas
        )
        phi, psi = extract_phi_psi(updated)
        pred = predict_ca_shifts(phi[positions], psi[positions], rc_subset)
        cs_loss = jnp.mean((pred - target_shifts) ** 2)
        return (
            W_CS * cs_loss + W_RAMA * ramachandran_penalty(phi, psi) + W_REG * jnp.mean(deltas**2)
        )

    @eqx.filter_jit
    def make_step(model: Any, opt_state: Any) -> Any:
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        updates, opt_state = optimizer.update(grads, opt_state, model)
        return eqx.apply_updates(model, updates), opt_state, loss

    omega_before = np.asarray(extract_omega(data["dihedrals"]), dtype=float)
    finals: list[float] = []
    omega_shifts: list[float] = []
    tail_motions: list[float] = []

    for seed in BENCHMARK_SEEDS:
        model = FineTunerGNN(
            node_dim=20,
            hidden_dim=HIDDEN_DIM,
            out_dim=2,
            n_layers=N_LAYERS,
            key=jr.PRNGKey(seed),
        )
        opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
        losses: list[float] = []
        for _ in range(N_STEPS):
            model, opt_state, loss = make_step(model, opt_state)
            losses.append(float(loss))

        deltas = model(node_features, adj, edge_features)
        _, final_dihedrals = rebuild_backbone(
            data["init_coords"], data["lengths"], data["angles"], data["dihedrals"], deltas
        )
        phi, psi = extract_phi_psi(final_dihedrals)
        finals.append(float(cs_rmsd(phi, psi)))

        omega_after = np.asarray(extract_omega(final_dihedrals), dtype=float)
        omega_shifts.append(float(np.degrees(np.abs(omega_after - omega_before)).max()))

        tail = np.asarray(losses[-20:], dtype=float)
        tail_motions.append(float(np.abs(np.diff(tail)).mean()))

    return TargetResult(
        target=target,
        summary=summarize_improvements(baseline, finals),
        n_residues=len(res_ids),
        n_shifts=int(np.asarray(valid).sum()),
        n_unusable=int((~np.asarray(valid)).sum()),
        omega_max_shift_deg=max(omega_shifts),
        tail_motion=max(tail_motions),
    )


@pytest.fixture(scope="module")
def results() -> list[TargetResult]:
    """Refine every target once; the assertions below share the run."""
    out = []
    for target in TARGETS:
        result = refine(target)
        s = result.summary
        print(
            f"{target.key.upper()} ({target.nesg}, BMRB {target.bmrb}): "
            f"{result.n_residues} res, {result.n_shifts} usable shifts "
            f"(+{result.n_unusable} terminal) | "
            f"{s.baseline:.4f} -> {s.mean_final:.4f} +/- {s.sd_improvement:.4f} ppm | "
            f"{100 * s.mean_relative:+.1f}% | {s.n_improved}/{s.n_seeds} seeds improved"
        )
        out.append(result)
    return out


def test_every_target_loads_and_preserves_peptide_bonds(
    results: list[TargetResult],
) -> None:
    """Invariants that must hold for every target, improvement or not.

    Kept separate from the improvement count: a target is allowed not to
    improve, but it is never allowed to load wrongly or bend a peptide bond.
    """
    for result in results:
        key = result.target.key
        assert result.n_shifts > 0, f"{key}: no usable experimental shifts"
        assert result.n_unusable <= 2, (
            f"{key}: {result.n_unusable} shifts unusable; at most the two chain termini can be"
        )
        assert np.isfinite(result.summary.baseline), f"{key}: baseline CSRMSD is not finite"
        assert all(np.isfinite(f) for f in result.summary.finals), (
            f"{key}: refinement produced a non-finite CSRMSD"
        )
        # Omega integrity (section 1.3): refinement must not move a peptide bond.
        assert result.omega_max_shift_deg < 1e-6, (
            f"{key}: refinement moved a peptide bond by up to {result.omega_max_shift_deg:.4g} deg"
        )


def test_refinement_has_converged_on_every_target(results: list[TargetResult]) -> None:
    """The reported figures are converged, not truncated.

    Mean absolute step-to-step loss change over the last 20 of N_STEPS steps,
    worst seed, must be small next to the baseline. Without this a target that
    simply ran out of steps would be recorded as 'did not improve'.
    """
    for result in results:
        assert result.tail_motion < 0.01 * result.summary.baseline, (
            f"{result.target.key}: loss still moving by {result.tail_motion:.4g} per step "
            f"over the last 20 steps (baseline {result.summary.baseline:.4f} ppm); "
            f"{N_STEPS} steps is not enough for this target"
        )


def test_majority_of_targets_improve(results: list[TargetResult]) -> None:
    """Section 2.1 success criterion: CSRMSD improves for at least 5 of 9 targets.

    A target counts only if every seed improved it.
    """
    improved = [r for r in results if r.summary.all_improved]
    partial = [r for r in results if not r.summary.all_improved and r.summary.n_improved]
    worse = [r for r in results if r.summary.n_improved == 0]

    relative = [r.summary.mean_relative for r in improved]
    print("\n=== Nine-target summary ===")
    print(
        f"improved on all {len(BENCHMARK_SEEDS)} seeds: {len(improved)}/9 "
        f"({', '.join(r.target.key.upper() for r in improved)})"
    )
    if partial:
        print(f"improved on some seeds: {', '.join(r.target.key.upper() for r in partial)}")
    if worse:
        print(f"no seed improved: {', '.join(r.target.key.upper() for r in worse)}")
    if relative:
        print(
            f"mean reduction over improving targets: "
            f"{100 * float(np.mean(relative)):.1f}% +/- "
            f"{100 * float(np.std(relative, ddof=1)) if len(relative) > 1 else 0.0:.1f}%"
        )

    assert len(improved) >= 5, (
        f"Only {len(improved)} of 9 targets improved on every seed, below the 5/9 "
        f"criterion. Improved: {[r.target.key for r in improved]}; "
        f"partial: {[r.target.key for r in partial]}; "
        f"none: {[r.target.key for r in worse]}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
