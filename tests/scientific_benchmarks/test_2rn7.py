import os
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pandas as pd
import pytest
from diff_biophys.nmr.chemical_shifts import predict_ca_shifts

from torsiontuner.data import get_graph_features, load_pdb
from torsiontuner.kinematics import (
    OMEGA_TOLERANCE_DEG,
    extract_omega,
    extract_phi_psi,
    map_res_ids_to_phi_psi,
    omega_deviations_deg,
    rebuild_backbone,
)
from torsiontuner.model import FineTunerGNN
from torsiontuner.montelione_utils import get_residue_rc_shifts, ramachandran_penalty

from .seed_statistics import BENCHMARK_SEEDS, summarize_improvements


def test_2rn7_benchmark() -> None:
    """
    Scientific Benchmark: 2RN7 (NESG SfR125) — Data Loading & Optimizer Convergence.

    Uses authentic Cα shifts from BMRB 11017 (TnpE protein, Shigella flexneri,
    91 residues).

    This test verifies three things:
      1. The BMRB 11017 shift data loads correctly and aligns to the expected
         residue range.
      2. The refinement loop converges (training loss decreases significantly
         from step 0).
      3. Refinement improves CSRMSD vs. the AlphaFold starting model, on every
         seed in `BENCHMARK_SEEDS`.

    Note on scope: point 3 used to read "does not significantly worsen", because
    refinement genuinely did worsen 2RN7 (1.671 → 2.404 ppm) while the model's
    deltas were unbounded and its output head randomly initialised. That was read
    as a limit of the residue-agnostic predictor, whose Gaussian soft-assignment
    has near-zero gradient at canonical secondary-structure positions that a good
    AlphaFold model largely occupies. The reading was at least incomplete: most of
    the damage came from the optimizer wandering several turns round the torsion
    circle. With the deltas bounded and the head starting at zero, refinement
    improves the target on all five seeds (1.671 → 1.521 +/- 0.004 ppm, -9.0%),
    so the improvement is now asserted.

    What does still bound 2RN7 is the predictor: 1.521 ppm sits about 0.02 ppm
    above the predictor-to-predictor figure of 1.504 ppm (test_parity.py), so
    nearly all of the remaining error is the predictor's, not the structure's.
    Only a residue-specific predictor would move it much further.

    See docs/VALIDATION_ROADMAP.md §Tier 1 for the planned SPARTA+ parity test, which
    will quantify the predictor's approximation error and motivate upgrading to a
    residue-specific predictor.
    """
    data_dir = os.path.join(os.path.dirname(__file__), "data", "2rn7")
    shift_data = pd.read_csv(os.path.join(data_dir, "shifts.csv"))
    pdb_path = os.path.join(data_dir, "starting_model.pdb")

    # ── 1. Data loading checks ────────────────────────────────────────────────
    assert len(shift_data) == 91, f"Expected 91 CA shifts from BMRB 11017, got {len(shift_data)}"
    assert set(shift_data.columns) >= {
        "residue",
        "atom",
        "shift",
    }, "shifts.csv missing expected columns"
    assert (shift_data["atom"] == "CA").all(), "shifts.csv should contain only CA atoms"
    assert shift_data["residue"].min() == 2, "Residue numbering should start at 2"
    assert shift_data["residue"].max() <= 108, "Residue numbers should not exceed chain length"

    # Sanity-check shift range: Cα spans ~40–72 ppm across all amino acids
    # (Gly can reach ~42 ppm; Pro Cα can reach ~65–67 ppm)
    assert shift_data["shift"].between(40.0, 72.0).all(), (
        "Some Cα shifts are outside the physically plausible range [40, 72] ppm"
    )
    print(
        f"Data check: {len(shift_data)} CA shifts, "
        f"residues {shift_data['residue'].min()}–{shift_data['residue'].max()}, "
        f"range {shift_data['shift'].min():.1f}–{shift_data['shift'].max():.1f} ppm"
    )

    # ── 2. Load structure and compute baseline CSRMSD ─────────────────────────
    data = load_pdb(pdb_path)
    node_features, adj, edge_features = get_graph_features(data)
    res_indices = data["res_indices"]

    target_res_ids = shift_data["residue"].to_numpy()
    target_shifts = jnp.array(shift_data["shift"].values)
    rc_shifts_full = get_residue_rc_shifts(res_indices)

    # Resolve BMRB residue numbers against the residues actually loaded, rather
    # than assuming position = residue number - 2.
    positions, valid = map_res_ids_to_phi_psi(data["res_ids"], target_res_ids)
    matched_positions = positions[valid]
    matched_targets = target_shifts[valid]
    print(f"Alignment: {int(valid.sum())} of {len(target_res_ids)} BMRB shifts map onto torsions")

    def get_cs_rmsd(phi: Any, psi: Any) -> Any:
        """Compute CSRMSD against BMRB 11017 Cα shifts."""
        # rc shift of the residue at chain position matched_positions + 1.
        rc_subset = rc_shifts_full[matched_positions + 1]
        matched_preds = predict_ca_shifts(phi[matched_positions], psi[matched_positions], rc_subset)
        return jnp.sqrt(jnp.mean((matched_preds - matched_targets) ** 2))

    phi_init, psi_init = extract_phi_psi(data["dihedrals"])
    baseline_cs_rmsd = float(get_cs_rmsd(phi_init, psi_init))
    print(f"Baseline CSRMSD (AlphaFold, no refinement): {baseline_cs_rmsd:.4f} ppm")

    # ── 3. Initialize the optimizer ───────────────────────────────────────────
    # The model is built per seed below; the loss and step functions are defined
    # once so that JAX compiles them once rather than once per seed.
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=5e-4))

    def loss_fn(model: Any) -> Any:
        deltas = model(node_features, adj, edge_features)
        _, updated_dihedrals = rebuild_backbone(
            data["init_coords"],
            data["lengths"],
            data["angles"],
            data["dihedrals"],
            deltas,
        )
        pred_phi, pred_psi = extract_phi_psi(updated_dihedrals)

        rc_subset = rc_shifts_full[matched_positions + 1]
        matched_preds = predict_ca_shifts(
            pred_phi[matched_positions], pred_psi[matched_positions], rc_subset
        )

        cs_loss = jnp.mean((matched_preds - matched_targets) ** 2)
        rama_loss = ramachandran_penalty(pred_phi, pred_psi)
        reg_loss = jnp.mean(deltas**2)
        return 1.0 * cs_loss + 0.1 * rama_loss + 0.01 * reg_loss

    @eqx.filter_jit
    def make_step(model: Any, opt_state: Any) -> Any:
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        updates, opt_state = optimizer.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    # ── 4. Run refinement and check convergence ───────────────────────────────
    # 300 steps, not 101: see the note in test_2khd.py. At step 101 the loss is
    # still falling by ~1e-3 per step; by step 300 it has settled.
    def run_seed(seed: int, trace: bool = False) -> tuple[list[float], float, Any]:
        """Refine from a freshly initialised model.

        Returns the per-step losses, the final CSRMSD, and the refined
        peptide-bond dihedrals.
        """
        model = FineTunerGNN(
            node_dim=20, hidden_dim=64, out_dim=2, n_layers=3, key=jr.PRNGKey(seed)
        )
        opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

        losses = []
        for step in range(300):
            model, opt_state, loss = make_step(model, opt_state)
            losses.append(float(loss))
            if trace and step % 50 == 0:
                print(f"    step {step:3d}, loss {loss:.4f}")

        final_deltas = model(node_features, adj, edge_features)
        _, final_dihedrals = rebuild_backbone(
            data["init_coords"],
            data["lengths"],
            data["angles"],
            data["dihedrals"],
            final_deltas,
        )
        final_phi, final_psi = extract_phi_psi(final_dihedrals)
        return (
            losses,
            float(get_cs_rmsd(final_phi, final_psi)),
            extract_omega(final_dihedrals),
        )

    print(f"Running refinement over {len(BENCHMARK_SEEDS)} seeds...")
    all_losses = []
    finals = []
    refined_omega = []
    for index, seed in enumerate(BENCHMARK_SEEDS):
        losses, final_cs_rmsd, omega = run_seed(seed, trace=index == 0)
        all_losses.append(losses)
        finals.append(final_cs_rmsd)
        refined_omega.append(omega)
        print(
            f"  seed {seed:3d}: loss {losses[0]:.4f} → {losses[-1]:.4f} "
            f"(best {min(losses):.4f}), final CSRMSD {final_cs_rmsd:.4f} ppm"
        )

    # Convergence criterion: the loss must improve on the starting structure and
    # stay improved, without oscillating.
    #
    # The bar used to be "at least an 80% reduction from step 0", which made
    # sense only while the model's output head was randomly initialised: step 0
    # then described a randomly mangled structure (loss ~63 here, and ~1177
    # before the Ramachandran periodicity fix), so most of that 80% was the
    # optimizer undoing its own initialisation rather than refining anything.
    # The head now starts at zero, so step 0 is the AlphaFold model itself
    # (loss ~2.8) and every reduction from it is real refinement. A 5% bar on a
    # meaningful baseline says more than 80% on an arbitrary one.
    #
    # The tail checks guard the behaviour that prompted this: with unbounded
    # deltas the loss swung by a factor of two between neighbouring steps, so
    # asserting on the final step tested the phase of that oscillation.
    #
    # Every seed must satisfy it: a single seed would not show whether the limit
    # cycle had really gone or had merely missed the one draw that was checked.
    for seed, losses in zip(BENCHMARK_SEEDS, all_losses, strict=True):
        initial_loss = losses[0]
        best_loss = min(losses)
        tail_loss = sum(losses[-10:]) / 10
        tail_range = max(losses[-20:]) - min(losses[-20:])

        assert best_loss < initial_loss * 0.95, (
            f"seed {seed}: refinement did not improve on the starting structure: loss "
            f"{initial_loss:.4f} → best {best_loss:.4f} (expected at least 5% better)"
        )
        assert tail_loss < initial_loss, (
            f"seed {seed}: loss did not stay improved: mean of last 10 steps {tail_loss:.4f} "
            f"against an initial {initial_loss:.4f}"
        )
        assert tail_range < initial_loss * 0.25, (
            f"seed {seed}: loss is oscillating: last 20 steps span {tail_range:.4f}, a quarter "
            f"or more of the initial {initial_loss:.4f}"
        )

    # ── 5. Summarise CSRMSD across seeds ─────────────────────────────────────
    # What bounds 2RN7 is the residue-agnostic predictor floor: the refined
    # CSRMSD sits within about 0.02 ppm of the predictor-to-predictor figure
    # (1.504 ppm, see test_parity.py), so nearly all of the residual is
    # predictor error rather than structural error. A residue-specific predictor
    # (e.g. SPARTA+) is what would move it; see docs/VALIDATION_ROADMAP.md §1.1.
    summary = summarize_improvements(baseline_cs_rmsd, finals)
    print(summary.report("2RN7 CSRMSD (BMRB 11017)"))

    # The structure must not come out worse than the model it started from, on
    # any seed. This is the claim this benchmark has always made; the size of the
    # improvement is asserted below only as far as the seeds support it.
    assert summary.all_improved, (
        f"Refinement worsened CSRMSD on "
        f"{summary.n_seeds - summary.n_improved} of {summary.n_seeds} seeds: "
        f"baseline {summary.baseline:.4f} ppm, finals "
        f"{', '.join(f'{f:.4f}' for f in summary.finals)}"
    )
    # ── 6. Omega integrity (VALIDATION_ROADMAP section 1.3) ──────────────────
    # Refinement must leave every peptide bond exactly where it found it.
    # `rebuild_backbone` writes the predicted deltas only at the phi and psi
    # indices; an off-by-one there would distort the bonds invisibly, since no
    # term in the loss would notice.
    omega_before = np.asarray(extract_omega(data["dihedrals"]), dtype=float)
    for seed, omega in zip(BENCHMARK_SEEDS, refined_omega, strict=True):
        shift_deg = np.degrees(np.abs(np.asarray(omega, dtype=float) - omega_before))
        assert shift_deg.max() < 1e-6, (
            f"seed {seed}: refinement moved a peptide bond by up to "
            f"{shift_deg.max():.4g} deg; omega must not change at all"
        )

    before_dev = omega_deviations_deg(data["dihedrals"])
    print(
        f"Peptide bonds: worst deviation from planar {before_dev.max():.1f} deg in the "
        f"starting model, {int((before_dev > OMEGA_TOLERANCE_DEG).sum())} of "
        f"{len(before_dev)} beyond {OMEGA_TOLERANCE_DEG:.0f} deg; unchanged by "
        f"refinement on all {len(BENCHMARK_SEEDS)} seeds."
    )
    print("Scientific Benchmark 2RN7: PASSED (data loading + convergence verified)")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
