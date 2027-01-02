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


def test_2khd_benchmark() -> None:
    """
    Scientific Benchmark: 2KHD (NESG VcR52).
    Verify that refinement reduces CSRMSD against experimental BMRB 16238 data.

    Run across `BENCHMARK_SEEDS` rather than a single seed (VALIDATION_ROADMAP
    section 2.3). The GNN's weights are randomly initialised, so one run is one
    draw from a distribution; the assertion below is that *every* seed improves,
    which at five seeds is the same event as the exact one-sided signed-rank
    test reaching its 0.03125 floor, and is easier to read.

    This uses the **full** BMRB 16238 Ca assignment (VALIDATION_ROADMAP section
    2.2). It previously used 17 of those 97 shifts, covering residues 4-20 -- a
    well-ordered helical core -- and reported a 47.8% reduction. That subset
    flattered the result by an order of magnitude: on the whole protein the same
    model, refinement and seeds give about 3%, in line with the other eight
    blind targets. The 47.8% figure is retired rather than reported alongside,
    because there is no question the subset answers better.
    """
    data_dir = os.path.join(os.path.dirname(__file__), "data", "2khd")
    shift_data = pd.read_csv(os.path.join(data_dir, "shifts.csv"))
    pdb_path = os.path.join(data_dir, "starting_model.pdb")

    # 1. Load the actual AlphaFold model
    data = load_pdb(pdb_path)
    node_features, adj, edge_features = get_graph_features(data)
    res_indices = data["res_indices"]

    # 2. Align Experimental Data (the full BMRB 16238 assignment)
    # Residue numbers are resolved against the residues actually loaded, rather
    # than by arithmetic on the residue number.
    target_res_ids = shift_data["residue"].to_numpy()
    target_shifts_all = jnp.array(shift_data["shift"].values)
    rc_shifts_full = get_residue_rc_shifts(res_indices)

    positions, valid = map_res_ids_to_phi_psi(data["res_ids"], target_res_ids)

    # A shift at either chain terminus cannot be scored: the first residue has no
    # phi and the last has no psi, so there is no torsion pair to predict from.
    # Nothing else may drop -- a shift that fails to resolve anywhere else means
    # the model and the shift file disagree about the numbering.
    res_id_array = np.asarray(data["res_ids"], dtype=int)
    termini = {int(res_id_array.min()), int(res_id_array.max())}
    unusable = {int(r) for r in np.asarray(target_res_ids)[~np.asarray(valid)]}
    assert unusable <= termini, (
        f"shifts for residues {sorted(unusable - termini)} do not resolve against the "
        f"model, and they are not chain termini"
    )
    print(
        f"Using {int(np.asarray(valid).sum())} of {len(target_res_ids)} BMRB 16238 Ca "
        f"shifts ({len(unusable)} at a chain terminus, unscoreable)"
    )

    positions = np.asarray(positions)[np.asarray(valid)]
    target_shifts = target_shifts_all[np.asarray(valid)]
    rc_subset = rc_shifts_full[positions + 1]

    # Helper to calculate CSRMSD on the residues with scoreable experimental data
    def cs_rmsd(phi: Any, psi: Any) -> Any:
        pred_shifts = predict_ca_shifts(phi[positions], psi[positions], rc_subset)
        return jnp.sqrt(jnp.mean((pred_shifts - target_shifts) ** 2))

    # Initial State
    phi_init, psi_init = extract_phi_psi(data["dihedrals"])
    initial_cs_rmsd = cs_rmsd(phi_init, psi_init)
    print(f"Initial CSRMSD (whole protein): {initial_cs_rmsd:.4f} ppm")

    # 3. Initialize the optimizer. The model itself is built per seed below; the
    # loss and step functions are defined once so that JAX compiles them once
    # rather than once per seed.
    optimizer = optax.adamw(learning_rate=1e-3)

    # 4. Refinement Loop (targeted at reducing CSRMSD)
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

        # Calculate CSRMSD on the subset we have data for
        pred_shifts_subset = predict_ca_shifts(pred_phi[positions], pred_psi[positions], rc_subset)
        cs_loss = jnp.mean((pred_shifts_subset - target_shifts) ** 2)

        # Structural regularity and small deltas
        ansurr_loss = ramachandran_penalty(pred_phi, pred_psi)
        reg_loss = jnp.mean(deltas**2)

        return 1.0 * cs_loss + 0.1 * ansurr_loss + 0.01 * reg_loss

    @eqx.filter_jit
    def make_step(model: Any, opt_state: Any) -> Any:
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        updates, opt_state = optimizer.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    # 200 steps. The step count was chosen for the 17-shift subset this benchmark
    # used to score; it is kept, and convergence on the full assignment is now
    # asserted below rather than taken on trust from that earlier calibration.
    def run_seed(seed: int, trace: bool = False) -> tuple[float, Any, float]:
        """Refine from a freshly initialised model.

        Returns the final CSRMSD, the refined peptide-bond dihedrals, and the
        mean absolute step-to-step loss change over the last 20 steps.
        """
        model = FineTunerGNN(
            node_dim=20, hidden_dim=64, out_dim=2, n_layers=3, key=jr.PRNGKey(seed)
        )
        opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

        losses: list[float] = []
        for step in range(200):
            model, opt_state, loss = make_step(model, opt_state)
            losses.append(float(loss))
            if trace and step % 20 == 0:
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
        tail = np.asarray(losses[-20:], dtype=float)
        return (
            float(cs_rmsd(final_phi, final_psi)),
            extract_omega(final_dihedrals),
            float(np.abs(np.diff(tail)).mean()),
        )

    # 5. Run every seed and summarise
    print(f"Running refinement over {len(BENCHMARK_SEEDS)} seeds...")
    finals = []
    refined_omega = []
    tail_motions: list[float] = []
    for index, seed in enumerate(BENCHMARK_SEEDS):
        # Trace the loss for the first seed only: five traces of 200 steps would
        # bury the summary that follows.
        final, omega, tail_motion = run_seed(seed, trace=index == 0)
        finals.append(final)
        refined_omega.append(omega)
        tail_motions.append(tail_motion)
        print(f"  seed {seed:3d}: final CSRMSD {final:.4f} ppm")

    summary = summarize_improvements(float(initial_cs_rmsd), finals)
    print(summary.report("2KHD CSRMSD (full BMRB 16238 assignment)"))

    # Success criterion: refinement improves the fit to experimental data on
    # every seed, not merely on average. A mean improvement can hide a seed that
    # made the structure worse, and the mean is what a published figure quotes.
    assert summary.all_improved, (
        f"Refinement failed to reduce CSRMSD on "
        f"{summary.n_seeds - summary.n_improved} of {summary.n_seeds} seeds: "
        f"baseline {summary.baseline:.4f} ppm, finals "
        f"{', '.join(f'{f:.4f}' for f in summary.finals)}"
    )

    # On the full assignment the reduction is a few percent, not the ~48% the
    # 17-residue subset showed. The bar is set at 1%: low enough not to fail on
    # seed-to-seed variation of ~0.1%, high enough that a collapse to no effect
    # does not pass. It is deliberately not set just under the measured value --
    # a bar fitted to the observation tests nothing.
    assert summary.mean_relative > 0.01, (
        f"Mean CSRMSD reduction {100 * summary.mean_relative:.2f}% is below the expected 1%"
    )

    # And the figures are converged, not truncated: without this a run that
    # simply ran out of steps could be recorded as a small improvement.
    assert max(tail_motions) < 0.01 * summary.baseline, (
        f"loss still moving by {max(tail_motions):.4g} per step over the last 20 steps "
        f"(baseline {summary.baseline:.4f} ppm); 200 steps is not enough"
    )

    # And it is not dominated by which seed was drawn: the spread across seeds
    # must be smaller than the improvement itself.
    assert summary.sd_improvement < summary.mean_improvement, (
        f"CSRMSD improvement is seed-dependent: {summary.mean_improvement:.4f} ppm "
        f"+/- {summary.sd_improvement:.4f} ppm across {summary.n_seeds} seeds"
    )
    # Omega integrity (VALIDATION_ROADMAP section 1.3). Refinement must leave
    # every peptide bond exactly where it found it: `rebuild_backbone` writes the
    # predicted deltas only at the phi and psi indices, and an off-by-one in that
    # mapping would distort the bonds invisibly -- the loss function has no term
    # that would notice.
    omega_before = np.asarray(extract_omega(data["dihedrals"]), dtype=float)
    for seed, omega in zip(BENCHMARK_SEEDS, refined_omega, strict=True):
        shift_deg = np.degrees(np.abs(np.asarray(omega, dtype=float) - omega_before))
        assert shift_deg.max() < 1e-6, (
            f"seed {seed}: refinement moved a peptide bond by up to "
            f"{shift_deg.max():.4g} deg; omega must not change at all"
        )

    # Planarity itself is the starting model's property, not refinement's: this
    # AlphaFold model has 16 of 99 bonds beyond OMEGA_TOLERANCE_DEG, all of them
    # in regions with pLDDT < 70 (worst 78.7 deg). Asserting a blanket 15 deg
    # bound here would fail on the input before refinement ran, so what is
    # asserted is that refinement does not make planarity worse.
    # The assertion above establishes that the refined bonds are the starting
    # model's bonds, so their planarity is too; it is reported rather than
    # re-asserted.
    before_dev = omega_deviations_deg(data["dihedrals"])
    print(
        f"Peptide bonds: worst deviation from planar {before_dev.max():.1f} deg in the "
        f"starting model, {int((before_dev > OMEGA_TOLERANCE_DEG).sum())} of "
        f"{len(before_dev)} beyond {OMEGA_TOLERANCE_DEG:.0f} deg; unchanged by "
        f"refinement on all {len(BENCHMARK_SEEDS)} seeds."
    )
    print("Scientific Benchmark 2KHD: PASSED")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
