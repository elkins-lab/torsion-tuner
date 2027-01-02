import argparse
from dataclasses import dataclass
from pathlib import Path

import biotite.structure as stripe
import biotite.structure.io.pdb as pdb
import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
from diff_biophys.nmr.chemical_shifts import predict_ca_shifts
from diff_biophys.saxs import debye_saxs

from torsiontuner.data import RESIDUE_TYPES, get_graph_features, load_pdb
from torsiontuner.kinematics import (
    OMEGA_TOLERANCE_DEG,
    describe_nonplanar_omega,
    extract_omega,
    extract_phi_psi,
    find_nonplanar_omega,
    omega_deviations_deg,
    rebuild_backbone,
)
from torsiontuner.model import DEFAULT_MAX_DELTA, FineTunerGNN
from torsiontuner.montelione_utils import (
    get_residue_rc_shifts,
    montelione_loss,
    ramachandran_penalty,
)

DEFAULT_PDB_PATH = "test_helix.pdb"
DEFAULT_OUTPUT_PATH = "refined_helix.pdb"


@dataclass
class Config:
    """
    Configuration for the structural refinement training process.

    Attributes:
        learning_rate: Learning rate for the AdamW optimizer.
        n_steps: Number of training iterations.
        hidden_dim: Hidden dimension size for the GNN layers.
        n_layers: Number of GNN layers.
        w_saxs: Weight for the SAXS loss term.
        w_nmr: Weight for the NMR (chemical shift) loss term.
        w_rama: Weight for the Ramachandran geometry regularization term.
        w_reg: Weight for the regularization loss term.
        max_delta: Largest torsion adjustment the model may predict, in radians.
    """

    learning_rate: float = 5e-4
    n_steps: int = 101
    hidden_dim: int = 64
    n_layers: int = 3
    w_saxs: float = 1.0
    w_nmr: float = 0.1
    w_rama: float = 0.05
    w_reg: float = 0.01
    saxs_q_min: float = 0.01
    saxs_q_max: float = 0.5
    saxs_q_points: int = 50
    max_delta: float = DEFAULT_MAX_DELTA


def train(
    config: Config | None = None,
    pdb_path: str | Path = DEFAULT_PDB_PATH,
    output_path: str | Path | None = DEFAULT_OUTPUT_PATH,
    chain: str | None = None,
) -> "FineTunerGNN":
    """
    Execute the structural refinement training loop.

    This function loads a starting PDB, simulates experimental data (SAXS and NMR),
    and trains a GNN to predict torsional adjustments that minimize the
    multi-objective loss.

    Args:
        config: A Config instance containing hyperparameters.
        pdb_path: Starting structure to refine.
        output_path: Where to write the refined structure; pass None to return
            the trained model without writing a file.
        chain: Chain ID to refine, for a structure holding more than one chain.

    Returns:
        The trained FineTunerGNN model.
    """
    if config is None:
        config = Config()
    # 1. Load data
    data = load_pdb(str(pdb_path), chain=chain)
    node_features, adj, edge_features = get_graph_features(data)
    res_indices = data["res_indices"]

    # Target: let's say we want to recover the original coordinates (mocking SAXS)
    # Generate synthetic SAXS target from "true" data
    q_values = jnp.linspace(config.saxs_q_min, config.saxs_q_max, config.saxs_q_points)

    # Form factors based on elements (atomic numbers as a crude approximation)
    element_map = {"C": 6.0, "N": 7.0, "O": 8.0, "S": 16.0}
    atom_charges = jnp.array([element_map.get(el, 6.0) for el in data["elements"]])
    form_factors = atom_charges[:, None] * jnp.ones((1, len(q_values)))

    target_saxs = debye_saxs(data["coords"], q_values, form_factors)

    # Target Chemical Shifts (mocking from true dihedrals).
    # extract_phi_psi covers residues 2..N-1, so the per-residue arrays are
    # sliced to match with [1:-1].
    true_phi, true_psi = extract_phi_psi(data["dihedrals"])
    rc_shifts = get_residue_rc_shifts(res_indices)
    target_shifts = predict_ca_shifts(true_phi, true_psi, rc_shifts[1:-1])

    # 2. Initialize Model
    key = jr.PRNGKey(42)
    model_key, train_key = jr.split(key)
    model = FineTunerGNN(
        node_dim=20,  # Residue types
        hidden_dim=config.hidden_dim,
        out_dim=2,  # delta_phi, delta_psi
        n_layers=config.n_layers,
        key=model_key,
        max_delta=config.max_delta,
    )

    # 3. Optimizer with gradient clipping
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=config.learning_rate)
    )
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    # 4. Loss Function
    def loss_fn(  # type: ignore[no-untyped-def]
        model: FineTunerGNN,
        node_features,
        adj,
        edge_features,
        init_coords,
        lengths,
        angles,
        dihedrals,
        res_indices,
        target_saxs,
        target_shifts,
        q_values,
        form_factors,
    ) -> jnp.ndarray:
        # Predict deltas
        deltas = model(node_features, adj, edge_features)

        # Reconstruct
        refined_coords, updated_dihedrals = rebuild_backbone(
            init_coords, lengths, angles, dihedrals, deltas
        )

        # Calculate SAXS
        pred_saxs = debye_saxs(refined_coords, q_values, form_factors)

        # Normalize intensities for loss
        scale = jnp.max(target_saxs)
        saxs_loss = jnp.mean(((pred_saxs - target_saxs) / scale) ** 2)

        # NMR Loss (Chemical Shifts), on residues 2..N-1
        pred_phi, pred_psi = extract_phi_psi(updated_dihedrals)
        nmr_loss = montelione_loss(pred_phi, pred_psi, target_shifts, res_indices[1:-1])

        # Ramachandran geometry regularization
        rama_loss = ramachandran_penalty(pred_phi, pred_psi)

        # Regularization: keep deltas small
        reg_loss = jnp.mean(deltas**2)

        total_loss = (
            config.w_saxs * saxs_loss
            + config.w_nmr * nmr_loss
            + config.w_rama * rama_loss
            + config.w_reg * reg_loss
        )
        return total_loss

    @eqx.filter_jit
    def make_step(  # type: ignore[no-untyped-def]
        model: FineTunerGNN,
        opt_state,
        node_features,
        adj,
        edge_features,
        init_coords,
        lengths,
        angles,
        dihedrals,
        res_indices,
        target_saxs,
        target_shifts,
        q_values,
        form_factors,
    ) -> tuple[FineTunerGNN, object, jnp.ndarray]:
        loss, grads = eqx.filter_value_and_grad(loss_fn)(
            model,
            node_features,
            adj,
            edge_features,
            init_coords,
            lengths,
            angles,
            dihedrals,
            res_indices,
            target_saxs,
            target_shifts,
            q_values,
            form_factors,
        )
        updates, opt_state = optimizer.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    # 5. Training Loop
    print(f"Starting training for {config.n_steps} steps...")
    for step in range(config.n_steps):
        model, opt_state, loss = make_step(
            model,
            opt_state,
            node_features,
            adj,
            edge_features,
            data["init_coords"],
            data["lengths"],
            data["angles"],
            data["dihedrals"],
            data["res_indices"],
            target_saxs,
            target_shifts,
            q_values,
            form_factors,
        )
        if step % 10 == 0:
            print(f"Step {step}, Loss: {loss:.6f}")

    print("Training complete.")

    if output_path is None:
        return model

    # Save final structure
    final_deltas = model(node_features, adj, edge_features)
    final_coords, final_dihedrals = rebuild_backbone(
        data["init_coords"],
        data["lengths"],
        data["angles"],
        data["dihedrals"],
        final_deltas,
    )

    # Omega integrity (VALIDATION_ROADMAP section 1.3). Two separate things are
    # worth checking, and only the first is ours to guarantee.
    #
    # First: refinement must not touch the peptide bonds at all. `rebuild_backbone`
    # adds the predicted deltas only at the phi and psi indices, so omega should
    # come out bit-for-bit unchanged; if it does not, the index mapping is wrong
    # and the structure is being distorted in a way the loss cannot see. That is a
    # bug in this package, so it raises.
    omega_before = np.asarray(extract_omega(data["dihedrals"]), dtype=float)
    omega_after = np.asarray(extract_omega(final_dihedrals), dtype=float)
    omega_shift = np.degrees(np.abs(omega_after - omega_before))
    if omega_shift.max() > 1e-6:
        worst = int(np.argmax(omega_shift))
        raise RuntimeError(
            "refinement modified a peptide bond, which it must never do: omega of "
            f"residue {worst + 1} moved by {omega_shift[worst]:.4g} deg. The phi/psi "
            "index mapping in rebuild_backbone is wrong."
        )

    # Second: whether the bonds are planar at all is a property of the starting
    # model, which this package preserves rather than fixes. A warning is the
    # honest response -- refusing to write the structure out would discard work
    # over a defect in the input. Note that AlphaFold models are often
    # non-planar in their low-confidence regions.
    offenders = find_nonplanar_omega(final_dihedrals, data["res_indices"])
    deviations = omega_deviations_deg(final_dihedrals)
    if offenders:
        # Report the worst figure on the same basis the offenders were judged on:
        # `find_nonplanar_omega` measures against trans alone away from prolines,
        # while `omega_deviations_deg` takes the nearer of trans and cis, so the
        # two disagree for a bond near cis and quoting both would mislead.
        worst_deviation = max(deviation for _, _, deviation in offenders)
        print(
            f"Warning: {len(offenders)} of {len(deviations)} peptide bonds in "
            f"{pdb_path} sit more than {OMEGA_TOLERANCE_DEG:.0f} deg from planar, "
            f"worst {worst_deviation:.1f} deg. Refinement preserves omega exactly, so this "
            f"comes from the starting model: {describe_nonplanar_omega(offenders)}."
        )
    elif len(deviations):
        print(
            f"Peptide bonds: all {len(deviations)} planar within "
            f"{OMEGA_TOLERANCE_DEG:.0f} deg (worst {deviations.max():.1f} deg)."
        )

    # Create Biotite structure from final_coords, keeping the chain ID and
    # residue numbering of the starting model so the refined structure can still
    # be compared against data keyed by residue number.
    atoms = []
    res_indices = data["res_indices"]
    res_ids = data["res_ids"]
    chain_id = data["chain_id"] or "A"
    # We need to map residue indices back to names for the PDB
    idx_to_res = dict(enumerate(RESIDUE_TYPES))

    for i in range(len(res_indices)):
        res_name = idx_to_res.get(int(res_indices[i]), "ALA")
        for j, name in enumerate(["N", "CA", "C"]):
            idx = i * 3 + j
            atom = stripe.Atom(
                coord=np.array(final_coords[idx]),
                chain_id=chain_id,
                res_id=int(res_ids[i]),
                res_name=res_name,
                atom_name=name,
                element="C" if name != "N" else "N",
            )
            atoms.append(atom)

    final_struct = stripe.array(atoms)
    pdb_file = pdb.PDBFile()
    pdb_file.set_structure(final_struct)
    pdb_file.write(str(output_path))
    print(f"Saved {output_path}")

    return model


def main() -> None:
    """Command line entry point: `python -m torsiontuner.train`."""
    parser = argparse.ArgumentParser(
        description="Refine a protein backbone against simulated SAXS and NMR data."
    )
    parser.add_argument(
        "--pdb", default=DEFAULT_PDB_PATH, help=f"starting structure (default: {DEFAULT_PDB_PATH})"
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help=f"where to write the refined structure (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--chain", default=None, help="chain ID to refine, for a multi-chain structure"
    )
    parser.add_argument(
        "--steps", type=int, default=None, help="number of training steps (overrides the default)"
    )
    args = parser.parse_args()

    config = Config()
    if args.steps is not None:
        config.n_steps = args.steps

    train(config, pdb_path=args.pdb, output_path=args.output, chain=args.chain)


if __name__ == "__main__":
    main()
