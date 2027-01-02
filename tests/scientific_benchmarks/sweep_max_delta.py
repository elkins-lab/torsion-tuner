"""Throwaway: pick max_delta from measured behaviour. Not a test; not for merge."""

import os
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pandas as pd  # type: ignore[import-untyped]
from diff_biophys.nmr.chemical_shifts import predict_ca_shifts

from torsiontuner.data import get_graph_features, load_pdb
from torsiontuner.kinematics import extract_phi_psi, map_res_ids_to_phi_psi, rebuild_backbone
from torsiontuner.model import FineTunerGNN
from torsiontuner.montelione_utils import get_residue_rc_shifts, ramachandran_penalty


def setup(target: str) -> Any:
    d = os.path.join(os.path.dirname(__file__), "data", target)
    shifts = pd.read_csv(os.path.join(d, "shifts.csv"))
    data = load_pdb(os.path.join(d, "starting_model.pdb"))
    feats = get_graph_features(data)
    rc_full = get_residue_rc_shifts(data["res_indices"])
    positions, valid = map_res_ids_to_phi_psi(data["res_ids"], shifts["residue"].to_numpy())
    pos = positions[valid]
    return data, feats, rc_full, pos, jnp.array(shifts["shift"].values)[valid], rc_full[pos + 1]


def evaluate(target: str, max_delta: float, lr: float, n_steps: int) -> None:
    data, (nf, adj, ef), rc_full, pos, targets, rc_sub = setup(target)

    def cs_rmsd(phi: Any, psi: Any) -> Any:
        return jnp.sqrt(jnp.mean((predict_ca_shifts(phi[pos], psi[pos], rc_sub) - targets) ** 2))

    phi0, psi0 = extract_phi_psi(data["dihedrals"])
    initial = float(cs_rmsd(phi0, psi0))

    model = FineTunerGNN(
        node_dim=20, hidden_dim=64, out_dim=2, n_layers=3, key=jr.PRNGKey(42), max_delta=max_delta
    )
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=lr))
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    def loss_fn(model: Any) -> Any:
        deltas = model(nf, adj, ef)
        _, dih = rebuild_backbone(
            data["init_coords"], data["lengths"], data["angles"], data["dihedrals"], deltas
        )
        phi, psi = extract_phi_psi(dih)
        cs = jnp.mean((predict_ca_shifts(phi[pos], psi[pos], rc_sub) - targets) ** 2)
        return 1.0 * cs + 0.1 * ramachandran_penalty(phi, psi) + 0.01 * jnp.mean(deltas**2)

    @eqx.filter_jit
    def step(model: Any, opt_state: Any) -> Any:
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        updates, opt_state = optimizer.update(grads, opt_state, model)
        return eqx.apply_updates(model, updates), opt_state, loss

    losses = []
    for _ in range(n_steps):
        model, opt_state, loss = step(model, opt_state)
        losses.append(float(loss))

    deltas = model(nf, adj, ef)
    _, dih = rebuild_backbone(
        data["init_coords"], data["lengths"], data["angles"], data["dihedrals"], deltas
    )
    phi, psi = extract_phi_psi(dih)
    final = float(cs_rmsd(phi, psi))
    tail = np.array(losses[-20:])
    print(
        f"{target}  max_delta={max_delta:4.2f}  CSRMSD {initial:.4f} -> {final:.4f} "
        f"({100 * (final - initial) / initial:+5.1f}%)  loss {losses[0]:7.2f} -> {losses[-1]:6.3f} "
        f"best {min(losses):6.3f}  tail sd {tail.std():6.4f} range {tail.max() - tail.min():6.4f}  "
        f"max|delta| {float(jnp.max(jnp.abs(deltas))):5.2f}  "
        f"mean|delta| {float(jnp.mean(jnp.abs(deltas))):5.3f} rad"
    )


print("== 2KHD (51 steps, lr 1e-3) -- the target whose improvement we publish")
for md in (0.25, 0.5, 1.0, 2.0, 3.0):
    evaluate("2khd", md, 1e-3, 51)
print("\n== 2RN7 (101 steps, lr 5e-4) -- the target that oscillated")
for md in (0.25, 0.5, 1.0, 2.0, 3.0):
    evaluate("2rn7", md, 5e-4, 101)
print("\n== 2RN7, 300 steps at max_delta 1.0 -- does it stay settled?")
evaluate("2rn7", 1.0, 5e-4, 300)
