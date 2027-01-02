"""Throwaway diagnostic for the 2RN7 loss oscillation. Not a test; not for merge."""

import os
from typing import Any

import equinox as eqx
import jax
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

data_dir = os.path.join(os.path.dirname(__file__), "data", "2rn7")
shift_data = pd.read_csv(os.path.join(data_dir, "shifts.csv"))
data = load_pdb(os.path.join(data_dir, "starting_model.pdb"))
node_features, adj, edge_features = get_graph_features(data)
rc_full = get_residue_rc_shifts(data["res_indices"])
positions, valid = map_res_ids_to_phi_psi(data["res_ids"], shift_data["residue"].to_numpy())
pos = positions[valid]
targets = jnp.array(shift_data["shift"].values)[valid]
rc_sub = rc_full[pos + 1]

print(f"residues={len(data['res_indices'])}  shifts={len(pos)}")
print(f"adjacency: mean degree {float(jnp.sum(adj) / adj.shape[0]):.1f} of {adj.shape[0]} nodes")


def components(model: Any) -> tuple:
    deltas = model(node_features, adj, edge_features)
    _, dih = rebuild_backbone(
        data["init_coords"], data["lengths"], data["angles"], data["dihedrals"], deltas
    )
    phi, psi = extract_phi_psi(dih)
    cs = jnp.mean((predict_ca_shifts(phi[pos], psi[pos], rc_sub) - targets) ** 2)
    rama = ramachandran_penalty(phi, psi)
    reg = jnp.mean(deltas**2)
    return cs, rama, reg, deltas


def loss_fn(model: Any) -> Any:
    cs, rama, reg, _ = components(model)
    return 1.0 * cs + 0.1 * rama + 0.01 * reg


def run(lr: float, n_steps: int, optimizer: Any = None, label: str = "") -> tuple:
    key = jr.PRNGKey(42)
    model = FineTunerGNN(node_dim=20, hidden_dim=64, out_dim=2, n_layers=3, key=key)
    if optimizer is None:
        optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=lr))
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def step(model: Any, opt_state: Any) -> tuple:
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        gnorm = optax.global_norm(eqx.filter(grads, eqx.is_array))
        updates, opt_state = optimizer.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss, gnorm

    losses, gnorms, maxdeltas = [], [], []
    for _ in range(n_steps):
        model, opt_state, loss, gnorm = step(model, opt_state)
        losses.append(float(loss))
        gnorms.append(float(gnorm))
        maxdeltas.append(float(jnp.max(jnp.abs(components(model)[3]))))

    tail = np.array(losses[-20:])
    cs, rama, reg, deltas = components(model)
    print(
        f"{label or f'lr={lr:g}':28s} step0={losses[0]:8.2f} best={min(losses):7.3f} "
        f"final={losses[-1]:7.3f} tail20 mean={tail.mean():6.3f} sd={tail.std():6.3f} "
        f"range={tail.max() - tail.min():6.3f} | cs={float(cs):6.3f} rama={float(rama):6.3f} "
        f"reg={float(reg):7.3f} max|delta|={float(jnp.max(jnp.abs(deltas))):6.2f} rad "
        f"gradnorm tail={np.mean(gnorms[-20:]):7.3f}"
    )
    return losses, maxdeltas


print("\n--- per-step trace, current settings (lr 5e-4, clip 1.0, adamw), steps 80-100")
losses, maxdeltas = run(5e-4, 101, label="lr=5e-4 (current)")
for i in range(80, 101):
    print(f"   step {i:3d}  loss {losses[i]:8.3f}   max|delta| {maxdeltas[i]:6.2f} rad")

print("\n--- learning rate sweep, 101 steps")
for lr in (5e-4, 2e-4, 1e-4, 5e-5, 2e-5):
    run(lr, 101)

print("\n--- longer runs")
for lr, n in ((5e-4, 300), (1e-4, 300), (5e-5, 300)):
    run(lr, n, label=f"lr={lr:g}, {n} steps")

print("\n--- optimizer variants at lr 1e-4, 200 steps")
run(
    1e-4,
    200,
    optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-4)),
    label="adam (no decay)",
)
run(1e-4, 200, optax.adamw(1e-4), label="adamw, no clipping")
run(
    1e-4,
    200,
    optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.cosine_decay_schedule(1e-4, 200)),
    ),
    label="adamw + cosine decay",
)
print(f"\njax {jax.__version__}")
