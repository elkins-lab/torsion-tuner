"""Throwaway: max_delta with mean aggregation. Not a test; not for merge."""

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


def evaluate(target: str, max_delta: float, lr: float, n_steps: int, clip: bool = False) -> None:
    d = os.path.join(os.path.dirname(__file__), "data", target)
    shifts = pd.read_csv(os.path.join(d, "shifts.csv"))
    data = load_pdb(os.path.join(d, "starting_model.pdb"))
    nf, adj, ef = get_graph_features(data)
    rc_full = get_residue_rc_shifts(data["res_indices"])
    positions, valid = map_res_ids_to_phi_psi(data["res_ids"], shifts["residue"].to_numpy())
    pos = positions[valid]
    targets = jnp.array(shifts["shift"].values)[valid]
    rc_sub = rc_full[pos + 1]

    def cs_rmsd(phi: Any, psi: Any) -> Any:
        return jnp.sqrt(jnp.mean((predict_ca_shifts(phi[pos], psi[pos], rc_sub) - targets) ** 2))

    phi0, psi0 = extract_phi_psi(data["dihedrals"])
    initial = float(cs_rmsd(phi0, psi0))

    model = FineTunerGNN(20, 64, 2, 3, jr.PRNGKey(42), max_delta=max_delta)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lr)) if clip else optax.adamw(lr)
    opt_state = opt.init(eqx.filter(model, eqx.is_array))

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
        updates, opt_state = opt.update(grads, opt_state, model)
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
    absd = np.abs(np.array(deltas))
    pinned = float(np.mean(absd > 0.99 * max_delta))
    # How much the loss still moves late on: zero means training has stopped.
    late_motion = float(np.mean(np.abs(np.diff(losses[-20:]))))
    print(
        f"{target} md={max_delta:4.2f} lr={lr:g}{' clip' if clip else '     '} "
        f"CSRMSD {initial:.4f}->{final:.4f} ({100 * (final - initial) / initial:+5.1f}%) "
        f"loss {losses[0]:6.3f}->{losses[-1]:6.3f} best {min(losses):6.3f} "
        f"tail sd {tail.std():7.4f} | mean|d| {absd.mean():5.3f} max|d| {absd.max():5.3f} "
        f"pinned {100 * pinned:5.1f}% step-to-step {late_motion:.2e}"
    )


print("== 2KHD (51 steps, lr 1e-3, as the benchmark runs it)")
for md in (0.5, 1.0, 2.0):
    evaluate("2khd", md, 1e-3, 51)
print("\n== 2RN7 (101 steps, lr 5e-4 + clip, as the benchmark runs it)")
for md in (0.5, 1.0, 2.0):
    evaluate("2rn7", md, 5e-4, 101, clip=True)
print("\n== longer / higher lr checks at md=1.0")
evaluate("2khd", 1.0, 1e-3, 200)
evaluate("2khd", 1.0, 5e-3, 51)
evaluate("2rn7", 1.0, 5e-4, 300, clip=True)
