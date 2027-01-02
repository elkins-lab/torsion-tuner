import jax
import jax.numpy as jnp

from torsiontuner.montelione_utils import (
    get_residue_rc_shifts,
    montelione_loss,
    ramachandran_penalty,
)


def test_get_residue_rc_shifts() -> None:
    res_indices = jnp.array([0, 1, 2])  # ALA, ARG, ASN
    shifts = get_residue_rc_shifts(res_indices)
    assert shifts.shape == (3,)
    assert not jnp.any(jnp.isnan(shifts))


def test_montelione_loss() -> None:
    n_res = 10
    phi = jnp.zeros(n_res)
    psi = jnp.zeros(n_res)
    target_shifts = jnp.zeros(n_res)
    res_indices = jnp.zeros(n_res, dtype=jnp.int32)

    loss = montelione_loss(phi, psi, target_shifts, res_indices)
    assert loss >= 0
    assert not jnp.isnan(loss)


def test_ramachandran_penalty() -> None:
    n_res = 5
    phi = jnp.array([-1.05] * n_res)  # Near Alpha region
    psi = jnp.array([-0.78] * n_res)

    loss_favorable = ramachandran_penalty(phi, psi)

    phi_bad = jnp.array([1.0] * n_res)  # Typically unfavorable
    psi_bad = jnp.array([1.0] * n_res)
    loss_unfavorable = ramachandran_penalty(phi_bad, psi_bad)

    # Lower is better in this proxy implementation (penalty)
    assert loss_favorable < loss_unfavorable


def test_ramachandran_penalty_gradient_is_finite_at_region_center() -> None:
    """
    Regression test: the penalty must stay differentiable on a region center.

    Squaring a jnp.sqrt(...) distance made the gradient NaN exactly at the
    alpha/beta/left-alpha centers, because the gradient of sqrt is infinite at
    zero. The penalty is now built from squared distances directly.
    """
    grad_fn = jax.grad(lambda angles: ramachandran_penalty(angles[0], angles[1]))

    for center in [(-1.05, -0.78), (-2.09, 2.35), (1.05, 0.78)]:
        angles = jnp.array([[center[0]], [center[1]]])
        grads = grad_fn(angles)
        assert jnp.all(jnp.isfinite(grads)), f"non-finite gradient at {center}: {grads}"
