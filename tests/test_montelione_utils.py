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


def test_ramachandran_penalty_is_periodic() -> None:
    """
    Adding a full turn to phi or psi must not change the penalty.

    Distances to the region centers were measured linearly, so an angle just
    below +pi read as nearly 2*pi away from a center just above -pi even though
    the two are neighbours on the circle.
    """
    phi = jnp.array([-2.0, 0.4, 3.0])
    psi = jnp.array([2.3, -1.2, -3.1])

    base = ramachandran_penalty(phi, psi)
    assert jnp.allclose(base, ramachandran_penalty(phi + 2 * jnp.pi, psi), atol=1e-5)
    assert jnp.allclose(base, ramachandran_penalty(phi, psi - 2 * jnp.pi), atol=1e-5)


def test_ramachandran_penalty_wraps_near_pi() -> None:
    """
    A psi of -175 deg is 50 deg from the beta-strand center at +135 deg, so it
    should score close to a psi of +175 deg, which is 40 deg from it.
    """
    phi = jnp.array([-2.09])  # beta-strand phi
    just_below_pi = ramachandran_penalty(phi, jnp.array([jnp.pi - 0.09]))  # +175 deg
    just_above_minus_pi = ramachandran_penalty(phi, jnp.array([-jnp.pi + 0.09]))  # -175 deg

    # Both sit a few tenths of a radian from the beta center, the short way round.
    assert abs(float(just_below_pi) - float(just_above_minus_pi)) < 0.2

    # And both are better than a genuinely disallowed psi the same linear
    # distance from the center but not near the wrap.
    disallowed = ramachandran_penalty(phi, jnp.array([0.0]))
    assert just_above_minus_pi < disallowed


def test_ramachandran_penalty_gradient_finite_at_wrap() -> None:
    """Wrapping must not introduce a NaN gradient at the +/-pi boundary."""
    grad_fn = jax.grad(lambda angles: ramachandran_penalty(angles[0], angles[1]))
    for psi in (float(jnp.pi), -float(jnp.pi), 0.0):
        grads = grad_fn(jnp.array([[-2.09], [psi]]))
        assert jnp.all(jnp.isfinite(grads)), f"non-finite gradient at psi={psi}: {grads}"
