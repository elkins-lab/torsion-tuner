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
    A psi of -175 deg is 50 deg from the beta-strand center at +135 deg, going
    the short way round, and must be scored as such.

    Measured linearly it read as 310 deg away and scored 6.234, worse than a psi
    of 0 in the middle of the disallowed region (1.690). Wrapped it scores 0.780.
    """
    phi = jnp.array([-2.09])  # beta-strand phi
    near_plus_pi = float(ramachandran_penalty(phi, jnp.array([3.05])))  # ~ +175 deg
    near_minus_pi = float(ramachandran_penalty(phi, jnp.array([-3.05])))  # ~ -175 deg
    disallowed = float(ramachandran_penalty(phi, jnp.array([0.0])))

    # -175 deg is close to the beta region, so its penalty stays small. This is
    # the assertion the linear measure fails: it scored 6.234 here.
    assert near_minus_pi < 1.0

    # +175 deg is 40 deg from the center against 50 deg, so it scores a little
    # better -- the two differ by the 10 deg between them, not by the 270 deg
    # that measuring the long way round implied (a gap of 5.745).
    assert near_plus_pi < near_minus_pi
    assert near_minus_pi - near_plus_pi < 0.5

    # Both beat a psi sitting in the middle of the disallowed region.
    assert near_minus_pi < disallowed


def test_ramachandran_penalty_gradient_finite_at_wrap() -> None:
    """Wrapping must not introduce a NaN gradient at the +/-pi boundary."""
    grad_fn = jax.grad(lambda angles: ramachandran_penalty(angles[0], angles[1]))
    for psi in (float(jnp.pi), -float(jnp.pi), 0.0):
        grads = grad_fn(jnp.array([[-2.09], [psi]]))
        assert jnp.all(jnp.isfinite(grads)), f"non-finite gradient at psi={psi}: {grads}"
