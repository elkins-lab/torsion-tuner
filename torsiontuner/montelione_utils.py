import jax.numpy as jnp
from diff_biophys.nmr.chemical_shifts import RANDOM_COIL_CA, predict_ca_shifts
from jax.scipy.special import logsumexp

from torsiontuner.data import RESIDUE_TYPES

# Pre-compute a JAX array for random coil shifts to allow JIT-compatible indexing
_RC_ARRAY = jnp.array([RANDOM_COIL_CA[res] for res in RESIDUE_TYPES])


def _angle_difference(angle: jnp.ndarray, center: float) -> jnp.ndarray:
    """
    Signed difference ``angle - center``, wrapped to [-pi, pi].

    Torsion angles are periodic: without wrapping, an angle just below +pi reads
    as nearly 2*pi away from a center just above -pi, though the two are
    neighbours on the circle. Matches the wrapping in
    ``diff_biophys.nmr.chemical_shifts``.

    The gradient with respect to ``angle`` is 1 almost everywhere, since
    ``jnp.round`` is locally constant, so wrapping adds no gradient hazard.
    """
    diff = angle - center
    wrapped: jnp.ndarray = diff - 2.0 * jnp.pi * jnp.round(diff / (2.0 * jnp.pi))
    return wrapped


def get_residue_rc_shifts(res_indices: jnp.ndarray) -> jnp.ndarray:
    """Map residue indices to their random coil CA shifts."""
    # Use JAX indexing instead of list comprehension
    shifts: jnp.ndarray = _RC_ARRAY[res_indices]
    return shifts


def montelione_loss(
    phi: jnp.ndarray,
    psi: jnp.ndarray,
    target_shifts: jnp.ndarray,
    res_indices: jnp.ndarray,
) -> jnp.ndarray:
    """
    A loss function inspired by the Montelione group's approach of
    validating structures against experimental chemical shifts.
    """
    rc_shifts = get_residue_rc_shifts(res_indices)
    pred_shifts = predict_ca_shifts(phi, psi, rc_shifts)

    # MSE between predicted and experimental CA shifts
    return jnp.mean((pred_shifts - target_shifts) ** 2)


def ramachandran_penalty(phi: jnp.ndarray, psi: jnp.ndarray) -> jnp.ndarray:
    """
    A soft Ramachandran-region penalty used as a backbone geometry regularizer.

    Penalizes phi/psi values that fall far from the three canonical
    favored regions of the Ramachandran plot (alpha-helix, beta-strand,
    and left-handed alpha-helix), using a smooth log-sum-exp potential.

    This is analogous to the Ramachandran term used in programs such as
    CNS and Rosetta (e.g., Engh & Huber torsion potentials), and is
    similar in spirit to the G-factor computed by PROCHECK.

    Note: This is NOT related to the ANSURR validation method (Fowler,
    Sljoka & Williamson, 2020, Nature Commun. 11:6321). ANSURR measures
    agreement between experimental NMR backbone flexibility (RCI) and
    structural rigidity computed by graph-theoretic rigidity theory
    (FIRST algorithm); it cannot be computed from torsion angles alone.

    Torsion angles are periodic, so distances to the region centers are measured
    the short way round the circle: a psi of -175 deg lies 50 deg from the
    beta-strand center at +135 deg, not 310 deg from it.

    Args:
        phi: (N,) backbone phi angles in radians.
        psi: (N,) backbone psi angles in radians.

    Returns:
        Scalar penalty (lower = more geometrically regular backbone).
    """
    # Squared distances to each favored region. These are computed directly
    # rather than as jnp.sqrt(...) ** 2: the gradient of sqrt is infinite at
    # zero, which made the penalty's gradient NaN for a residue sitting exactly
    # on a region center.
    # Alpha-helix region: phi ~ -60 deg (-1.05 rad), psi ~ -45 deg (-0.78 rad)
    alpha_dist_sq = _angle_difference(phi, -1.05) ** 2 + _angle_difference(psi, -0.78) ** 2
    # Beta-strand region: phi ~ -120 deg (-2.09 rad), psi ~ +135 deg (+2.35 rad)
    beta_dist_sq = _angle_difference(phi, -2.09) ** 2 + _angle_difference(psi, 2.35) ** 2
    # Left-handed alpha-helix: phi ~ +60 deg (+1.05 rad), psi ~ +45 deg (+0.78 rad)
    l_alpha_dist_sq = _angle_difference(phi, 1.05) ** 2 + _angle_difference(psi, 0.78) ** 2

    # Soft minimum distance to any favored region via log-sum-exp
    sigma = 0.5
    dist_sq = jnp.stack([alpha_dist_sq, beta_dist_sq, l_alpha_dist_sq], axis=-1)
    penalty = -sigma * logsumexp(-dist_sq / sigma, axis=-1)

    return jnp.mean(penalty)
