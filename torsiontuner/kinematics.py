import jax.numpy as jnp
import numpy as np
from diff_biophys.geometry import chain_nerf

# Layout of the backbone dihedral array produced by ``compute_dihedrals`` on an
# (N, CA, C) x N_residues coordinate array. Dihedral k spans atoms k..k+3, so:
#
#   index 3(i-1) - 1 = phi_i    (C_{i-1}, N_i,  CA_i, C_i)
#   index 3(i-1)     = psi_i    (N_i,    CA_i,  C_i,  N_{i+1})
#   index 3(i-1) + 1 = omega_i  (CA_i,   C_i,   N_{i+1}, CA_{i+1})
#
# phi_1 and psi_N are therefore undefined: the first residue has no preceding
# carbonyl carbon and the last has no following amide nitrogen.


def extract_phi_psi(dihedrals: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Extract matched (phi, psi) pairs from a backbone dihedral array.

    Only residues 2..N-1 have both angles defined, so both returned arrays
    cover exactly those residues: element ``j`` is residue ``j + 2``
    (1-indexed), i.e. index ``j + 1`` into the per-residue arrays returned by
    :func:`torsiontuner.data.load_pdb`.

    Args:
        dihedrals: (3 * N_residues - 3,) backbone dihedrals in radians,
            ordered as produced by ``diff_biophys.geometry.compute_dihedrals``.

    Returns:
        A tuple ``(phi, psi)``, each of shape (N_residues - 2,), aligned
        residue-by-residue.
    """
    psi = dihedrals[3::3]  # psi_2 .. psi_{N-1}
    phi = dihedrals[2::3][: psi.shape[0]]  # phi_2 .. phi_{N-1}
    return phi, psi


def map_res_ids_to_phi_psi(
    res_ids: np.ndarray, target_res_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Map PDB residue numbers onto positions in :func:`extract_phi_psi` output.

    Experimental data (chemical shifts, for instance) is keyed by the residue
    numbers written in the PDB, which need not start at 1 and need not be
    contiguous. This resolves those numbers against the residues actually
    loaded, rather than assuming ``position = residue_number - 2``.

    If a residue number appears more than once in the chain, as with insertion
    codes 52 and 52A, the first occurrence is used.

    Args:
        res_ids: (N_residues,) residue numbers of the loaded chain, in order,
            as returned by :func:`torsiontuner.data.load_pdb` under ``res_ids``.
        target_res_ids: (M,) residue numbers the experimental data refers to.

    Returns:
        A tuple ``(positions, valid)``, both of shape (M,). ``valid`` marks the
        target residues that are present in the chain *and* have both phi and
        psi defined, i.e. that are neither the first nor the last residue.
        ``positions`` indexes the phi/psi arrays; only entries where ``valid``
        is true are meaningful, so use ``positions[valid]``.
    """
    res_ids = np.asarray(res_ids)
    target_res_ids = np.asarray(target_res_ids)

    position_of: dict[int, int] = {}
    for position, res_id in enumerate(res_ids):
        position_of.setdefault(int(res_id), position)

    chain_positions = np.array([position_of.get(int(r), -1) for r in target_res_ids], dtype=int)
    # phi/psi cover residues 2..N-1, i.e. chain positions 1..N-2.
    valid = (chain_positions >= 1) & (chain_positions <= len(res_ids) - 2)
    return chain_positions - 1, valid


def rebuild_backbone(
    init_coords: jnp.ndarray,
    initial_lengths: jnp.ndarray,
    initial_angles: jnp.ndarray,
    initial_dihedrals: jnp.ndarray,
    delta_phi_psi: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Rebuild backbone coordinates from initial state and predicted deltas.

    Args:
        init_coords: (3, 3) - N1, CA1, C1
        initial_lengths: (N_atoms - 1,) - all consecutive bond lengths
        initial_angles: (N_atoms - 2,) - all consecutive bond angles
        initial_dihedrals: (N_atoms - 3,) - all consecutive dihedrals
        delta_phi_psi: (N_residues, 2) - [delta_phi, delta_psi]

    Returns:
        A tuple of ((N_atoms, 3) coordinates, (N_atoms - 3,) updated dihedrals).
    """
    n_residues = delta_phi_psi.shape[0]

    # Copy initial dihedrals to avoid in-place (not an issue in JAX but for clarity)
    updated_dihedrals = jnp.array(initial_dihedrals)

    # Map deltas to the dihedrals array
    # dihedrals[0] = psi1
    # dihedrals[1] = omega1 (fixed)
    # dihedrals[2] = phi2
    # dihedrals[3] = psi2
    # ...

    # Update psis: residue i (1-indexed) -> index 3(i-1)
    # delta_phi_psi[i-1, 1] is delta_psi_i
    # We'll use vmap or simple slice addition

    # PSI updates (residues 1 to N-1)
    psi_indices = jnp.arange(0, 3 * (n_residues - 1), 3)
    updated_dihedrals = updated_dihedrals.at[psi_indices].add(delta_phi_psi[:-1, 1])

    # PHI updates (residues 2 to N)
    phi_indices = jnp.arange(2, 3 * (n_residues - 1), 3)
    updated_dihedrals = updated_dihedrals.at[phi_indices].add(delta_phi_psi[1:, 0])

    # Reconstruct
    # initial_lengths is (N-1,), we need [2:] for atoms 4..N
    # initial_angles is (N-2,), we need [1:] for atoms 4..N
    coords = chain_nerf(init_coords, initial_lengths[2:], initial_angles[1:], updated_dihedrals)
    return coords, updated_dihedrals
