import biotite.structure as stripe
import biotite.structure.io as stripeio
import jax.numpy as jnp
import numpy as np

from torsiontuner.data import load_pdb
from torsiontuner.kinematics import extract_phi_psi, rebuild_backbone


def test_kinematics_reconstruction() -> None:
    # 1. Load the test helix
    data = load_pdb("test_helix.pdb")
    coords = data["coords"]
    n_residues = len(data["res_indices"])

    # 2. No deltas
    deltas = jnp.zeros((n_residues, 2))

    # 3. Reconstruct
    refined_coords, _ = rebuild_backbone(
        data["init_coords"], data["lengths"], data["angles"], data["dihedrals"], deltas
    )

    # 4. Check if reconstructed coords match original
    # Note: NeRF might have very slight numerical differences
    max_diff = jnp.max(jnp.abs(refined_coords - coords))
    print(f"Max difference between original and reconstructed: {max_diff:.6e}")

    assert max_diff < 1e-4, f"Reconstruction failed, max diff: {max_diff}"
    print("Kinematics reconstruction test passed!")


def test_phi_psi_pairing_matches_biotite() -> None:
    """
    Regression test: extract_phi_psi must return phi and psi of the *same*
    residue.

    Slicing the dihedral array as [2::3] and [0::3] (as the code did before)
    yields phi_i+1 paired with psi_i -- a one-residue offset that silently
    feeds mismatched torsion pairs to the chemical-shift predictor and the
    Ramachandran penalty. Biotite's own backbone dihedral assignment is the
    reference here.
    """
    struct = stripeio.load_structure("test_helix.pdb")
    if isinstance(struct, stripe.AtomArrayStack):
        struct = struct[0]
    phi_ref, psi_ref, _ = stripe.dihedral_backbone(struct)

    data = load_pdb("test_helix.pdb")
    n_residues = len(data["res_indices"])
    phi, psi = extract_phi_psi(data["dihedrals"])

    # Both angles are defined only for residues 2..N-1.
    assert phi.shape == (n_residues - 2,)
    assert psi.shape == (n_residues - 2,)

    # Element j is residue j + 2 (1-indexed), i.e. reference index j + 1.
    np.testing.assert_allclose(np.asarray(phi), phi_ref[1 : n_residues - 1], atol=1e-4)
    np.testing.assert_allclose(np.asarray(psi), psi_ref[1 : n_residues - 1], atol=1e-4)


if __name__ == "__main__":
    test_kinematics_reconstruction()
    test_phi_psi_pairing_matches_biotite()
