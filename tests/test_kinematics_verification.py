import biotite.structure as stripe
import biotite.structure.io as stripeio
import jax.numpy as jnp
import numpy as np

from torsiontuner.data import load_pdb
from torsiontuner.kinematics import extract_phi_psi, map_res_ids_to_phi_psi, rebuild_backbone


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


def test_map_res_ids_contiguous_numbering() -> None:
    """With a chain numbered from 1, the mapping matches the old `number - 2`."""
    res_ids = np.arange(1, 11)
    positions, valid = map_res_ids_to_phi_psi(res_ids, np.arange(1, 11))

    # Residues 2..9 have both angles; 1 and 10 are the termini.
    assert list(np.arange(1, 11)[valid]) == list(range(2, 10))
    assert list(positions[valid]) == list(range(8))


def test_map_res_ids_offset_numbering() -> None:
    """A chain numbered from 101: arithmetic on the residue number is nonsense here."""
    res_ids = np.arange(101, 111)
    targets = np.array([101, 105, 110, 999])
    positions, valid = map_res_ids_to_phi_psi(res_ids, targets)

    # 101 is the first residue, 110 the last, 999 is absent.
    assert list(targets[valid]) == [105]
    assert list(positions[valid]) == [3]


def test_map_res_ids_with_gaps() -> None:
    """Numbering with a gap: positions follow the chain, not the numbers."""
    res_ids = np.array([1, 2, 5, 6, 7])
    targets = np.array([2, 5, 6, 7])
    positions, valid = map_res_ids_to_phi_psi(res_ids, targets)

    assert list(targets[valid]) == [2, 5, 6]  # 7 is the last residue
    assert list(positions[valid]) == [0, 1, 2]
    # The arithmetic this replaces would have indexed 0, 3, 4, 5.
    assert list(targets - 2) != list(positions)


def test_map_res_ids_duplicate_numbers() -> None:
    """Insertion codes repeat a residue number; the first occurrence wins."""
    res_ids = np.array([51, 52, 52, 53])
    positions, valid = map_res_ids_to_phi_psi(res_ids, np.array([52]))

    assert list(valid) == [True]
    assert list(positions[valid]) == [0]  # chain position 1 -> phi/psi index 0


def test_map_res_ids_alignment_matches_loaded_chain() -> None:
    """End to end on the test helix: every interior residue resolves."""
    data = load_pdb("test_helix.pdb")
    res_ids = data["res_ids"]
    phi, psi = extract_phi_psi(data["dihedrals"])

    positions, valid = map_res_ids_to_phi_psi(res_ids, res_ids)

    assert int(valid.sum()) == len(res_ids) - 2 == phi.shape[0]
    # Every resolved position is a real index into the phi/psi arrays.
    assert positions[valid].min() == 0
    assert positions[valid].max() == phi.shape[0] - 1
    assert psi.shape[0] == phi.shape[0]


if __name__ == "__main__":
    test_kinematics_reconstruction()
    test_phi_psi_pairing_matches_biotite()
