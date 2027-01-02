import biotite.structure as stripe
import biotite.structure.io as stripeio
import jax.numpy as jnp
import numpy as np
import pytest

from torsiontuner.data import RESIDUE_MAP, load_pdb
from torsiontuner.kinematics import (
    OMEGA_TOLERANCE_DEG,
    describe_nonplanar_omega,
    extract_omega,
    extract_phi_psi,
    find_nonplanar_omega,
    map_res_ids_to_phi_psi,
    omega_deviations_deg,
    rebuild_backbone,
)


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


# ── Omega integrity (VALIDATION_ROADMAP section 1.3) ─────────────────────────


def _dihedrals_with_omega(omega_deg: list[float]) -> jnp.ndarray:
    """Build a dihedral array for len(omega_deg) + 1 residues with given omegas.

    Layout is [psi_1, omega_1, phi_2, psi_2, omega_2, ...], so omega sits at
    index 1 + 3j. The phi/psi slots are filled with alpha-helical values to make
    sure the omega helpers read only their own slots.
    """
    n_bonds = len(omega_deg)
    values = np.zeros(3 * (n_bonds + 1) - 3)
    values[0::3] = -0.78  # psi
    values[2::3] = -1.05  # phi
    for j, deg in enumerate(omega_deg):
        values[1 + 3 * j] = np.radians(deg)
    return jnp.asarray(values)


def test_extract_omega_matches_biotite() -> None:
    """extract_omega must read the peptide-bond slot, not a phi or psi slot."""
    struct = stripeio.load_structure("test_helix.pdb")
    if isinstance(struct, stripe.AtomArrayStack):
        struct = struct[0]
    _, _, omega_ref = stripe.dihedral_backbone(struct)

    data = load_pdb("test_helix.pdb")
    n_residues = len(data["res_indices"])
    omega = extract_omega(data["dihedrals"])

    # One bond per residue except the last, which has nothing following it.
    assert omega.shape == (n_residues - 1,)
    # Biotite's omega_i is the bond leaving residue i, with the last undefined.
    np.testing.assert_allclose(np.asarray(omega), omega_ref[: n_residues - 1], atol=1e-4)


# JAX arrays are float32 by default, so an angle that has been through
# `radians` and back carries roughly 5e-6 degrees of rounding error. These
# tests are about which planar state is chosen and which way round the circle
# the distance is measured, so 1e-4 -- the tolerance the phi/psi comparison
# above uses -- is far tighter than they need.
_OMEGA_ATOL_DEG = 1e-4


def test_omega_deviation_accepts_both_planar_states() -> None:
    """Trans and cis are both planar; +180 and -180 are the same bond."""
    deviations = omega_deviations_deg(_dihedrals_with_omega([180.0, -180.0, 0.0]))
    np.testing.assert_allclose(deviations, [0.0, 0.0, 0.0], atol=_OMEGA_ATOL_DEG)


def test_omega_deviation_measures_the_short_way_round() -> None:
    """+179 and -179 are both one degree from trans, not 359 apart."""
    deviations = omega_deviations_deg(_dihedrals_with_omega([179.0, -179.0]))
    np.testing.assert_allclose(deviations, [1.0, 1.0], atol=_OMEGA_ATOL_DEG)


def test_omega_deviation_reports_distortion() -> None:
    """A bond twisted to 90 degrees is 90 degrees from either planar state."""
    deviations = omega_deviations_deg(_dihedrals_with_omega([90.0, -90.0, 135.0]))
    np.testing.assert_allclose(deviations, [90.0, 90.0, 45.0], atol=_OMEGA_ATOL_DEG)


def test_find_nonplanar_omega_respects_the_tolerance() -> None:
    dihedrals = _dihedrals_with_omega([180.0, 166.0, 160.0])
    offenders = find_nonplanar_omega(dihedrals, tolerance_deg=OMEGA_TOLERANCE_DEG)

    # 14 degrees off is inside the tolerance; 20 degrees off is not.
    assert [res for res, _, _ in offenders] == [3]
    _, omega_deg, deviation = offenders[0]
    assert omega_deg == pytest.approx(160.0, abs=_OMEGA_ATOL_DEG)
    assert deviation == pytest.approx(20.0, abs=_OMEGA_ATOL_DEG)


def test_find_nonplanar_omega_numbers_the_residue_the_bond_leaves() -> None:
    """Bond j joins residue j+1 to j+2, so the first bond is reported as 1."""
    assert [res for res, _, _ in find_nonplanar_omega(_dihedrals_with_omega([90.0, 180.0]))] == [1]
    assert [res for res, _, _ in find_nonplanar_omega(_dihedrals_with_omega([180.0, 90.0]))] == [2]


def test_cis_is_accepted_only_before_a_proline() -> None:
    """A cis bond is plausible into a proline and a distortion anywhere else."""
    alanine, proline = RESIDUE_MAP["ALA"], RESIDUE_MAP["PRO"]
    dihedrals = _dihedrals_with_omega([180.0, 0.0, 180.0])

    # Bond 2 leads into residue 3. With a proline there, cis is fine.
    into_proline = np.array([alanine, alanine, proline, alanine])
    assert find_nonplanar_omega(dihedrals, into_proline) == []

    # With an alanine there it is a 180-degree distortion of a trans bond.
    into_alanine = np.array([alanine, alanine, alanine, alanine])
    offenders = find_nonplanar_omega(dihedrals, into_alanine)
    assert [res for res, _, _ in offenders] == [2]
    assert offenders[0][2] == pytest.approx(180.0, abs=_OMEGA_ATOL_DEG)

    # Without residue types at all, both planar states are accepted: the weaker
    # check, and the documented default.
    assert find_nonplanar_omega(dihedrals) == []


def test_describe_nonplanar_omega_truncates_long_lists() -> None:
    offenders = [(i, 90.0, 90.0) for i in range(1, 9)]
    text = describe_nonplanar_omega(offenders)
    assert "residue 1 (omega 90.0 deg, 90.0 deg from planar)" in text
    assert "and 3 more" in text
    assert "residue 6" not in text

    assert describe_nonplanar_omega([(4, 120.0, 60.0)]) == (
        "residue 4 (omega 120.0 deg, 60.0 deg from planar)"
    )


def test_rebuild_backbone_never_moves_a_peptide_bond() -> None:
    """The core of section 1.3: refinement writes phi and psi, never omega.

    `rebuild_backbone` adds the predicted deltas at indices 0,3,6,... (psi) and
    2,5,8,... (phi). Omega lives at 1,4,7,..., so a correct mapping leaves it
    untouched; an off-by-one would distort every peptide bond in the chain, and
    nothing in the loss function would report it.
    """
    data = load_pdb("test_helix.pdb")
    n_residues = len(data["res_indices"])
    omega_before = np.asarray(extract_omega(data["dihedrals"]))

    # Deltas far larger than the model's own bound, so that any leakage into the
    # omega slots would be unmistakable.
    rng = np.random.default_rng(0)
    deltas = jnp.asarray(rng.uniform(-1.5, 1.5, size=(n_residues, 2)))

    _, updated = rebuild_backbone(
        data["init_coords"], data["lengths"], data["angles"], data["dihedrals"], deltas
    )

    omega_after = np.asarray(extract_omega(updated))
    np.testing.assert_array_equal(omega_after, omega_before)

    # And the phi/psi slots really did move, so the test is not vacuous.
    phi_before, psi_before = extract_phi_psi(data["dihedrals"])
    phi_after, psi_after = extract_phi_psi(updated)
    assert not np.allclose(np.asarray(phi_after), np.asarray(phi_before))
    assert not np.allclose(np.asarray(psi_after), np.asarray(psi_before))
