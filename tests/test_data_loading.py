from typing import Any

import pytest

from torsiontuner.data import get_graph_features, load_pdb


def test_load_pdb() -> None:
    data = load_pdb("test_helix.pdb")
    assert "coords" in data
    assert "res_indices" in data
    assert "elements" in data
    assert len(data["res_indices"]) == 20
    assert data["coords"].shape == (60, 3)  # 20 residues * 3 atoms
    assert len(data["elements"]) == 60


def test_load_pdb_stack(tmp_path: Any) -> None:
    import biotite.structure as stripe
    import biotite.structure.io.pdb as pdb

    # Create a dummy structure
    atom1 = stripe.Atom(coord=[0, 0, 0], res_id=1, res_name="ALA", atom_name="N", element="N")
    atom2 = stripe.Atom(coord=[1, 1, 1], res_id=1, res_name="ALA", atom_name="CA", element="C")
    atom3 = stripe.Atom(coord=[2, 2, 2], res_id=1, res_name="ALA", atom_name="C", element="C")
    struct = stripe.array([atom1, atom2, atom3])

    # Create a stack with 2 models
    stack = stripe.stack([struct, struct])

    file_path = str(tmp_path / "stack.pdb")
    pdb_file = pdb.PDBFile()
    pdb_file.set_structure(stack)
    pdb_file.write(file_path)

    data = load_pdb(file_path)
    assert data["coords"].shape == (3, 3)


def test_load_pdb_missing_atoms(tmp_path: Any) -> None:
    import biotite.structure as stripe
    import biotite.structure.io.pdb as pdb

    # Create a structure with 2 residues, but one is missing 'CA'
    atom1 = stripe.Atom(coord=[0, 0, 0], res_id=1, res_name="ALA", atom_name="N", element="N")
    atom2 = stripe.Atom(coord=[1, 1, 1], res_id=1, res_name="ALA", atom_name="C", element="C")

    atom3 = stripe.Atom(coord=[2, 2, 2], res_id=2, res_name="GLY", atom_name="N", element="N")
    atom4 = stripe.Atom(coord=[3, 3, 3], res_id=2, res_name="GLY", atom_name="CA", element="C")
    atom5 = stripe.Atom(coord=[4, 4, 4], res_id=2, res_name="GLY", atom_name="C", element="C")

    struct = stripe.array([atom1, atom2, atom3, atom4, atom5])

    file_path = str(tmp_path / "missing.pdb")
    pdb_file = pdb.PDBFile()
    pdb_file.set_structure(struct)
    pdb_file.write(file_path)

    data = load_pdb(file_path)
    # Only residue 2 should be loaded because residue 1 is missing CA
    assert len(data["res_indices"]) == 1
    assert data["coords"].shape == (3, 3)


def test_load_pdb_unknown_residue(tmp_path: Any) -> None:
    import biotite.structure as stripe
    import biotite.structure.io.pdb as pdb

    # UNK is not in RESIDUE_MAP, should default to index 0
    atom1 = stripe.Atom(coord=[0, 0, 0], res_id=1, res_name="UNK", atom_name="N", element="N")
    atom2 = stripe.Atom(coord=[1, 1, 1], res_id=1, res_name="UNK", atom_name="CA", element="C")
    atom3 = stripe.Atom(coord=[2, 2, 2], res_id=1, res_name="UNK", atom_name="C", element="C")
    struct = stripe.array([atom1, atom2, atom3])

    file_path = str(tmp_path / "unknown.pdb")
    pdb_file = pdb.PDBFile()
    pdb_file.set_structure(struct)
    pdb_file.write(file_path)

    data = load_pdb(file_path)
    assert data["res_indices"][0] == 0


def _write_backbone(tmp_path: Any, name: str, residues: list[tuple[str, int, str]]) -> str:
    """Write a PDB holding N/CA/C for each (chain_id, res_id, ins_code) given, in order."""
    import biotite.structure as stripe
    import biotite.structure.io.pdb as pdb

    atoms = []
    for i, (chain_id, res_id, ins_code) in enumerate(residues):
        for j, atom_name in enumerate(["N", "CA", "C"]):
            atoms.append(
                stripe.Atom(
                    coord=[float(i), float(j), 0.0],
                    chain_id=chain_id,
                    res_id=res_id,
                    ins_code=ins_code,
                    res_name="ALA",
                    atom_name=atom_name,
                    element="N" if atom_name == "N" else "C",
                )
            )

    file_path = str(tmp_path / name)
    pdb_file = pdb.PDBFile()
    pdb_file.set_structure(stripe.array(atoms))
    pdb_file.write(file_path)
    return file_path


def test_load_pdb_shared_res_ids_across_chains(tmp_path: Any) -> None:
    """
    Two chains numbered 1-2 each. Grouping by res_id alone merged residue 1 of
    chain A with residue 1 of chain B, found two N atoms, and silently dropped
    both residues -- and would have concatenated two chains into one NeRF chain.
    """
    path = _write_backbone(
        tmp_path, "two_chains.pdb", [("A", 1, ""), ("A", 2, ""), ("B", 1, ""), ("B", 2, "")]
    )

    # Ambiguous without a chain: refuse rather than silently mangle the geometry.
    with pytest.raises(ValueError, match="several chains"):
        load_pdb(path)

    for chain_id in ("A", "B"):
        data = load_pdb(path, chain=chain_id)
        assert data["chain_id"] == chain_id
        assert len(data["res_indices"]) == 2
        assert list(data["res_ids"]) == [1, 2]
        assert data["coords"].shape == (6, 3)


def test_load_pdb_unknown_chain(tmp_path: Any) -> None:
    path = _write_backbone(tmp_path, "one_chain.pdb", [("A", 1, ""), ("A", 2, "")])
    with pytest.raises(ValueError, match="no chain 'Z'"):
        load_pdb(path, chain="Z")


def test_load_pdb_insertion_codes(tmp_path: Any) -> None:
    """Residues 52 and 52A are distinct; res_id alone merged and then dropped them."""
    path = _write_backbone(
        tmp_path, "insertions.pdb", [("A", 51, ""), ("A", 52, ""), ("A", 52, "A")]
    )
    data = load_pdb(path)
    assert len(data["res_indices"]) == 3
    assert list(data["res_ids"]) == [51, 52, 52]


def test_load_pdb_preserves_file_order(tmp_path: Any) -> None:
    """Residues keep file order: np.unique() used to re-sort the chain."""
    path = _write_backbone(tmp_path, "descending.pdb", [("A", 9, ""), ("A", 3, ""), ("A", 7, "")])
    data = load_pdb(path)
    assert list(data["res_ids"]) == [9, 3, 7]


def test_load_pdb_without_backbone_atoms(tmp_path: Any) -> None:
    """A file holding no N/CA/C atom at all is an error, not an empty structure."""
    import biotite.structure as stripe
    import biotite.structure.io.pdb as pdb

    atoms = [
        stripe.Atom(
            coord=[0, 0, 0], chain_id="A", res_id=1, res_name="ALA", atom_name="CB", element="C"
        ),
        stripe.Atom(
            coord=[1, 1, 1], chain_id="A", res_id=1, res_name="ALA", atom_name="O", element="O"
        ),
    ]
    file_path = str(tmp_path / "sidechain_only.pdb")
    pdb_file = pdb.PDBFile()
    pdb_file.set_structure(stripe.array(atoms))
    pdb_file.write(file_path)

    with pytest.raises(ValueError, match="no N, CA or C backbone atoms"):
        load_pdb(file_path)


def test_load_pdb_no_complete_residue(tmp_path: Any) -> None:
    """A chain without a single complete N/CA/C residue is an error, not empty arrays."""
    import biotite.structure as stripe
    import biotite.structure.io.pdb as pdb

    atoms = [
        stripe.Atom(
            coord=[0, 0, 0], chain_id="A", res_id=1, res_name="ALA", atom_name="N", element="N"
        ),
        stripe.Atom(
            coord=[1, 1, 1], chain_id="A", res_id=1, res_name="ALA", atom_name="CA", element="C"
        ),
    ]
    file_path = str(tmp_path / "incomplete.pdb")
    pdb_file = pdb.PDBFile()
    pdb_file.set_structure(stripe.array(atoms))
    pdb_file.write(file_path)

    with pytest.raises(ValueError, match="complete N/CA/C backbone"):
        load_pdb(file_path)


def test_graph_features() -> None:
    data = load_pdb("test_helix.pdb")
    node_features, adj, edge_features = get_graph_features(data)

    n_residues = 20
    assert node_features.shape == (n_residues, 20)
    assert adj.shape == (n_residues, n_residues)
    assert edge_features.shape == (n_residues, n_residues, 1)

    # Check spatial adjacency
    # In a helix, residue i and i+4 should be close (approx 5.4A)
    # 10A cutoff should definitely include i and i+1, i+2, i+3, i+4
    assert adj[0, 1] == 1.0
    assert adj[0, 4] == 1.0


if __name__ == "__main__":
    test_load_pdb()
    test_graph_features()
    print("Data loading tests passed!")
