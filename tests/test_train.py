import os
import sys
from typing import Any

import biotite.structure as stripe
import biotite.structure.io as stripeio
import biotite.structure.io.pdb as pdb
import pytest

from torsiontuner.train import Config, main, train


def test_train_smoke(tmp_path: Any) -> None:
    """Smoke test to ensure the training loop runs for a few steps."""
    output = tmp_path / "refined.pdb"
    config = Config(n_steps=2)  # Very few steps for speed
    model = train(config, pdb_path="test_helix.pdb", output_path=output)
    assert model is not None
    assert output.exists()


def test_train_without_output(tmp_path: Any, monkeypatch: Any) -> None:
    """output_path=None trains without writing any file."""
    helix = os.path.abspath("test_helix.pdb")
    monkeypatch.chdir(tmp_path)

    model = train(Config(n_steps=1), pdb_path=helix, output_path=None)

    assert model is not None
    assert os.listdir(tmp_path) == []


def test_train_preserves_chain_and_numbering(tmp_path: Any) -> None:
    """
    The refined structure keeps the starting model's chain ID and residue
    numbering; it used to be written out as chain A renumbered from 1, which
    broke comparison against data keyed by residue number.
    """
    struct = stripeio.load_structure("test_helix.pdb")
    if isinstance(struct, stripe.AtomArrayStack):
        struct = struct[0]
    struct.chain_id[:] = "B"
    struct.res_id[:] = struct.res_id + 100

    start = tmp_path / "renumbered.pdb"
    pdb_file = pdb.PDBFile()
    pdb_file.set_structure(struct)
    pdb_file.write(str(start))

    output = tmp_path / "refined_renumbered.pdb"
    train(Config(n_steps=1), pdb_path=start, output_path=output)

    refined = stripeio.load_structure(str(output))
    if isinstance(refined, stripe.AtomArrayStack):
        refined = refined[0]
    assert set(refined.chain_id) == {"B"}
    assert refined.res_id.min() == 101
    assert refined.res_id.max() == 120


def test_train_cli(tmp_path: Any, monkeypatch: Any) -> None:
    """The command line entry point accepts the paths it is given."""
    output = tmp_path / "cli_refined.pdb"
    monkeypatch.setattr(
        sys,
        "argv",
        ["torsiontuner.train", "--pdb", "test_helix.pdb", "--output", str(output), "--steps", "1"],
    )
    main()
    assert output.exists()


def test_train_default_config(tmp_path: Any, monkeypatch: Any) -> None:
    """Test train() with default config (config=None)."""

    def mock_init(self: Any, **kwargs: Any) -> None:
        self.n_steps = 1
        self.learning_rate = 1e-3
        self.hidden_dim = 32
        self.n_layers = 3
        self.saxs_q_min = 0.0
        self.saxs_q_max = 0.5
        self.saxs_q_points = 50
        self.w_saxs = 1.0
        self.w_nmr = 1.0
        self.w_rama = 1.0
        self.w_reg = 0.1

    with monkeypatch.context() as m:
        m.setattr("torsiontuner.train.Config.__init__", mock_init)
        # We need to set other attrs too if we patch __init__
        for attr, val in [
            ("learning_rate", 1e-3),
            ("hidden_dim", 32),
            ("n_layers", 3),
            ("saxs_q_min", 0.0),
            ("saxs_q_max", 0.5),
            ("saxs_q_points", 50),
            ("w_saxs", 1.0),
            ("w_nmr", 1.0),
            ("w_rama", 1.0),
            ("w_reg", 0.1),
        ]:
            m.setattr(f"torsiontuner.train.Config.{attr}", val, raising=False)

        model = train(None, pdb_path="test_helix.pdb", output_path=tmp_path / "default.pdb")
        assert model is not None


def test_train_reports_planar_peptide_bonds(tmp_path: Any, capsys: Any) -> None:
    """The idealised helix is planar, so train() says so rather than warning."""
    train(Config(n_steps=1), pdb_path="test_helix.pdb", output_path=tmp_path / "refined.pdb")

    out = capsys.readouterr().out
    assert "Peptide bonds: all 19 planar within 15 deg" in out
    assert "Warning" not in out


def test_train_warns_about_a_non_planar_starting_model(tmp_path: Any, capsys: Any) -> None:
    """A non-planar input is reported, not rejected.

    2KHD's bundled AlphaFold model has 16 of 99 peptide bonds more than 15 deg
    from planar, all of them in regions where AlphaFold reports pLDDT below 70.
    Refinement preserves omega exactly, so the refined structure inherits them;
    the run still produces a file, because the defect is in the input and
    discarding the work would help nobody.
    """
    non_planar = os.path.join(
        os.path.dirname(__file__), "scientific_benchmarks", "data", "2khd", "starting_model.pdb"
    )
    output = tmp_path / "refined.pdb"
    train(Config(n_steps=1), pdb_path=non_planar, output_path=output)

    out = capsys.readouterr().out
    assert "Warning:" in out
    assert "16 of 99 peptide bonds" in out
    assert "more than 15 deg from planar" in out
    # The worst offender is named, with its angle.
    assert "residue 1 (omega" in out
    assert "and 11 more" in out
    # And the structure is still written.
    assert output.exists()


def test_train_raises_if_a_peptide_bond_moves(tmp_path: Any, monkeypatch: Any) -> None:
    """The guard against a wrong phi/psi index mapping.

    `rebuild_backbone` writes the predicted deltas only at the phi and psi
    indices, so omega must come out unchanged. Nothing in the loss function
    would notice if it did not, which is why train() checks. The only way to
    reach the branch is to make the measurement disagree, so omega extraction is
    patched to report a moved bond.
    """
    import torsiontuner.train as train_module

    real_extract_omega = train_module.extract_omega
    calls = {"n": 0}

    def shifted(dihedrals: Any) -> Any:
        calls["n"] += 1
        omega = real_extract_omega(dihedrals)
        # Shift only the second reading, so "before" and "after" disagree.
        return omega if calls["n"] == 1 else omega + 0.1

    monkeypatch.setattr(train_module, "extract_omega", shifted)

    with pytest.raises(RuntimeError, match="refinement modified a peptide bond"):
        train(Config(n_steps=1), pdb_path="test_helix.pdb", output_path=tmp_path / "refined.pdb")
