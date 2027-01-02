import os
import sys
from typing import Any

import biotite.structure as stripe
import biotite.structure.io as stripeio
import biotite.structure.io.pdb as pdb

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
