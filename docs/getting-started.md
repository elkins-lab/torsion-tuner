# Getting Started

## 1. Installation

### From Source
Clone the repository and install in editable mode:

```bash
git clone https://github.com/elkins-lab/torsion-tuner.git
cd torsion-tuner

# Install core and dev dependencies
pip install -e .
```

### With Documentation Tools
If you want to build this documentation site locally:

```bash
pip install -e ".[docs]"
```

## 2. Running a Refinement

To see the model in action, you can run the synthetic helix refinement experiment.

### Step 1: Generate a Target Structure
First, generate a synthetic "target" helix using **synth-pdb**.

```bash
synth-pdb --length 20 --conformation alpha --output test_helix.pdb
```

### Step 2: Run Training
Run the multi-objective fine-tuning optimization. This script will load the helix, simulate SAXS/NMR data, and train the GNN to refine the structure.

```bash
python -m torsiontuner.train --pdb test_helix.pdb --output refined_helix.pdb
```

Both paths default to the names above, relative to the current directory, so
plain `python -m torsiontuner.train` works from the directory holding the
structure generated in step 1. Add `--chain B` for a structure holding more than
one chain, and `--steps N` to change the number of training steps.

From Python, `train()` takes the same arguments; pass `output_path=None` to get
the trained model back without writing a file:

```python
from torsiontuner.train import Config, train

model = train(Config(n_steps=50), pdb_path="test_helix.pdb", output_path=None)
```

## 3. Configuration
The training process can be configured via the `Config` dataclass in `torsiontuner/train.py`. You can adjust weights for different loss terms, learning rates, and more.
