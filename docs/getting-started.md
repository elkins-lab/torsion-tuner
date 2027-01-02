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
python -m torsiontuner.train
```

`train` reads `test_helix.pdb` from the current directory and writes the refined
model to `refined_helix.pdb`, so run it from the directory holding the structure
generated in step 1.

## 3. Configuration
The training process can be configured via the `Config` dataclass in `torsiontuner/train.py`. You can adjust weights for different loss terms, learning rates, and more.
