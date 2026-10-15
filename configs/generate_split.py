"""
Generate the development / evaluation cell split for the main grid.

Exactly as specified in PREREGISTRATION.md section 5:
  - Main grid: train_frac {0.1, 0.2, 0.3, 0.4, 0.5, 0.7}
               x weight_decay {0, 0.1, 0.3, 1.0, 3.0}  = 30 cells
  - Use numpy.random.default_rng(1234) to choose 10 dev cells.
  - The remaining 20 are the evaluation cells.
  - Output written to configs/dev_eval_split.json (this directory).

Run once, commit the output. Do NOT re-run after any grid results exist.
"""

import json
import os

import numpy as np

TRAIN_FRACS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7]
WEIGHT_DECAYS = [0.0, 0.1, 0.3, 1.0, 3.0]
SPLIT_SEED = 1234
N_DEV = 10

# Build ordered list of all 30 cells (train_frac varies slowest)
all_cells = [
    {"train_frac": tf, "weight_decay": wd}
    for tf in TRAIN_FRACS
    for wd in WEIGHT_DECAYS
]
assert len(all_cells) == 30, f"expected 30 cells, got {len(all_cells)}"

# Select dev cells with the pre-registered seed
rng = np.random.default_rng(SPLIT_SEED)
all_indices = np.arange(30)
dev_indices = sorted(rng.choice(all_indices, size=N_DEV, replace=False).tolist())
eval_indices = sorted(i for i in all_indices if i not in dev_indices)

dev_cells  = [all_cells[i] for i in dev_indices]
eval_cells = [all_cells[i] for i in eval_indices]

result = {
    "description": (
        "Development / evaluation cell split for the main grid. "
        "Generated with numpy.random.default_rng(1234) as specified in "
        "PREREGISTRATION.md section 5. DO NOT modify."
    ),
    "split_seed": SPLIT_SEED,
    "n_total_cells": 30,
    "n_dev_cells": len(dev_cells),
    "n_eval_cells": len(eval_cells),
    "train_fracs": TRAIN_FRACS,
    "weight_decays": WEIGHT_DECAYS,
    "dev_cell_indices": dev_indices,
    "eval_cell_indices": eval_indices,
    "dev_cells": dev_cells,
    "eval_cells": eval_cells,
}

out_path = os.path.join(os.path.dirname(__file__), "dev_eval_split.json")
with open(out_path, "w") as f:
    json.dump(result, f, indent=2)

print(f"Written: {out_path}")
print(f"\nDev cells ({len(dev_cells)}):")
for i, c in zip(dev_indices, dev_cells):
    print(f"  [{i:2d}] train_frac={c['train_frac']}, weight_decay={c['weight_decay']}")
print(f"\nEval cells ({len(eval_cells)}):")
for i, c in zip(eval_indices, eval_cells):
    print(f"  [{i:2d}] train_frac={c['train_frac']}, weight_decay={c['weight_decay']}")
