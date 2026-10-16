"""
Generate the development / evaluation cell split for the main grid.

The reference cell (train_frac=0.3, weight_decay=1.0, index 13) is forced
into the development set because its seeds 0-2 were examined in detail before
this pre-registration (m=4 was chosen from it). The other 9 development cells
are drawn from the remaining 29 cells with numpy.random.default_rng(1234).

Run once, commit the output. DO NOT re-run after any grid results exist.
"""

import json
import numpy as np

fracs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7]
wds   = [0.0, 0.1, 0.3, 1.0, 3.0]

REF   = fracs.index(0.3) * 5 + wds.index(1.0)   # index 13

rng    = np.random.default_rng(1234)
others = [i for i in range(30) if i != REF]
dev    = sorted([REF] + rng.choice(others, size=9, replace=False).tolist())
ev     = [i for i in range(30) if i not in dev]

def cell(i):
    return {"index": i, "train_frac": fracs[i // 5], "weight_decay": wds[i % 5]}

out = {
    "description": (
        "Dev/eval split. Reference cell (train_frac=0.3, wd=1.0, index 13) forced "
        "into dev; other 9 dev cells drawn with numpy.random.default_rng(1234) from "
        "the remaining 29 cells. DO NOT modify."
    ),
    "split_seed":          1234,
    "n_total_cells":       30,
    "n_dev_cells":         10,
    "n_eval_cells":        20,
    "train_fracs":         fracs,
    "weight_decays":       wds,
    "cell_order":          "index = train_frac_idx * 5 + weight_decay_idx",
    "reference_cell_index": REF,
    "dev_cell_indices":    dev,
    "eval_cell_indices":   ev,
    "dev_cells":           [cell(i) for i in dev],
    "eval_cells":          [cell(i) for i in ev],
}

with open("configs/dev_eval_split.json", "w") as f:
    json.dump(out, f, indent=2)

print(f"Reference cell index: {REF}  (train_frac=0.3, wd=1.0)")
print(f"Dev  ({len(dev):2d}): {dev}")
print(f"Eval ({len(ev):2d}): {ev}")
