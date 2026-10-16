import argparse
import json
import os

import pandas as pd

from src.analyze_run import list_checkpoints, load_model
from src.fourier import freq_energy, key_frequencies, sparsity


def features(run_dir, steps):
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    p = cfg["p"]
    with open(os.path.join(run_dir, "summary.json")) as f:
        t_grok = json.load(f).get("t_grok")  # None = censored, kept as-is
    log = pd.read_csv(os.path.join(run_dir, "log.csv")).set_index("step")
    ck = dict(list_checkpoints(run_dir))
    if not ck:
        raise SystemExit(f"{run_dir}: no ckpt_*.pt files found")
    missing = [s for s in steps if s not in ck]
    if missing:
        raise SystemExit(f"{run_dir}: no checkpoint for steps {missing}")
    missing_log = [s for s in steps if s not in log.index]
    if missing_log:
        raise SystemExit(f"{run_dir}: log.csv has no rows for steps {missing_log} "
                         f"(check log_every)")
    final_keys = key_frequencies(freq_energy(load_model(ck[max(ck)], p, "cpu", cfg).W_E[:p]))
    rows = []
    for s in steps:
        e = freq_energy(load_model(ck[s], p, "cpu", cfg).W_E[:p])
        top4 = (e.topk(4).indices + 1).tolist()
        rows.append(dict(
            run=os.path.basename(run_dir).replace(f"p{p}_", ""),
            t_grok=t_grok, step=s,
            S=sparsity(e, k=5),        # pre-registered sparsity
            peak=e.max().item(),                    # largest single-frequency share
            top4=e.topk(4).values.sum().item(),
            n_key=len(key_frequencies(e)),          # key count from THIS checkpoint only
            wnorm=log.loc[s, "weight_norm"],
            test_loss=log.loc[s, "test_loss"],
            test_acc=log.loc[s, "test_acc"],
            overlap=len(set(top4) & set(final_keys)),  # diagnostic only: uses the final key set
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[1000, 2000, 3000, 4000, 5000])
    ap.add_argument("--out", default="results/seed_comparison.csv")
    a = ap.parse_args()
    rows = []
    for r in a.runs:
        rows += features(r, a.steps)
    df = pd.DataFrame(rows).sort_values(["step", "t_grok"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\n'overlap' = how many of this step's top-4 frequencies are in the run's FINAL key set. "
          "Diagnostic only: it uses the future, so it is not a forecasting feature.")


if __name__ == "__main__":
    main()
