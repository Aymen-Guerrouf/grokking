import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analyze_run import list_checkpoints, load_model
from src.fourier import freq_energy, key_frequencies


def main(run_dir, steps):
    if not steps:
        raise SystemExit("no steps given: pass --steps with at least one checkpoint step")
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    p = cfg["p"]
    ckpts = dict(list_checkpoints(run_dir))
    if not ckpts:
        raise SystemExit(f"no ckpt_*.pt files in {run_dir}")
    missing = [s for s in steps if s not in ckpts]
    if missing:
        avail = sorted(ckpts)[:10]
        raise SystemExit(f"no checkpoint for steps {missing}; e.g. available: {avail}")
    K = key_frequencies(freq_energy(load_model(ckpts[max(ckpts)], p, "cpu", cfg).W_E[:p]))
    n = (p - 1) // 2
    ks = np.arange(1, n + 1)
    fig, axes = plt.subplots(len(steps), 1, figsize=(11, 2.2 * len(steps)), sharex=True)
    for ax, s in zip(np.atleast_1d(axes), steps):
        e = freq_energy(load_model(ckpts[s], p, "cpu", cfg).W_E[:p]).numpy()
        ax.bar(ks, e, color=["C3" if k in K else "C0" for k in ks])
        ax.axhline(1 / n, color="gray", ls=":", lw=0.8)
        ax.set_ylabel(f"step {s}")
        order = np.argsort(-e) + 1
        rank = {int(k): r + 1 for r, k in enumerate(order)}
        top = order[:len(K)].tolist()
        print(f"step {s:6d} | ranks of final key freqs {K}: {[rank[k] for k in K]} "
              f"| top-{len(K)} now: {top} | overlap {len(set(top) & set(K))}/{len(K)}")
    np.atleast_1d(axes)[-1].set_xlabel("frequency k (red = final key set, dotted = uniform share)")
    plt.tight_layout()
    out = os.path.join(run_dir, "freqs.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[0, 1000, 5000, 8000, 40000])
    a = ap.parse_args()
    main(a.run, a.steps)