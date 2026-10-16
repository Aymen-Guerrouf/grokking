import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.analyze_run import list_checkpoints, load_model
from src.data import make_dataset
from src.fourier import freq_energy, key_frequencies, project_out


@torch.no_grad()
def loss_acc_with_ablation(model, x, y, freqs):
    saved = model.W_E.data.clone()
    try:
        if freqs:
            model.W_E.data[:model.p] = project_out(saved[:model.p], freqs).to(saved.device)
        logits = model(x)
        loss = F.cross_entropy(logits.double(), y).item()
        acc = (logits.argmax(-1) == y).float().mean().item()
        return loss, acc
    finally:
        model.W_E.data.copy_(saved)


def run(run_dir, n_random=5, stride=1, device="cpu", rng_seed=1234):
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if n_random < 0:
        raise ValueError(f"n_random must be >= 0, got {n_random}")
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    p = cfg["p"]
    d = make_dataset(p, cfg["train_frac"], cfg["seed"], device,
                     noise_frac=cfg.get("noise_frac", 0.0))
    x, y = d["x_test"], d["y_test"]
    ckpts = list_checkpoints(run_dir)
    if not ckpts:
        raise SystemExit(f"no ckpt_*.pt files in {run_dir}")
    sel = ckpts[::stride]
    if sel[-1] != ckpts[-1]:
        sel.append(ckpts[-1])

    # Retrospective mechanism analysis: K comes from the FINAL checkpoint,
    # so this must not be used as a forecasting feature (look-ahead).
    final = load_model(ckpts[-1][1], p, device, cfg)
    K = key_frequencies(freq_energy(final.W_E[:p]))
    print(f"final key frequencies ({len(K)}): {K}")
    if not K:
        raise SystemExit("no key frequencies at the final checkpoint; nothing to ablate")
    non_key = [k for k in range(1, (p - 1) // 2 + 1) if k not in K]

    rng = np.random.default_rng(rng_seed)
    rows = []
    for step, path in sel:
        m = load_model(path, p, device, cfg)
        l0, a0 = loss_acc_with_ablation(m, x, y, [])
        lk, ak = loss_acc_with_ablation(m, x, y, K)                  # necessity
        lo, ao = loss_acc_with_ablation(m, x, y, non_key)            # sufficiency: keep only key
        rr = [loss_acc_with_ablation(m, x, y, rng.choice(non_key, size=min(len(K), len(non_key)), replace=False).tolist())
              for _ in range(n_random)]
        rows.append(dict(step=step, loss_none=l0, acc_none=a0, loss_remove_key=lk, acc_remove_key=ak,
                         loss_only_key=lo, acc_only_key=ao,
                         loss_remove_rand=float(np.mean([r[0] for r in rr])),
                         acc_remove_rand=float(np.mean([r[1] for r in rr]))))
        print(f"step {step:6d} | loss none {l0:9.3f} | only-key {lo:9.3f} | remove-key {lk:9.3f}"
              f" | acc none {a0:.3f} only-key {ao:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(run_dir, "ablation_loss.csv"), index=False)

    g = df[df.step > 0]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(g.step, g.loss_none, label="no ablation", color="k")
    ax[0].plot(g.step, g.loss_only_key, label="keep only key freqs", color="C2")
    ax[0].plot(g.step, g.loss_remove_key, label="remove key freqs", color="C3")
    ax[0].plot(g.step, g.loss_remove_rand, label="remove random, same count", color="C0", ls="--")
    ax[0].axhline(np.log(p), color="gray", ls=":", lw=0.8)
    ax[0].set_yscale("log"); ax[0].set_title("test loss (dotted: ln p = chance)")
    ax[1].plot(g.step, g.acc_none, label="no ablation", color="k")
    ax[1].plot(g.step, g.acc_only_key, label="keep only key freqs", color="C2")
    ax[1].plot(g.step, g.acc_remove_key, label="remove key freqs", color="C3")
    ax[1].set_title("test accuracy")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("step"); a.legend(fontsize=8)
    plt.tight_layout()
    out = os.path.join(run_dir, "ablation_loss.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print("saved", out)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n_random", type=int, default=5)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    run(a.run, a.n_random, a.stride, a.device)