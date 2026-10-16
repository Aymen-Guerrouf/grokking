import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data import make_dataset
from src.fourier import (acc_with_ablation, freq_energy, key_frequencies,
                         removed_energy, sparsity)
from src.model import GrokTransformer

THETAS = [0.3, 0.4, 0.5, 0.6, 0.7]


def list_checkpoints(run_dir):
    items = []
    for f in glob.glob(os.path.join(run_dir, "ckpt_*.pt")):
        m = re.search(r"ckpt_(\d+)\.pt$", f)
        if m:
            items.append((int(m.group(1)), f))
    return sorted(items)


def _model_kwargs(cfg):
    # Backward compatible: old config.json files only have p.
    return dict(
        d_model=cfg.get("d_model", 128),
        n_heads=cfg.get("n_heads", 4),
        d_head=cfg.get("d_head", 32),
        d_mlp=cfg.get("d_mlp", 512),
    )


def load_model(path, p, device, cfg=None):
    kw = _model_kwargs(cfg or {})
    model = GrokTransformer(p, **kw).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


def first_cross(df, col, thr):
    hit = df[df[col] >= thr]
    return int(hit.step.iloc[0]) if len(hit) else None


def analyze(run_dir, n_random=20, stride=1, device="cpu", rng_seed=1234):
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if n_random < 0:
        raise ValueError(f"n_random must be >= 0, got {n_random}")
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    p = cfg["p"]
    data = make_dataset(p, cfg["train_frac"], cfg["seed"], device,
                        noise_frac=cfg.get("noise_frac", 0.0))
    x_te, y_te = data["x_test"], data["y_test"]

    ckpts = list_checkpoints(run_dir)
    if not ckpts:
        raise SystemExit(f"no ckpt_*.pt files in {run_dir}")
    sel = ckpts[::stride]
    if sel[-1] != ckpts[-1]:
        sel.append(ckpts[-1])

    # Key frequencies from the FINAL checkpoint. Legitimate for this mechanism
    # analysis only; NOT to be used as a forecasting feature (it looks into the future).
    final = load_model(ckpts[-1][1], p, device, cfg)
    e_final = freq_energy(final.W_E[:p])
    K = key_frequencies(e_final)
    print(f"final key frequencies ({len(K)}): {K}")
    if not K:
        print("WARNING: no frequency reaches 3x uniform share at the final checkpoint; "
              "ablation columns will be NaN. Do not substitute another rule silently.")

    rng = np.random.default_rng(rng_seed)
    rows = []
    for step, path in sel:
        m = load_model(path, p, device, cfg)
        with torch.no_grad():
            test_acc = (m(x_te).argmax(-1) == y_te).float().mean().item()
        e = freq_energy(m.W_E[:p])
        row = dict(step=step, test_acc=test_acc, sparsity=sparsity(e),
                   n_key_own=len(key_frequencies(e)))
        nan = float("nan")
        row.update(removed_energy_key=nan, acc_ablate_key=nan,
                   acc_ablate_rand_size=nan, acc_ablate_rand_energy=nan,
                   removed_energy_rand_energy=nan, n_ctrl_energy=nan)
        if K:
            target = removed_energy(e, K)
            row["removed_energy_key"] = target
            row["acc_ablate_key"] = acc_with_ablation(m, x_te, y_te, K)
            non_key = [k for k in range(1, len(e) + 1) if k not in K]
            size_accs, en_accs, en_removed, en_sizes = [], [], [], []
            for _ in range(n_random):
                # control 1: same NUMBER of frequencies, chosen at random
                s = rng.choice(non_key, size=min(len(K), len(non_key)), replace=False).tolist()
                size_accs.append(acc_with_ablation(m, x_te, y_te, s))
                # control 2: random non-key frequencies added until the removed
                # energy reaches that of the key set at this checkpoint
                chosen, tot = [], 0.0
                for k in rng.permutation(non_key).tolist():
                    if tot >= target:
                        break
                    chosen.append(k)
                    tot += float(e[k - 1])
                en_accs.append(acc_with_ablation(m, x_te, y_te, chosen))
                en_removed.append(tot)
                en_sizes.append(len(chosen))
            row["acc_ablate_rand_size"] = float(np.mean(size_accs))
            row["acc_ablate_rand_energy"] = float(np.mean(en_accs))
            row["removed_energy_rand_energy"] = float(np.mean(en_removed))
            row["n_ctrl_energy"] = float(np.mean(en_sizes))
        rows.append(row)
        print(f"step {step:6d} | test {test_acc:.3f} | S {row['sparsity']:.3f} | "
              f"abl_key {row['acc_ablate_key']:.3f} | abl_rand_E {row['acc_ablate_rand_energy']:.3f}",
              flush=True)

    df = pd.DataFrame(rows)
    log = pd.read_csv(os.path.join(run_dir, "log.csv"))
    chk = df.merge(log[["step", "test_acc"]], on="step", suffixes=("", "_log"))
    print("\nsanity: max |checkpoint test_acc - logged test_acc| =",
          float((chk.test_acc - chk.test_acc_log).abs().max()))
    df = df.merge(log[["step", "train_acc", "test_loss"]], on="step", how="left")
    df.to_csv(os.path.join(run_dir, "analysis.csv"), index=False)

    t_grok = None
    sp = os.path.join(run_dir, "summary.json")
    if os.path.exists(sp):
        with open(sp) as f:
            t_grok = json.load(f).get("t_grok")
    print(f"\nt_grok from log (100-step resolution): {t_grok}")
    print(f"first checkpoint with test acc >= 95%:   {first_cross(df, 'test_acc', 0.95)}")
    for th in THETAS:
        print(f"first checkpoint with sparsity >= {th}:  {first_cross(df, 'sparsity', th)}")

    plot(df, run_dir, t_grok)
    return df


def plot(df, run_dir, t_grok):
    d = df[df.step > 0]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    ax[0, 0].plot(d.step, d.train_acc, label="train")
    ax[0, 0].plot(d.step, d.test_acc, label="test")
    ax[0, 0].set_title("accuracy")
    ax[0, 1].plot(d.step, d.sparsity, color="C2")
    for th in THETAS:
        ax[0, 1].axhline(th, color="gray", lw=0.5, ls=":")
    ax[0, 1].set_title("Fourier sparsity S (top-5 energy share)")
    ax[1, 0].plot(d.step, d.test_acc, label="no ablation", color="k")
    ax[1, 0].plot(d.step, d.acc_ablate_key, label="remove key freqs", color="C3")
    ax[1, 0].plot(d.step, d.acc_ablate_rand_size, label="remove random, same count", color="C0", ls="--")
    ax[1, 0].plot(d.step, d.acc_ablate_rand_energy, label="remove random, same energy", color="C1", ls="--")
    ax[1, 0].set_title("test accuracy after ablation")
    ax[1, 1].plot(d.step, d.removed_energy_key, label="key set", color="C3")
    ax[1, 1].plot(d.step, d.removed_energy_rand_energy, label="random, energy-matched", color="C1", ls="--")
    ax[1, 1].set_title("embedding energy removed")
    for a in ax.flat:
        a.set_xscale("log")
        a.set_xlabel("step")
        if t_grok:
            a.axvline(t_grok, ls="--", color="red", lw=0.8)
    for a in (ax[0, 0], ax[1, 0], ax[1, 1]):
        a.legend(fontsize=8)
    plt.tight_layout()
    out = os.path.join(run_dir, "analysis.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n_random", type=int, default=20)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    analyze(a.run, a.n_random, a.stride, a.device)


if __name__ == "__main__":
    main()