import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.analyze_run import load_model
from src.fourier import freq_energy, key_frequencies, sparsity


def fourier_basis(p, device):
    """Orthonormal constant/cosine/sine basis for odd p."""
    if p % 2 != 1:
        raise ValueError("This implementation expects odd p.")

    positions = torch.arange(p, device=device, dtype=torch.float64)
    basis = torch.zeros((p, p), device=device, dtype=torch.float64)

    basis[0] = 1.0

    for k in range(1, p // 2 + 1):
        angle = 2 * torch.pi * k * positions / p
        basis[2 * k - 1] = torch.cos(angle)
        basis[2 * k] = torch.sin(angle)

    # Normalize every basis vector to unit length.
    basis = basis / basis.norm(dim=1, keepdim=True)
    return basis


def make_key_mask(p, freqs, device):
    """
    Keep the constant component and the selected cosine/sine components
    on BOTH input axes of the output-logit grid.
    """
    components = [0]

    for k in freqs:
        if not 1 <= k <= p // 2:
            raise ValueError(f"Invalid frequency {k} for p={p}.")
        components.extend([2 * k - 1, 2 * k])

    components = torch.tensor(
        sorted(set(components)), dtype=torch.long, device=device
    )

    mask = torch.zeros((p, p), dtype=torch.bool, device=device)
    mask[components[:, None], components[None, :]] = True
    return mask


def split_logits(grid, basis, key_mask):
    """
    grid: [p, p, p], indexed as [a, b, answer].

    Returns:
      restricted: logits reconstructed using key components only
      excluded:   logits reconstructed using all other components

    The two reconstructed grids should sum to the original grid.
    """
    grid = grid.double()
    basis = basis.to(device=grid.device, dtype=grid.dtype)
    key_mask = key_mask.to(device=grid.device)

    # Fourier transform over input a and input b; output-answer axis stays intact.
    spectrum = torch.einsum("fa,gb,abo->fgo", basis, basis, grid)

    restricted_spectrum = spectrum * key_mask[:, :, None]
    excluded_spectrum = spectrum * (~key_mask)[:, :, None]

    # Transform both filtered spectra back to the original input coordinates.
    restricted = torch.einsum(
        "fa,gb,fgo->abo", basis, basis, restricted_spectrum
    )
    excluded = torch.einsum(
        "fa,gb,fgo->abo", basis, basis, excluded_spectrum
    )

    return restricted, excluded


def full_dataset(p, device):
    """Generate all (a, b) pairs and their correct modular-addition answers."""
    a, b = torch.meshgrid(
        torch.arange(p, device=device),
        torch.arange(p, device=device),
        indexing="ij",
    )

    a = a.reshape(-1)
    b = b.reshape(-1)

    equals_token = torch.full_like(a, p)
    tokens = torch.stack([a, b, equals_token], dim=1)
    labels = (a + b) % p

    return tokens, labels


@torch.no_grad()
def evaluate_grid(model, tokens, labels, p, batch_size=1024):
    """Evaluate every input pair without keeping all intermediate activations."""
    chunks = []

    for start in range(0, len(tokens), batch_size):
        batch = tokens[start:start + batch_size]
        chunks.append(model(batch).double())

    logits = torch.cat(chunks, dim=0).reshape(p, p, p)

    full_loss = F.cross_entropy(
        logits.reshape(p * p, p), labels
    ).item()

    full_acc = (
        logits.reshape(p * p, p).argmax(dim=-1) == labels
    ).double().mean().item()

    return logits, full_loss, full_acc


def run(run_dir, stride=1, device=None, batch_size=1024):
    if stride < 1:
        raise ValueError("--stride must be at least 1.")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    config_path = os.path.join(run_dir, "config.json")
    with open(config_path) as f:
        cfg = json.load(f)

    p = cfg["p"]

    checkpoints = []
    for path in glob.glob(os.path.join(run_dir, "ckpt_*.pt")):
        basename = os.path.basename(path)
        try:
            step = int(basename.removeprefix("ckpt_").removesuffix(".pt"))
            checkpoints.append((step, path))
        except ValueError:
            continue

    checkpoints.sort()

    if not checkpoints:
        raise SystemExit(f"No ckpt_*.pt files found in {run_dir}")

    selected = checkpoints[::stride]
    if selected[-1][0] != checkpoints[-1][0]:
        selected.append(checkpoints[-1])

    # Select key frequencies from the final embedding spectrum.
    # This is retrospective mechanism analysis, not forecasting.
    final_model = load_model(checkpoints[-1][1], p, device, cfg)
    key_freqs = key_frequencies(freq_energy(final_model.W_E[:p]))
    del final_model

    print(f"Final key frequencies: {key_freqs}")

    if not key_freqs:
        raise SystemExit(
            "No key frequencies found. Inspect the final Fourier spectrum first."
        )

    basis = fourier_basis(p, device)
    key_mask = make_key_mask(p, key_freqs, device)
    tokens, labels = full_dataset(p, device)

    rows = []

    for step, path in selected:
        model = load_model(path, p, device, cfg)

        with torch.no_grad():
            grid, full_loss, full_acc = evaluate_grid(
                model, tokens, labels, p, batch_size
            )

            restricted, excluded = split_logits(grid, basis, key_mask)

            restricted_loss = F.cross_entropy(
                restricted.reshape(p * p, p), labels
            ).item()

            excluded_loss = F.cross_entropy(
                excluded.reshape(p * p, p), labels
            ).item()

            reconstruction_error = (
                restricted + excluded - grid
            ).abs().max().item()
            if reconstruction_error > 1e-6:
                print(f"WARNING step {step}: restricted+excluded != grid "
                      f"(err {reconstruction_error:.2e})", flush=True)

            e = freq_energy(model.W_E[:p])

        rows.append({
            "step": step,
            "full_grid_loss": full_loss,
            "full_grid_acc": full_acc,
            "restricted_loss": restricted_loss,
            "excluded_loss": excluded_loss,
            "fourier_sparsity_top5": sparsity(e),
            "reconstruction_error": reconstruction_error,
        })

        print(
            f"step {step:6d} | "
            f"full loss {full_loss:9.4f} | "
            f"restricted {restricted_loss:9.4f} | "
            f"excluded {excluded_loss:9.4f} | "
            f"grid acc {full_acc:.3f} | "
            f"reconstruction error {reconstruction_error:.2e}",
            flush=True,
        )

        del model, grid, restricted, excluded

    df = pd.DataFrame(rows)

    # Add the original held-out metrics for comparison.
    log_path = os.path.join(run_dir, "log.csv")
    if os.path.exists(log_path):
        log = pd.read_csv(log_path)
        columns = ["step"]
        for name in ["train_acc", "test_acc", "test_loss"]:
            if name in log.columns:
                columns.append(name)

        log = log[columns].rename(columns={
            "test_acc": "heldout_test_acc",
            "test_loss": "heldout_test_loss",
        })
        df = df.merge(log, on="step", how="left")

    out_csv = os.path.join(run_dir, "progress_loss.csv")
    df.to_csv(out_csv, index=False)

    summary_path = os.path.join(run_dir, "summary.json")
    t_grok = None
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            t_grok = json.load(f).get("t_grok")

    # Plot the loss trajectories and accuracy.
    plot_df = df[df["step"] > 0]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))

    ax[0].plot(
        plot_df.step, np.maximum(plot_df.full_grid_loss, 1e-12),
        label="full-grid loss", color="black"
    )
    ax[0].plot(
        plot_df.step, np.maximum(plot_df.restricted_loss, 1e-12),
        label="restricted loss", color="C2"
    )
    ax[0].plot(
        plot_df.step, np.maximum(plot_df.excluded_loss, 1e-12),
        label="excluded loss", color="C3"
    )
    ax[0].axhline(
        np.log(p), color="gray", linestyle=":", label="chance loss"
    )
    ax[0].set_yscale("log")
    ax[0].set_title("Restricted and excluded Fourier loss")
    ax[0].set_xlabel("Training step")
    ax[0].set_ylabel("Cross-entropy loss")
    ax[0].legend(fontsize=8)

    ax[1].plot(
        plot_df.step, plot_df.full_grid_acc,
        label="accuracy on all input pairs", color="black"
    )

    if "heldout_test_acc" in plot_df.columns:
        ax[1].plot(
            plot_df.step, plot_df.heldout_test_acc,
            label="held-out test accuracy", color="C1"
        )

    ax[1].set_title("Accuracy")
    ax[1].set_xlabel("Training step")
    ax[1].set_ylabel("Accuracy")
    ax[1].set_ylim(-0.02, 1.02)
    ax[1].legend(fontsize=8)

    for a in ax:
        a.set_xscale("log")
        if t_grok:
            a.axvline(t_grok, linestyle="--", color="red", linewidth=0.9)

    plt.tight_layout()

    out_png = os.path.join(run_dir, "progress_loss.png")
    plt.savefig(out_png, dpi=160)
    plt.close(fig)

    print(f"\nSaved: {out_csv}")
    print(f"Saved: {out_png}")
    print(f"Key frequencies used: {key_freqs}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--batch_size", type=int, default=1024)
    args = parser.parse_args()

    run(
        args.run,
        stride=args.stride,
        device=args.device,
        batch_size=args.batch_size,
    )