import numpy as np
import pytest
import torch

from src.data import make_dataset
from src.fourier import freq_energy, project_out, sparsity
from src.train import run


def test_noise_replaces_with_different_label():
    d = make_dataset(13, 0.5, seed=0, noise_frac=0.2)
    y, yc = d["y_train"], d["y_train_clean"]
    mask = d["train_noisy_mask"]
    assert mask.sum() == round(0.2 * len(y))
    # Corrupted labels are never equal to the true label
    assert (y[mask] != yc[mask]).all()
    # Clean entries untouched, test labels clean
    assert (y[~mask] == yc[~mask]).all()
    assert ((d["x_test"][:, 0] + d["x_test"][:, 1]) % 13 == d["y_test"]).all()


def test_noise_deterministic_per_seed():
    a = make_dataset(13, 0.5, seed=1, noise_frac=0.1)
    b = make_dataset(13, 0.5, seed=1, noise_frac=0.1)
    assert torch.equal(a["y_train"], b["y_train"])
    assert np.array_equal(a["train_noisy_mask"], b["train_noisy_mask"])


def test_noise_zero_matches_clean():
    d = make_dataset(13, 0.5, seed=0, noise_frac=0.0)
    assert torch.equal(d["y_train"], d["y_train_clean"])
    assert not d["train_noisy_mask"].any()


def test_invalid_args_raise():
    with pytest.raises(ValueError):
        make_dataset(13, 0.0)
    with pytest.raises(ValueError):
        make_dataset(13, 1.0)
    with pytest.raises(ValueError):
        make_dataset(13, 0.5, noise_frac=1.0)
    with pytest.raises(ValueError):
        make_dataset(13, 0.5, noise_frac=-0.1)


def test_freq_energy_zero_matrix_uniform():
    e = freq_energy(torch.zeros(13, 8))
    assert torch.isfinite(e).all()
    assert abs(e.sum().item() - 1.0) < 1e-9


def test_sparsity_and_project_out_validate():
    e = freq_energy(torch.randn(13, 8))
    with pytest.raises(ValueError):
        sparsity(e, k=0)
    with pytest.raises(ValueError):
        sparsity(e, k=99)
    W = torch.randn(13, 8)
    with pytest.raises(ValueError):
        project_out(W, [99])


def test_noisy_run_logs_clean_acc(tmp_path):
    s = run(p=13, train_frac=0.5, steps=20, log_every=10, noise_frac=0.2,
            out=str(tmp_path), device="cpu")
    import csv
    with open(tmp_path / s["run"] / "log.csv") as f:
        rows = list(csv.DictReader(f))
    assert "train_acc_clean" in rows[0]
    assert "final_train_acc_clean" in s
    assert s["t_mem"] is not None or s["final_train_acc_clean"] < 0.99
