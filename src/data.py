import numpy as np
import torch


def make_dataset(p=113, train_frac=0.3, seed=0, device="cpu"):
    """All p^2 pairs (a, b) -> (a + b) mod p, with a seeded random train/test split.
    Token ids: 0..p-1 are numbers, p is the '=' token. Input is [a, b, =]."""
    a = np.repeat(np.arange(p), p)
    b = np.tile(np.arange(p), p)
    eq = np.full_like(a, p)
    x = np.stack([a, b, eq], axis=1)
    y = (a + b) % p

    rng = np.random.default_rng(seed)
    perm = rng.permutation(p * p)
    n_train = int(train_frac * p * p)  # floor; check against Nanda's code later
    tr, te = perm[:n_train], perm[n_train:]

    def t(arr):
        return torch.as_tensor(arr, dtype=torch.long, device=device)

    return {
        "x_train": t(x[tr]), "y_train": t(y[tr]),
        "x_test": t(x[te]), "y_test": t(y[te]),
        "train_idx": tr, "test_idx": te,
    }