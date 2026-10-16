import numpy as np
import torch


def make_dataset(p=113, train_frac=0.3, seed=0, device="cpu", noise_frac=0.0):
    """All p^2 pairs (a, b) -> (a + b) mod p, with a seeded random train/test split.
    Token ids: 0..p-1 are numbers, p is the '=' token. Input is [a, b, =].

    noise_frac: fraction of TRAIN labels replaced with a uniformly random
      *different* label (prereg noise grid). Test labels always stay clean.
      Returns y_train (possibly noisy, used for optimization), y_train_clean
      (original labels), and train_noisy_mask (bool array, True = corrupted).
    """
    if not isinstance(p, int) or p <= 0:
        raise ValueError(f"p must be a positive int, got {p}")
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")
    if not 0.0 <= noise_frac < 1.0:
        raise ValueError(f"noise_frac must be in [0, 1), got {noise_frac}")

    a = np.repeat(np.arange(p), p)
    b = np.tile(np.arange(p), p)
    eq = np.full_like(a, p)
    x = np.stack([a, b, eq], axis=1)
    y = (a + b) % p

    rng = np.random.default_rng(seed)
    perm = rng.permutation(p * p)
    n_train = int(train_frac * p * p)  # floor; matches previous behaviour
    tr, te = perm[:n_train], perm[n_train:]

    y_clean_train = y[tr].copy()
    noisy_mask = np.zeros(n_train, dtype=bool)
    y_noisy_train = y_clean_train.copy()
    if noise_frac > 0 and n_train > 0:
        n_noisy = int(round(noise_frac * n_train))
        if n_noisy > 0:
            # Fixed random subset per seed, then uniform-among-wrong-labels.
            # r in [0, p-2], shift past the true label: guarantees != true
            # label and uniform over the p-1 wrong answers.
            idx = rng.choice(n_train, size=n_noisy, replace=False)
            r = rng.integers(0, p - 1, size=n_noisy)
            true = y_clean_train[idx]
            y_noisy_train[idx] = r + (r >= true)
            noisy_mask[idx] = True

    def t(arr):
        return torch.as_tensor(arr, dtype=torch.long, device=device)

    return {
        "x_train": t(x[tr]), "y_train": t(y_noisy_train),
        "y_train_clean": t(y_clean_train),
        "train_noisy_mask": noisy_mask,
        "x_test": t(x[te]), "y_test": t(y[te]),
        "train_idx": tr, "test_idx": te,
    }