import torch


def freq_energy(W):
    """W: (p, d) real matrix over the p numeric tokens, p odd.
    Returns e: tensor of length (p-1)//2 with the energy share of
    frequencies 1..(p-1)//2 (frequency 0 excluded). Shares sum to 1."""
    p = W.shape[0]
    assert p % 2 == 1, "p must be odd"
    F = torch.fft.fft(W.detach().cpu().double(), dim=0)
    n2 = (F.abs() ** 2).sum(dim=1)              # squared norm per frequency
    n2 = n2[1:(p - 1) // 2 + 1]
    return n2 / n2.sum()


def sparsity(e, k=5):
    """Fraction of energy in the k largest frequencies."""
    return e.topk(k).values.sum().item()


def key_frequencies(e, factor=3.0):
    """1-indexed frequencies with energy share >= factor x the uniform share."""
    thresh = factor / len(e)
    return (torch.nonzero(e >= thresh).flatten() + 1).tolist()


def removed_energy(e, freqs):
    """Fraction of (non-constant) energy sitting in the given frequencies."""
    return float(sum(e[k - 1] for k in freqs))


def project_out(W, freqs):
    """Remove the cos/sin components of the given frequencies from W (p, d)."""
    p = W.shape[0]
    F = torch.fft.fft(W.detach().cpu().double(), dim=0)
    for k in freqs:
        F[k] = 0
        F[p - k] = 0
    return torch.fft.ifft(F, dim=0).real.to(W.dtype)


@torch.no_grad()
def acc_with_ablation(model, x, y, freqs):
    """Accuracy with the given embedding frequencies projected out.
    The model's weights are restored afterwards."""
    saved = model.W_E.data.clone()
    try:
        ablated = project_out(saved[:model.p], freqs)
        model.W_E.data[:model.p] = ablated.to(saved.device)
        return (model(x).argmax(-1) == y).float().mean().item()
    finally:
        model.W_E.data.copy_(saved)