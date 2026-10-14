import torch
from src.fourier import (freq_energy, sparsity, key_frequencies, removed_energy,
                         project_out, acc_with_ablation)
from src.model import GrokTransformer

P = 113


def planted(freqs, d=32, noise=0.01, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.arange(P, dtype=torch.float64)
    W = torch.zeros(P, d, dtype=torch.float64)
    for k in freqs:
        a = torch.randn(d, generator=g, dtype=torch.float64)
        b = torch.randn(d, generator=g, dtype=torch.float64)
        W += torch.cos(2 * torch.pi * k * x / P)[:, None] * a
        W += torch.sin(2 * torch.pi * k * x / P)[:, None] * b
    return (W + noise * torch.randn(P, d, generator=g, dtype=torch.float64)).float()


def test_energy_shape_and_sum():
    e = freq_energy(planted([3, 17]))
    assert e.shape == (56,)
    assert abs(e.sum().item() - 1.0) < 1e-9


def test_recovers_planted_frequencies():
    e = freq_energy(planted([3, 17, 29]))
    assert key_frequencies(e) == [3, 17, 29]
    assert sparsity(e, k=5) > 0.95
    assert removed_energy(e, [3, 17, 29]) > 0.95


def test_random_matrix_is_not_sparse():
    g = torch.Generator().manual_seed(1)
    e = freq_energy(torch.randn(P, 32, generator=g))
    assert sparsity(e, k=5) < 0.2
    assert key_frequencies(e) == []


def test_project_out_removes_planted_energy():
    W = planted([3, 17, 29])
    W2 = project_out(W, [3, 17, 29])
    assert (W2.double() ** 2).sum() < 0.01 * (W.double() ** 2).sum()


def test_project_out_unrelated_frequency_changes_little():
    W = planted([3, 17, 29])
    assert torch.allclose(project_out(W, [5]), W, atol=0.05)


def test_ablation_restores_weights_and_noop():
    torch.manual_seed(0)
    m = GrokTransformer(P)
    x = torch.randint(0, P, (64, 3))
    x[:, 2] = P
    y = torch.randint(0, P, (64,))
    before = m.W_E.detach().clone()
    base = (m(x).argmax(-1) == y).float().mean().item()
    assert acc_with_ablation(m, x, y, []) == base
    acc_with_ablation(m, x, y, [1, 2, 3])
    assert torch.equal(m.W_E.detach(), before)