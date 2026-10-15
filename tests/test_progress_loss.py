import torch

from src.progress_loss import (
    fourier_basis,
    make_key_mask,
    split_logits,
)


def test_fourier_basis_is_orthonormal():
    p = 13
    basis = fourier_basis(p, device="cpu")

    identity = torch.eye(p, dtype=torch.float64)

    assert torch.allclose(
        basis @ basis.T,
        identity,
        atol=1e-10,
    )


def test_restricted_plus_excluded_reconstructs_logits():
    p = 13

    basis = fourier_basis(p, device="cpu")
    mask = make_key_mask(p, [1, 3], device="cpu")

    torch.manual_seed(42)
    grid = torch.randn(p, p, p, dtype=torch.float64)

    restricted, excluded = split_logits(grid, basis, mask)

    assert torch.allclose(
        restricted + excluded,
        grid,
        atol=1e-10,
    )


def test_restricted_and_excluded_are_finite():
    p = 13

    basis = fourier_basis(p, device="cpu")
    mask = make_key_mask(p, [1, 3], device="cpu")

    grid = torch.randn(p, p, p, dtype=torch.float64)

    restricted, excluded = split_logits(grid, basis, mask)

    assert torch.isfinite(restricted).all()
    assert torch.isfinite(excluded).all()