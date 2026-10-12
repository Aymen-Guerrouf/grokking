import math
import torch
import torch.nn.functional as F
from src.data import make_dataset
from src.model import GrokTransformer

P = 113


def test_output_shape():
    m = GrokTransformer(P)
    x = torch.randint(0, P, (7, 3))
    x[:, 2] = P
    assert m(x).shape == (7, P)


def test_param_count_and_no_biases():
    m = GrokTransformer(P)
    assert sum(q.numel() for q in m.parameters()) == 226_048
    assert all(name.startswith("W_") for name, _ in m.named_parameters())


def test_initial_loss_near_chance():
    torch.manual_seed(0)
    m = GrokTransformer(P)
    d = make_dataset(P, 0.3, seed=0)
    loss = F.cross_entropy(m(d["x_train"]), d["y_train"])
    assert abs(loss.item() - math.log(P)) < 0.1


def test_all_params_get_gradients():
    torch.manual_seed(0)
    m = GrokTransformer(P)
    d = make_dataset(P, 0.3, seed=0)
    F.cross_entropy(m(d["x_train"][:256]), d["y_train"][:256]).backward()
    for name, q in m.named_parameters():
        assert q.grad is not None and q.grad.abs().sum() > 0, name


def test_depends_on_both_inputs():
    torch.manual_seed(0)
    m = GrokTransformer(P)
    base = torch.tensor([[3, 5, P]])
    assert not torch.allclose(m(base), m(torch.tensor([[4, 5, P]])))
    assert not torch.allclose(m(base), m(torch.tensor([[3, 6, P]])))


def test_same_seed_same_init():
    torch.manual_seed(1)
    a = GrokTransformer(P)
    torch.manual_seed(1)
    b = GrokTransformer(P)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))