import numpy as np
from src.data import make_dataset

P = 113


def test_sizes():
    d = make_dataset(P, 0.3, seed=0)
    assert len(d["x_train"]) == int(0.3 * P * P)
    assert len(d["x_train"]) + len(d["x_test"]) == P * P


def test_split_is_disjoint_and_complete():
    d = make_dataset(P, 0.3, seed=0)
    tr, te = set(d["train_idx"].tolist()), set(d["test_idx"].tolist())
    assert tr.isdisjoint(te)
    assert len(tr | te) == P * P


def test_labels_correct():
    d = make_dataset(P, 0.3, seed=0)
    for k in ("train", "test"):
        x, y = d[f"x_{k}"], d[f"y_{k}"]
        assert ((x[:, 0] + x[:, 1]) % P == y).all()


def test_equals_token():
    d = make_dataset(P, 0.3, seed=0)
    assert (d["x_train"][:, 2] == P).all()
    assert d["x_train"][:, :2].max() < P


def test_seed_controls_split():
    a = make_dataset(P, 0.3, seed=0)
    b = make_dataset(P, 0.3, seed=0)
    c = make_dataset(P, 0.3, seed=1)
    assert np.array_equal(a["train_idx"], b["train_idx"])
    assert not np.array_equal(a["train_idx"], c["train_idx"])