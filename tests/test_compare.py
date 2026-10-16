from src.compare_seeds import features
from src.train import run


def test_features_tiny(tmp_path):
    s = run(p=13, train_frac=0.5, steps=40, log_every=10, save_every=20,
            out=str(tmp_path), device="cpu")
    rows = features(str(tmp_path / s["run"]), [20, 40])
    assert len(rows) == 2
    assert {"S", "peak", "wnorm", "overlap"} <= set(rows[0])
    assert 0 <= rows[0]["overlap"] <= 4
