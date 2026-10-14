import csv
import pytest
from src.train import run


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_tiny_run_outputs(tmp_path):
    s = run(p=13, train_frac=0.5, steps=50, log_every=10, out=str(tmp_path), device="cpu")
    d = tmp_path / s["run"]
    rows = read(d / "log.csv")
    assert [int(r["step"]) for r in rows] == [0, 10, 20, 30, 40, 50]
    assert float(rows[-1]["train_loss"]) < float(rows[0]["train_loss"])
    for fname in ("summary.json", "config.json", "model_final.pt"):
        assert (d / fname).exists()


def test_same_seed_same_log(tmp_path):
    kw = dict(p=13, train_frac=0.5, steps=30, log_every=10, device="cpu")
    a = run(out=str(tmp_path / "a"), **kw)
    b = run(out=str(tmp_path / "b"), **kw)
    la = [float(r["train_loss"]) for r in read(tmp_path / "a" / a["run"] / "log.csv")]
    lb = [float(r["train_loss"]) for r in read(tmp_path / "b" / b["run"] / "log.csv")]
    assert la == pytest.approx(lb)


def test_spectrum_logged(tmp_path):
    s = run(p=13, train_frac=0.5, steps=20, log_every=10, out=str(tmp_path), device="cpu")
    rows = read(tmp_path / s["run"] / "log.csv")
    assert "sparsity" in rows[0] and "e1" in rows[0] and "e6" in rows[0]
    assert abs(sum(float(rows[0][f"e{k}"]) for k in range(1, 7)) - 1.0) < 1e-6

