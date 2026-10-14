from src.analyze_run import analyze
from src.train import run


def test_analyze_tiny_run(tmp_path):
    s = run(p=13, train_frac=0.5, steps=40, log_every=10, save_every=20,
            out=str(tmp_path), device="cpu")
    d = tmp_path / s["run"]
    df = analyze(str(d), n_random=2, device="cpu")
    assert list(df.step) == [0, 20, 40]
    assert {"sparsity", "test_acc", "acc_ablate_key"} <= set(df.columns)
    assert (d / "analysis.csv").exists()
    assert (d / "analysis.png").exists()
