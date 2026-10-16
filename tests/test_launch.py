from src.launch import run_name
from src.train import run


def test_run_name_matches_train(tmp_path):
    s = run(p=13, train_frac=0.5, wd=0.0, seed=1, steps=10, log_every=10,
            out=str(tmp_path), device="cpu")
    assert s["run"] == run_name(13, 0.5, 0.0, 1)


def test_save_steps(tmp_path):
    s = run(p=13, train_frac=0.5, steps=30, log_every=10, save_steps=[0, 20, 30],
            out=str(tmp_path), device="cpu")
    files = sorted(f.name for f in (tmp_path / s["run"]).iterdir() if f.name.startswith("ckpt_"))
    assert files == ["ckpt_0.pt", "ckpt_20.pt", "ckpt_30.pt"]
