import argparse
import csv
import json
import os
import time

import torch

from src.data import make_dataset
from src.fourier import freq_energy, sparsity
from src.model import GrokTransformer

DEFAULTS = dict(p=113, train_frac=0.3, lr=1e-3, wd=1.0, steps=40_000, seed=0,
                noise_frac=0.0, d_model=128, n_heads=4, d_head=32, d_mlp=512,
                log_every=100, save_every=0,
                save_steps=[0, 2000, 3000, 5000, 8000, 10000, 13000, 15000, 40000],
                out="results", device=None)


def loss_fn(logits, labels):
    # float64 log-softmax keeps the loss accurate when it becomes very small
    log_probs = logits.to(torch.float64).log_softmax(dim=-1)
    return -log_probs.gather(-1, labels[:, None]).mean()


@torch.no_grad()
def evaluate(model, x, y):
    logits = model(x)
    return loss_fn(logits, y).item(), (logits.argmax(-1) == y).float().mean().item()


def weight_norm(model):
    # Prereg section 4 defines "weight norm" as the SUM OF SQUARED weights
    # (not sqrt). Name kept for log.csv backward compatibility.
    return sum((q.detach() ** 2).sum().item() for q in model.parameters())


def first_step(rows, key, thr):
    for r in rows:
        if r[key] >= thr:
            return r["step"]
    return None


def run(**kw):
    cfg = {**DEFAULTS, **kw}
    if cfg["device"] is not None and cfg["device"] not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu', 'cuda' or None, got {cfg['device']!r}")
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("device='cuda' requested but CUDA is not available")
    if cfg["steps"] <= 0:
        raise ValueError(f"steps must be > 0, got {cfg['steps']}")
    if cfg["log_every"] <= 0:
        raise ValueError(f"log_every must be > 0, got {cfg['log_every']}")
    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
    name = f"p{cfg['p']}_frac{cfg['train_frac']}_wd{cfg['wd']}_seed{cfg['seed']}"
    if cfg["noise_frac"]:
        name += f"_noise{cfg['noise_frac']}"
    out = os.path.join(cfg["out"], name)
    os.makedirs(out, exist_ok=True)

    # Reproducibility: torch seed controls init + batch order (full-batch here,
    # so init only). Split/noise use numpy default_rng(seed) inside
    # make_dataset, so they are deterministic regardless of global numpy state.
    # cudnn flags help but GPU reductions can still be non-bit-exact.
    torch.manual_seed(cfg["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = make_dataset(cfg["p"], cfg["train_frac"], cfg["seed"], device,
                        noise_frac=cfg["noise_frac"])
    x_tr, y_tr = data["x_train"], data["y_train"]
    y_tr_clean = data.get("y_train_clean", y_tr)
    noisy_mask = data.get("train_noisy_mask", None)
    has_noise = bool(cfg["noise_frac"]) and noisy_mask is not None and noisy_mask.any()
    if has_noise:
        clean_idx = torch.as_tensor(~noisy_mask, device=device)
        x_tr_clean, y_tr_clean_t = x_tr[clean_idx], y_tr_clean[clean_idx]
    else:
        x_tr_clean, y_tr_clean_t = x_tr, y_tr_clean
    x_te, y_te = data["x_test"], data["y_test"]
    model = GrokTransformer(cfg["p"], d_model=cfg["d_model"], n_heads=cfg["n_heads"],
                            d_head=cfg["d_head"], d_mlp=cfg["d_mlp"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["wd"], betas=(0.9, 0.98))

    rows, t0 = [], time.time()
    save_set = set(cfg["save_steps"] or [])

    def log(step):
        tr_loss, tr_acc = evaluate(model, x_tr, y_tr)
        te_loss, te_acc = evaluate(model, x_te, y_te)
        e = freq_energy(model.W_E[:cfg["p"]])
        row = dict(step=step, train_loss=tr_loss, train_acc=tr_acc,
                   test_loss=te_loss, test_acc=te_acc,
                   weight_norm=weight_norm(model),
                   sparsity=sparsity(e),
                   **{f"e{k}": float(e[k - 1]) for k in range(1, len(e) + 1)},
                   elapsed_s=time.time() - t0)
        if has_noise:
            # Prereg section 4: t_mem uses CLEAN-label train accuracy for noisy runs.
            _, tr_acc_clean = evaluate(model, x_tr_clean, y_tr_clean_t)
            row["train_acc_clean"] = tr_acc_clean
        else:
            row["train_acc_clean"] = tr_acc
        rows.append(row)
        return rows[-1]

    for step in range(cfg["steps"] + 1):
        if step % cfg["log_every"] == 0:
            r = log(step)
            if step % (cfg["log_every"] * 10) == 0:
                print(f"step {step:6d} | train {r['train_loss']:.4f} / {r['train_acc']:.3f}"
                      f" | test {r['test_loss']:.4f} / {r['test_acc']:.3f}"
                      f" | {r['elapsed_s']:.0f}s", flush=True)
        if cfg["save_every"] and step % cfg["save_every"] == 0:
            torch.save(model.state_dict(), os.path.join(out, f"ckpt_{step}.pt"))
        if step in save_set:
            torch.save(model.state_dict(), os.path.join(out, f"ckpt_{step}.pt"))
        if step == cfg["steps"]:
            break
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x_tr), y_tr).backward()      # full batch
        opt.step()

    with open(os.path.join(out, "log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    torch.save(model.state_dict(), os.path.join(out, "model_final.pt"))
    config_out = {**cfg, "device_requested": cfg["device"], "device": device}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config_out, f, indent=2)

    summary = dict(
        run=name, device=device,
        t_mem=first_step(rows, "train_acc_clean", 0.99),  # clean labels if noisy
        t_grok=first_step(rows, "test_acc", 0.95),     # test acc >= 95%, None = censored
        final_train_acc=rows[-1]["train_acc"],
        final_train_acc_clean=rows[-1]["train_acc_clean"],
        final_test_acc=rows[-1]["test_acc"],
        total_time_s=time.time() - t0, config=config_out,
    )
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=DEFAULTS["p"])
    ap.add_argument("--train_frac", type=float, default=DEFAULTS["train_frac"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--wd", type=float, default=DEFAULTS["wd"])
    ap.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--noise_frac", type=float, default=DEFAULTS["noise_frac"])
    ap.add_argument("--d_model", type=int, default=DEFAULTS["d_model"])
    ap.add_argument("--n_heads", type=int, default=DEFAULTS["n_heads"])
    ap.add_argument("--d_head", type=int, default=DEFAULTS["d_head"])
    ap.add_argument("--d_mlp", type=int, default=DEFAULTS["d_mlp"])
    ap.add_argument("--log_every", type=int, default=DEFAULTS["log_every"])
    ap.add_argument("--save_every", type=int, default=DEFAULTS["save_every"])
    ap.add_argument("--save_steps", type=int, nargs="+", default=None)
    ap.add_argument("--out", default=DEFAULTS["out"])
    ap.add_argument("--device", default=DEFAULTS["device"])
    a = ap.parse_args()
    kw = vars(a)
    # None means "flag not passed": fall back to prereg 9-checkpoint default.
    if kw["save_steps"] is None:
        kw["save_steps"] = DEFAULTS["save_steps"]
    s = run(**kw)
    print(json.dumps({k: v for k, v in s.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()