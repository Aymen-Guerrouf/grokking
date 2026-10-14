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
                log_every=100, save_every=0, out="results", device=None)


def loss_fn(logits, labels):
    # float64 log-softmax keeps the loss accurate when it becomes very small
    log_probs = logits.to(torch.float64).log_softmax(dim=-1)
    return -log_probs.gather(-1, labels[:, None]).mean()


@torch.no_grad()
def evaluate(model, x, y):
    logits = model(x)
    return loss_fn(logits, y).item(), (logits.argmax(-1) == y).float().mean().item()


def weight_norm(model):
    return sum((q.detach() ** 2).sum().item() for q in model.parameters())


def first_step(rows, key, thr):
    for r in rows:
        if r[key] >= thr:
            return r["step"]
    return None


def run(**kw):
    cfg = {**DEFAULTS, **kw}
    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
    name = f"p{cfg['p']}_frac{cfg['train_frac']}_wd{cfg['wd']}_seed{cfg['seed']}"
    out = os.path.join(cfg["out"], name)
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(cfg["seed"])          # seed controls init and split
    data = make_dataset(cfg["p"], cfg["train_frac"], cfg["seed"], device)
    x_tr, y_tr, x_te, y_te = data["x_train"], data["y_train"], data["x_test"], data["y_test"]
    model = GrokTransformer(cfg["p"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["wd"], betas=(0.9, 0.98))

    rows, t0 = [], time.time()

    def log(step):
        tr_loss, tr_acc = evaluate(model, x_tr, y_tr)
        te_loss, te_acc = evaluate(model, x_te, y_te)
        e = freq_energy(model.W_E[:cfg["p"]])
        rows.append(dict(step=step, train_loss=tr_loss, train_acc=tr_acc,
                         test_loss=te_loss, test_acc=te_acc,
                         weight_norm=weight_norm(model),
                         sparsity=sparsity(e),
                         **{f"e{k}": float(e[k - 1]) for k in range(1, len(e) + 1)},
                         elapsed_s=time.time() - t0))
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
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    summary = dict(
        run=name, device=device,
        t_mem=first_step(rows, "train_acc", 0.99),     # train acc >= 99%
        t_grok=first_step(rows, "test_acc", 0.95),     # test acc >= 95%, None = censored
        final_train_acc=rows[-1]["train_acc"], final_test_acc=rows[-1]["test_acc"],
        total_time_s=time.time() - t0, config=cfg,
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
    ap.add_argument("--log_every", type=int, default=DEFAULTS["log_every"])
    ap.add_argument("--save_every", type=int, default=DEFAULTS["save_every"])
    ap.add_argument("--out", default=DEFAULTS["out"])
    ap.add_argument("--device", default=DEFAULTS["device"])
    s = run(**vars(ap.parse_args()))
    print(json.dumps({k: v for k, v in s.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()