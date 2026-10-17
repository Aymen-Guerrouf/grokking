import argparse
import csv
import json
import os
import statistics

THETAS = [0.3, 0.4, 0.5, 0.6, 0.7]
FSR_MAX = 0.10
FALLBACK = 0.7


def t_circ(steps, sparsity, theta):
    for st, s in zip(steps, sparsity):
        if s >= theta:
            return st
    return None


def select_theta(runs, thetas=THETAS, fsr_max=FSR_MAX, fallback=FALLBACK):
    """runs: list of dicts with keys t_grok (int or None), steps, sparsity (lists).
    Returns (chosen_theta, table, reason)."""
    table = []
    for th in thetas:
        n_cross = n_false = 0
        leads = []
        for r in runs:
            tc = t_circ(r["steps"], r["sparsity"], th)
            if tc is None:
                continue
            n_cross += 1
            if r["t_grok"] is None:
                n_false += 1
            else:
                leads.append(r["t_grok"] - tc)
        fsr = n_false / n_cross if n_cross else None
        med = statistics.median(leads) if leads else None
        eligible = n_cross > 0 and fsr <= fsr_max and med is not None
        table.append({"theta": th, "n_cross": n_cross, "n_false": n_false,
                      "false_signal_rate": fsr, "median_lead": med, "eligible": eligible})
    ok = [t for t in table if t["eligible"]]
    if not ok:
        return fallback, table, "no candidate met the false-signal limit; fallback used"
    best = max(ok, key=lambda t: (t["median_lead"], t["theta"]))
    return best["theta"], table, "max median lead subject to false-signal rate <= 10%, ties to higher theta"


def load_run(results, name):
    d = os.path.join(results, name)
    summ = json.load(open(os.path.join(d, "summary.json")))
    steps, spar = [], []
    with open(os.path.join(d, "log.csv")) as f:
        for row in csv.DictReader(f):
            if "sparsity" not in row:
                raise SystemExit(f"{name}: log.csv has no 'sparsity' column")
            steps.append(int(row["step"]))
            spar.append(float(row["sparsity"]))
    return {"name": name, "t_grok": summ["t_grok"], "steps": steps, "sparsity": spar}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_dev")
    ap.add_argument("--split", default="configs/dev_eval_split.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--out", default="configs/theta.json")
    args = ap.parse_args()

    cells = json.load(open(args.split))["dev_cells"]
    runs = [load_run(args.results,
                     f"p{args.p}_frac{c['train_frac']}_wd{c['weight_decay']}_seed{s}")
            for c in cells for s in args.seeds]

    print(f"{len(runs)} dev runs loaded\n")
    print(f"{'run':36s} {'t_grok':>7s} {'max_S':>6s}  " + " ".join(f"t@{t}".rjust(7) for t in THETAS))
    for r in runs:
        tcs = [t_circ(r["steps"], r["sparsity"], t) for t in THETAS]
        print(f"{r['name']:36s} {str(r['t_grok']):>7s} {max(r['sparsity']):6.2f}  "
              + " ".join(str(x).rjust(7) for x in tcs))

    theta, table, reason = select_theta(runs)
    print("\ntheta  crossing  false  false_rate  median_lead  eligible")
    for t in table:
        fr = "-" if t["false_signal_rate"] is None else f"{t['false_signal_rate']:.2f}"
        ml = "-" if t["median_lead"] is None else f"{t['median_lead']:.0f}"
        print(f"{t['theta']:<6} {t['n_cross']:>8} {t['n_false']:>6} {fr:>11} {ml:>12}  {t['eligible']}")
    print(f"\nCHOSEN theta = {theta}  ({reason})")

    json.dump({"theta": theta, "reason": reason, "selected_on": "dev cells only",
               "table": table}, open(args.out, "w"), indent=2)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
