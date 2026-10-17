import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# forecast origins, the points 2,000 steps before them, and the final step (PREREGISTRATION section 3)
SAVE_STEPS = [0, 2000, 3000, 5000, 8000, 10000, 13000, 15000, 40000]


def run_name(p, frac, wd, seed):
    return f"p{p}_frac{frac}_wd{wd}_seed{seed}"


def one(job, args):
    name, frac, wd, seed = job
    out_dir = os.path.join(args.out, name)
    if os.path.exists(os.path.join(out_dir, "summary.json")):
        return name, "skipped (already done)", None
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    cmd = [sys.executable, "-m", "src.train", "--p", str(args.p), "--train_frac", str(frac),
           "--wd", str(wd), "--seed", str(seed), "--steps", str(args.steps),
           "--save_steps", *[str(s) for s in SAVE_STEPS], "--out", args.out]
    t0 = time.time()
    with open(os.path.join(args.out, "logs", name + ".txt"), "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    t_grok = None
    sp = os.path.join(out_dir, "summary.json")
    if rc == 0 and os.path.exists(sp):
        with open(sp) as fh:
            t_grok = json.load(fh)["t_grok"]
    status = "ok" if rc == 0 else f"FAILED (exit {rc}, see logs/{name}.txt)"
    return name, status, (time.time() - t0, t_grok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="configs/dev_eval_split.json")
    ap.add_argument("--which", choices=["dev", "eval"], default="dev")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--out", default="/kaggle/working/results")
    ap.add_argument("--fracs", type=float, nargs="+", default=None, help="only cells with these train fractions")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N jobs (quick test)")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    with open(args.split) as fh:
        cells = json.load(fh)[f"{args.which}_cells"]
    if args.fracs:
        cells = [c for c in cells if c["train_frac"] in args.fracs]
    jobs = [(run_name(args.p, c["train_frac"], c["weight_decay"], s),
             c["train_frac"], c["weight_decay"], s) for c in cells for s in args.seeds]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"{len(jobs)} runs, {args.workers} at a time, output -> {args.out}")
    if args.dry_run:
        for j in jobs:
            print(j[0])
        return

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, j, args) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            name, status, info = fu.result()
            extra = f" | {info[0] / 60:.1f} min, t_grok={info[1]}" if info else ""
            print(f"[{i}/{len(jobs)}] {name}: {status}{extra} | total {(time.time() - t0) / 60:.1f} min",
                  flush=True)


if __name__ == "__main__":
    main()
