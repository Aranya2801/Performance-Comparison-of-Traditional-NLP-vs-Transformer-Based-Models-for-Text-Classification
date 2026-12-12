"""Learning curves for the from-scratch neural models (fastText, tiny transformer).

    python scripts/run_neural.py --models fasttext --datasets sst2 --sizes 100 full
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcbench import neural, store  # noqa: E402
from tcbench.config import CFG, sizes  # noqa: E402
from tcbench.data import load, subsample, val_budget  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="+", default=CFG["datasets"])
ap.add_argument("--models", nargs="+", default=["fasttext", "scratch_tf"])
ap.add_argument("--sizes", nargs="+", default=None)
ap.add_argument("-v", "--verbose", action="store_true")
args = ap.parse_args()
run_sizes = sizes() if args.sizes is None else [None if s == "full" else int(s) for s in args.sizes]
log = print if args.verbose else None

for ds in args.datasets:
    df = load(ds)
    k = df.label.nunique()
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
    for model in args.models:
        for n in run_sizes:
            if n is not None and n >= len(train):
                continue
            if n is None:
                seeds = CFG["seeds_full_neural"]
            elif n >= 10_000:
                seeds = CFG["seeds_large_neural"]
            else:
                seeds = CFG["seeds"]
            for seed in seeds:
                if store.key(n, seed) in store.done(ds, model):   # re-read: sweeps can overlap
                    continue
                tr, va = subsample(train, n, seed), val_budget(val, n, seed)
                t0 = time.time()
                if model == "fasttext":
                    rec, pred, net = neural.run_fasttext(tr, va, test, k, CFG["fasttext"], seed, log)
                else:
                    rec, pred, net = neural.run_scratch(tr, va, test, k, CFG["scratch"],
                                                   CFG["scratch"]["max_len"][ds], seed, log)
                rec.update({"dataset": ds, "model": model, "n": n, "n_train": len(tr),
                            "n_val": len(va), "seed": seed})
                store.save(ds, model, rec, pred)
                if n is None and seed == 0:   # kept for the robustness tests
                    ck = Path(__file__).resolve().parents[1] / "checkpoints" / ds
                    ck.mkdir(parents=True, exist_ok=True)
                    torch.save(net, ck / f"{model}.pt")
                print(f"{ds:8s} {model:10s} n={len(tr):6d} s={seed} "
                      f"acc={rec['test']['accuracy']:.4f} epochs={rec['epochs_run']} "
                      f"({time.time() - t0:.0f}s)", flush=True)
