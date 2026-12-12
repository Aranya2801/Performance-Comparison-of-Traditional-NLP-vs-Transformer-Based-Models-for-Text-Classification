"""Learning curves for the sparse n-gram models.

    python scripts/run_classical.py --datasets sst2 --models tfidf_lr nbsvm
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcbench import classical, store  # noqa: E402
from tcbench.config import CFG, sizes  # noqa: E402
from tcbench.data import load, subsample, val_budget  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="+", default=CFG["datasets"])
ap.add_argument("--models", nargs="+", default=CFG["classical"])
ap.add_argument("--sizes", nargs="+", default=None, help="e.g. 100 1000 full")
args = ap.parse_args()
run_sizes = sizes() if args.sizes is None else [None if s == "full" else int(s) for s in args.sizes]

for ds in args.datasets:
    df = load(ds)
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
    for model in args.models:
        for n in run_sizes:
            if n is not None and n >= len(train):
                continue
            for seed in (CFG["seeds_full"] if n is None else CFG["seeds"]):
                if store.key(n, seed) in store.done(ds, model):   # re-read: sweeps can overlap
                    continue
                tr = subsample(train, n, seed)
                va = val_budget(val, n, seed)
                t0 = time.time()
                rec, pred = classical.run(model, tr, va, test)
                rec.update({"dataset": ds, "model": model, "n": n, "n_train": len(tr),
                            "n_val": len(va), "seed": seed})
                store.save(ds, model, rec, pred)
                print(f"{ds:8s} {model:10s} n={len(tr):6d} s={seed} "
                      f"acc={rec['test']['accuracy']:.4f} {rec['params']} "
                      f"({time.time() - t0:.0f}s)", flush=True)
