"""Fine-tune pretrained encoders on the same splits and subsets.

Needs network access to huggingface.co the first time (weights are cached).
CPU only is slow: DistilBERT at 256 tokens is ~2.5 s per batch of 16 on one
core, so the default sizes stop at 3,000 examples except for SST-2.

    python scripts/run_pretrained.py --datasets sst2 --sizes 100 300 1000
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcbench import store  # noqa: E402
from tcbench.config import CFG  # noqa: E402
from tcbench.data import load, subsample, val_budget  # noqa: E402
from tcbench.pretrained import run_pretrained  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="+", default=CFG["datasets"])
ap.add_argument("--models", nargs="+", default=CFG["pretrained"]["models"])
ap.add_argument("--sizes", nargs="+", default=["100", "300", "1000", "3000"])
ap.add_argument("--seeds", nargs="+", type=int, default=CFG["seeds"])
ap.add_argument("-v", "--verbose", action="store_true")
args = ap.parse_args()
pcfg = CFG["pretrained"]

for ds in args.datasets:
    df = load(ds)
    k = df.label.nunique()
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
    for name in args.models:
        tag = name.split("/")[-1]
        for s in args.sizes:
            n = None if s == "full" else int(s)
            if n is not None and n >= len(train):
                continue
            for seed in args.seeds:
                if store.key(n, seed) in store.done(ds, tag):   # re-read: sweeps can overlap
                    continue
                tr, va = subsample(train, n, seed), val_budget(val, n, seed)
                t0 = time.time()
                rec, pred = run_pretrained(name, tr, va, test, k, pcfg, pcfg["max_len"][ds], seed,
                                           print if args.verbose else None)
                rec.update({"dataset": ds, "model": tag, "n": n, "n_train": len(tr),
                            "n_val": len(va), "seed": seed, "hf_name": name})
                store.save(ds, tag, rec, pred)
                print(f"{ds:8s} {tag:24s} n={len(tr):6d} s={seed} "
                      f"acc={rec['test']['accuracy']:.4f} ({time.time() - t0:.0f}s)", flush=True)
