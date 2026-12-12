"""Where run records and test predictions are kept.

results/<dataset>/<model>.jsonl   one json line per (train size, seed) run
results/<dataset>/<model>.npz     test-set predictions, key "n<size>_s<seed>"
"""
import fcntl
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"


def key(n, seed):
    return f"n{'full' if n is None else n}_s{seed}"


def done(dataset, model):
    f = ROOT / dataset / f"{model}.jsonl"
    if not f.exists():
        return set()
    return {key(r["n"], r["seed"]) for r in map(json.loads, f.read_text().splitlines())}


def save(dataset, model, record, pred):
    d = ROOT / dataset
    d.mkdir(parents=True, exist_ok=True)
    # lock: two sweeps for the same dataset can finish a run at the same moment
    with open(d / f".{model}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with open(d / f"{model}.jsonl", "a") as fh:
            fh.write(json.dumps(record) + "\n")
        f = d / f"{model}.npz"
        preds = dict(np.load(f)) if f.exists() else {}
        preds[key(record["n"], record["seed"])] = np.asarray(pred, dtype=np.int8)
        np.savez_compressed(f, **preds)


def records(dataset, model):
    f = ROOT / dataset / f"{model}.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []


def preds(dataset, model):
    f = ROOT / dataset / f"{model}.npz"
    return dict(np.load(f)) if f.exists() else {}
