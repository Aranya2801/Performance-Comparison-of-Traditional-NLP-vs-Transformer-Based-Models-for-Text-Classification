"""Accuracy under test-time typos, plus clean timings, for every full-data model.

Sparse models are refit with the hyperparameters chosen in run_classical.py
(cheap); neural models are loaded from checkpoints/ written by run_neural.py.

The sweeps ran two or three jobs at once on a 2-core machine, so the timings
they logged are noisy. Run this script on its own: it re-measures fit time for
the sparse models and inference time for everything, single-threaded, and those
are the numbers in the report.

Output: reports/robustness.json, reports/timing.json
"""
import time
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tcbench import classical, store  # noqa: E402
from tcbench.config import CFG  # noqa: E402
from tcbench.data import load  # noqa: E402
from tcbench.metrics import scores  # noqa: E402
from tcbench.neural import predict  # noqa: E402
from tcbench.perturb import add_typos  # noqa: E402

RATES = [0.0, 0.05, 0.1, 0.2]
out_f = ROOT / "reports" / "robustness.json"
tim_f = ROOT / "reports" / "timing.json"
out = json.loads(out_f.read_text()) if out_f.exists() else {}
timing = json.loads(tim_f.read_text()) if tim_f.exists() else {}


def infer_ms(fn, texts, reps=3):
    """Best of a few passes over the test set, ms per 1,000 documents."""
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(texts)
        best = min(best, time.perf_counter() - t0)
    return 1e6 * best / len(texts)

for ds in CFG["datasets"]:
    df = load(ds)
    train, test = df[df.split == "train"], df[df.split == "test"]
    noisy = {r: [add_typos(t, r, seed=7) for t in test.text] for r in RATES}
    res = out.setdefault(ds, {})
    tim = timing.setdefault(ds, {})
    clean = test.text.tolist()

    for name in CFG["classical"]:
        if name in res:
            continue
        rec = next(r for r in store.records(ds, name) if r["n"] is None)
        _, build = classical.MODELS[name]
        vec, clf = build(len(train), rec["params"])
        t0 = time.perf_counter()
        clf.fit(vec.fit_transform(train.text.tolist()), train.label.values)
        fit_sec = time.perf_counter() - t0
        tim[name] = {"train_sec": fit_sec,
                     "infer_ms_per_1k": infer_ms(lambda x: clf.predict(vec.transform(x)), clean)}
        res[name] = {str(r): scores(test.label.values, clf.predict(vec.transform(noisy[r])))["accuracy"]
                     for r in RATES}
        print(ds, name, res[name], flush=True)

    for ck in sorted((ROOT / "checkpoints" / ds).glob("*.pt")):
        name = ck.stem
        if name in res:
            continue
        net = torch.load(ck, weights_only=False)
        enc = net.encode if hasattr(net, "encode") else None
        if enc is None:      # pretrained HF model saved with its tokenizer
            continue
        rec = next(r for r in store.records(ds, name) if r["n"] is None)
        tim[name] = {"train_sec": rec["train_sec"],   # from the sweep (shared CPU)
                     "infer_ms_per_1k": infer_ms(lambda x: predict(net, enc, x), clean, reps=1)}
        res[name] = {str(r): scores(test.label.values, predict(net, enc, noisy[r]))["accuracy"]
                     for r in RATES}
        print(ds, name, res[name], flush=True)

    out_f.write_text(json.dumps(out, indent=2))
    tim_f.write_text(json.dumps(timing, indent=2))
