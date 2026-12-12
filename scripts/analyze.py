"""Turn results/ into the tables and figures in reports/.

    python scripts/analyze.py

Reads every results/<dataset>/<model>.jsonl, so pretrained runs show up here
automatically once they exist.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tcbench import metrics, store  # noqa: E402
from tcbench.data import DATASETS, load  # noqa: E402

REP, FIG = ROOT / "reports", ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SPARSE = ["nb", "tfidf_lr", "tfidf_svm", "nbsvm", "char_lr"]
SCRATCH = ["fasttext", "scratch_tf"]
NAMES = {
    "nb": "Multinomial NB", "tfidf_lr": "TF-IDF + LR", "tfidf_svm": "TF-IDF + linear SVM",
    "nbsvm": "NB-SVM", "char_lr": "Char n-gram + LR", "fasttext": "fastText-style",
    "scratch_tf": "Transformer (no pretraining)", "distilbert-base-uncased": "DistilBERT (pretrained)",
}
DS_NAMES = {"ag_news": "AG News", "sst2": "SST-2", "imdb": "IMDB"}
# one colour and marker per model, the same in every figure
STYLE = {
    "nb": ("#257de0", "o"), "tfidf_svm": ("#f47230", "s"), "nbsvm": ("#00b894", "^"),
    "fasttext": ("#f2a600", "D"), "scratch_tf": ("#ee7fac", "v"), "char_lr": ("#008a17", "P"),
    "tfidf_lr": ("#6a4ce2", "X"),
}
PRETRAINED_STYLE = ("#ec4647", "*")


def color(m):
    return STYLE.get(m, PRETRAINED_STYLE)[0]


def marker(m):
    return STYLE.get(m, PRETRAINED_STYLE)[1]


def bottom_legend(fig, ax):
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0))

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.labelcolor": "#333333", "xtick.color": "#555555",
    "ytick.color": "#555555", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def family(m):
    return "sparse" if m in SPARSE else "scratch" if m in SCRATCH else "pretrained"


def models_for(ds):
    found = [p.stem for p in (ROOT / "results" / ds).glob("*.jsonl")]
    order = SPARSE + SCRATCH
    return [m for m in order if m in found] + sorted(m for m in found if m not in order)


def name(m):
    return NAMES.get(m, m)


tests = {ds: load(ds).query("split == 'test'").reset_index(drop=True) for ds in DATASETS}
summary = {}

# ------------------------------------------------------------ full-data table
rows = []
for ds in DATASETS:
    y = tests[ds].label.values
    for m in models_for(ds):
        full = [r for r in store.records(ds, m) if r["n"] is None]
        if not full:
            continue
        r = full[0]
        p = store.preds(ds, m)[store.key(None, r["seed"])]
        lo, hi = metrics.bootstrap_ci(y, p)
        rows.append({
            "dataset": ds, "model": m, "family": family(m), "n_train": r["n_train"],
            "accuracy": r["test"]["accuracy"], "ci_low": lo, "ci_high": hi,
            "macro_f1": r["test"]["macro_f1"], "mcc": r["test"]["mcc"],
            "train_sec": r["train_sec"], "tune_sec": r.get("tune_sec", r["train_sec"]),
            "infer_ms_per_1k": r["infer_ms_per_1k"], "size_mb": r["size_mb"],
            "params": json.dumps(r.get("params", {})),
        })
full = pd.DataFrame(rows)
# prefer the clean single-job timings from robustness.py where they exist
tim_f = REP / "timing.json"
if tim_f.exists():
    tim = json.loads(tim_f.read_text())
    for i, r in full.iterrows():
        t = tim.get(r.dataset, {}).get(r.model)
        if t:
            full.loc[i, "train_sec"] = t["train_sec"]
            full.loc[i, "infer_ms_per_1k"] = t["infer_ms_per_1k"]
full.to_csv(REP / "results_full.csv", index=False, float_format="%.4f")

with open(REP / "results_full.md", "w") as fh:
    for ds in DATASETS:
        d = full[full.dataset == ds].sort_values("accuracy", ascending=False)
        fh.write(f"\n### {DS_NAMES[ds]} (n_train = {d.n_train.iloc[0]:,}, test = {len(tests[ds]):,})\n\n")
        fh.write("| Model | Accuracy [95% CI] | Macro-F1 | Train (s) | Infer (ms / 1k docs) | Size (MB) |\n")
        fh.write("|---|---|---|---|---|---|\n")
        for _, r in d.iterrows():
            fh.write(f"| {name(r.model)} | {100*r.accuracy:.2f} [{100*r.ci_low:.2f}, {100*r.ci_high:.2f}] | "
                     f"{100*r.macro_f1:.2f} | {r.train_sec:.1f} | {r.infer_ms_per_1k:.0f} | {r.size_mb:.1f} |\n")

# ------------------------------------------------ significance at full data
sig = []
for ds in DATASETS:
    y = tests[ds].label.values
    d = full[full.dataset == ds].sort_values("accuracy", ascending=False)
    best = d.iloc[0].model
    pb = store.preds(ds, best)["nfull_s0"]
    for m in d.model.iloc[1:]:
        pm = store.preds(ds, m)["nfull_s0"]
        mc = metrics.mcnemar(y, pb, pm)
        diff, (lo, hi) = metrics.paired_bootstrap(y, pb, pm)
        sig.append({"dataset": ds, "best": best, "other": m, "acc_diff": diff,
                    "diff_ci_low": lo, "diff_ci_high": hi, "best_only_right": mc["a_only"],
                    "other_only_right": mc["b_only"], "p": mc["p"]})
sig = pd.DataFrame(sig)
sig["p_holm"] = np.concatenate([metrics.holm(g.p.values) for _, g in sig.groupby("dataset", sort=False)])
sig["significant"] = sig.p_holm < 0.05
sig.to_csv(REP / "significance.csv", index=False, float_format="%.5g")

# ------------------------------------------------------- learning curves
lc = []
for ds in DATASETS:
    for m in models_for(ds):
        for r in store.records(ds, m):
            lc.append({"dataset": ds, "model": m, "n": r["n_train"], "full": r["n"] is None,
                       "seed": r["seed"], "accuracy": r["test"]["accuracy"],
                       "macro_f1": r["test"]["macro_f1"]})
lc = pd.DataFrame(lc)
curve = lc.groupby(["dataset", "model", "n"]).accuracy.agg(["mean", "std", "count"]).reset_index()
curve.to_csv(REP / "learning_curves.csv", index=False, float_format="%.4f")


def paired_gap(ds, a, b):
    """Mean and min/max over seeds of acc(a) - acc(b) at each n. Same seed means
    the same training subset, so the difference is paired."""
    x = lc[(lc.dataset == ds) & (lc.model == a)].set_index(["n", "seed"]).accuracy
    z = lc[(lc.dataset == ds) & (lc.model == b)].set_index(["n", "seed"]).accuracy
    g = (x - z).dropna().groupby(level=0)
    return g.agg(["mean", "min", "max", "count"])


plot_models = ["nb", "tfidf_svm", "nbsvm", "fasttext", "scratch_tf"]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
for ax, ds in zip(axes, DATASETS):
    ms = [m for m in models_for(ds) if m in plot_models or family(m) == "pretrained"]
    for m in ms:
        c = curve[(curve.dataset == ds) & (curve.model == m)]
        ax.fill_between(c.n, c["mean"] - c["std"].fillna(0), c["mean"] + c["std"].fillna(0),
                        color=color(m), alpha=0.12, linewidth=0)
        ax.plot(c.n, c["mean"], color=color(m), marker=marker(m), markersize=5, linewidth=2,
                label=name(m))
    ax.set_xscale("log")
    ax.set_title(DS_NAMES[ds], loc="left", fontsize=11, color="#222222")
    ax.set_xlabel("training examples (log scale)")
axes[0].set_ylabel("test accuracy")
axes[0].legend(loc="lower right", fontsize=8.5)
fig.suptitle("Learning curves: mean of 3 subsamples (band = ±1 sd); last point is the full train split",
             x=0.01, ha="left", fontsize=10, color="#555555")
fig.savefig(FIG / "learning_curves.png")
plt.close(fig)

# ----------------------------------------------- accuracy vs inference cost
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, ds in zip(axes, DATASETS):
    d = full[full.dataset == ds]
    for m in models_for(ds):
        r = d[d.model == m]
        if r.empty:
            continue
        ax.scatter(r.infer_ms_per_1k, 100 * r.accuracy, s=60, color=color(m),
                   marker=marker(m), edgecolor="white", linewidth=1.5, zorder=3, label=name(m))
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(DS_NAMES[ds], loc="left", fontsize=11, color="#222222")
    ax.set_xlabel("inference, ms per 1,000 docs (1 CPU core, log)")
axes[0].set_ylabel("test accuracy (%)")
bottom_legend(fig, axes[0])
fig.savefig(FIG / "cost_vs_accuracy.png")
plt.close(fig)

# ----------------------------------------------------------- error slices
NEG = re.compile(r"\b(?:not|no|never|nothing|neither|nor|none|n't|cannot|without)\b")
slices = {}
for ds in DATASETS:
    t = tests[ds]
    y = t.label.values
    words = t.text.str.split().str.len().values
    q = np.quantile(words, [0.25, 0.5, 0.75])
    bucket = np.digitize(words, q)
    out = {"length_edges_words": q.tolist(), "by_length": {}, "negation": {}}
    neg = t.text.str.lower().str.contains(NEG).values
    out["negation_share"] = float(neg.mean())
    for m in full[full.dataset == ds].model:
        p = store.preds(ds, m)["nfull_s0"]
        out["by_length"][m] = [float((p[bucket == b] == y[bucket == b]).mean()) for b in range(4)]
        out["negation"][m] = {"with": float((p[neg] == y[neg]).mean()),
                              "without": float((p[~neg] == y[~neg]).mean())}
    # how much do the best sparse and best neural model disagree?
    d = full[full.dataset == ds]
    bs = d[d.family == "sparse"].sort_values("accuracy").model.iloc[-1]
    bn = d[d.family != "sparse"].sort_values("accuracy").model.iloc[-1]
    ps, pn = store.preds(ds, bs)["nfull_s0"], store.preds(ds, bn)["nfull_s0"]
    out["pair"] = {"sparse": bs, "neural": bn,
                   "both_right": float(np.mean((ps == y) & (pn == y))),
                   "only_sparse": float(np.mean((ps == y) & (pn != y))),
                   "only_neural": float(np.mean((ps != y) & (pn == y))),
                   "both_wrong": float(np.mean((ps != y) & (pn != y)))}
    slices[ds] = out
(REP / "slices.json").write_text(json.dumps(slices, indent=2))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=False)
for ax, ds in zip(axes, DATASETS):
    ms = [m for m in models_for(ds) if (m in ("tfidf_svm", "nbsvm", "fasttext", "scratch_tf")
          or family(m) == "pretrained") and m in slices[ds]["by_length"]]
    w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        ax.bar(np.arange(4) + i * w - 0.4 + w / 2, 100 * np.array(slices[ds]["by_length"][m]),
               width=w - 0.02, color=color(m),
               label=name(m))
    e = [int(v) for v in slices[ds]["length_edges_words"]]
    ax.set_xticks(range(4), [f"≤{e[0]}", f"{e[0]+1}-{e[1]}", f"{e[1]+1}-{e[2]}", f">{e[2]}"])
    lo = min(min(v) for v in (slices[ds]["by_length"][m] for m in ms))
    ax.set_ylim(100 * lo - 4, None)
    ax.set_title(DS_NAMES[ds], loc="left", fontsize=11, color="#222222")
    ax.set_xlabel("document length, words (test quartiles)")
axes[0].set_ylabel("test accuracy (%)")
bottom_legend(fig, axes[0])
fig.savefig(FIG / "accuracy_by_length.png")
plt.close(fig)

# ------------------------------------------------------------ robustness
rob_f = REP / "robustness.json"
if rob_f.exists():
    rob = json.loads(rob_f.read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, ds in zip(axes, DATASETS):
        for m in plot_models + ["char_lr"]:
            if m not in rob.get(ds, {}):
                continue
            rates = sorted(rob[ds][m], key=float)
            acc = [100 * rob[ds][m][r] for r in rates]
            ax.plot([100 * float(r) for r in rates], acc, color=color(m), marker=marker(m),
                    linewidth=2, markersize=5, label=name(m))
        ax.set_title(DS_NAMES[ds], loc="left", fontsize=11, color="#222222")
        ax.set_xlabel("words with a typo (%)")
    axes[0].set_ylabel("test accuracy (%)")
    bottom_legend(fig, axes[0])
    fig.savefig(FIG / "robustness.png")
    plt.close(fig)

# --------------------------------------------------------- headline numbers
for ds in DATASETS:
    d = full[full.dataset == ds]
    bs = d[d.family == "sparse"].sort_values("accuracy").iloc[-1]
    s = {"best_sparse": bs.model, "best_sparse_acc": bs.accuracy}
    for m in d[d.family != "sparse"].model:
        g = paired_gap(ds, m, bs.model)
        s[f"gap_{m}_vs_{bs.model}"] = {int(k): {kk: float(v) for kk, v in row.items()}
                                       for k, row in g.iterrows()}
    summary[ds] = s
(REP / "summary.json").write_text(json.dumps(summary, indent=2))
print(open(REP / "results_full.md").read())
print(sig.to_string(index=False))
