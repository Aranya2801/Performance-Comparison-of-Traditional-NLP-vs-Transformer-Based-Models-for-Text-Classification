"""Scores, confidence intervals and significance tests."""
import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef


def scores(y, p):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro")),
        "mcc": float(matthews_corrcoef(y, p)),
    }


def _macro_f1_fast(y, p, k):
    # vectorised macro-F1 so 2,000 bootstrap draws stay cheap
    f1 = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        d = 2 * tp + fp + fn
        f1.append(2 * tp / d if d else 0.0)
    return float(np.mean(f1))


def bootstrap_ci(y, p, metric="accuracy", n_boot=2000, seed=0, alpha=0.05):
    """Percentile bootstrap over test examples."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    k = int(max(y.max(), p.max()) + 1)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if metric == "accuracy":
            vals[b] = np.mean(y[i] == p[i])
        else:
            vals[b] = _macro_f1_fast(y[i], p[i], k)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap(y, pa, pb, n_boot=2000, seed=0):
    """CI for accuracy(a) - accuracy(b) on the same test rows."""
    y, pa, pb = map(np.asarray, (y, pa, pb))
    ca, cb = (pa == y).astype(float), (pb == y).astype(float)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs[b] = ca[i].mean() - cb[i].mean()
    return float(ca.mean() - cb.mean()), tuple(np.quantile(diffs, [0.025, 0.975]).tolist())


def mcnemar(y, pa, pb):
    """McNemar's test on the discordant pairs.

    Exact binomial version when there are few disagreements, chi-square with
    continuity correction otherwise.
    """
    y, pa, pb = map(np.asarray, (y, pa, pb))
    a_only = int(np.sum((pa == y) & (pb != y)))
    b_only = int(np.sum((pa != y) & (pb == y)))
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    if n < 50:
        p = binomtest(a_only, n, 0.5).pvalue
    else:
        stat = (abs(a_only - b_only) - 1) ** 2 / n
        p = chi2.sf(stat, 1)
    return {"a_only": a_only, "b_only": b_only, "p": float(p)}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, same order as the input."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
