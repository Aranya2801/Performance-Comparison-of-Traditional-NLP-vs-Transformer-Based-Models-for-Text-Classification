"""Sparse n-gram pipelines: the "traditional NLP" side of the comparison.

Each entry in MODELS builds a fresh (vectorizer, classifier) pair for one
hyperparameter setting. Tuning is a plain loop over the grid, scored on the
validation split; the test split is only touched once, with the winner.
"""
import pickle
import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from .metrics import scores


def _min_df(n):
    # min_df=2 throws away most of the vocabulary when there are 100 examples
    return 1 if n < 1000 else 2


def word_tfidf(n, ngram=(1, 2)):
    return TfidfVectorizer(ngram_range=ngram, min_df=_min_df(n), max_df=0.9,
                           sublinear_tf=True, strip_accents="unicode")


class NBSVM:
    """NB-weighted logistic regression (Wang & Manning, 2012).

    Binary bag-of-ngrams, each feature scaled by its log-count ratio for the
    class, then a linear classifier. One-vs-rest for more than two classes.
    Still one of the strongest linear baselines for sentiment.
    """

    def __init__(self, C=1.0, alpha=1.0):
        self.C, self.alpha = C, alpha

    def _ratio(self, X, pos):
        p = self.alpha + X[pos].sum(0)
        q = self.alpha + X[~pos].sum(0)
        return np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        targets = [self.classes_[1]] if len(self.classes_) == 2 else self.classes_
        self.r_, self.clf_ = [], []
        for c in targets:
            r = self._ratio(X, y == c)
            clf = LogisticRegression(C=self.C, max_iter=2000)
            clf.fit(X @ sparse.diags(r), (y == c).astype(int))
            self.r_.append(r)
            self.clf_.append(clf)
        return self

    def decision_function(self, X):
        return np.column_stack([clf.decision_function(X @ sparse.diags(r))
                                for r, clf in zip(self.r_, self.clf_)])

    def predict(self, X):
        d = self.decision_function(X)
        if len(self.classes_) == 2:
            return self.classes_[(d[:, 0] > 0).astype(int)]
        return self.classes_[d.argmax(1)]


def _lr(C):
    return LogisticRegression(C=C, max_iter=3000)


# name -> (grid, builder(n, params) -> (vectorizer, classifier))
MODELS = {
    "nb": (
        [{"alpha": a} for a in (0.03, 0.1, 0.3, 1.0, 3.0)],
        lambda n, p: (CountVectorizer(ngram_range=(1, 2), min_df=_min_df(n)),
                      MultinomialNB(alpha=p["alpha"])),
    ),
    "tfidf_lr": (
        [{"C": c} for c in (0.25, 1, 4, 16, 64, 256)],
        lambda n, p: (word_tfidf(n), _lr(p["C"])),
    ),
    "tfidf_svm": (
        [{"C": c} for c in (0.03, 0.1, 0.3, 1, 3, 10)],
        lambda n, p: (word_tfidf(n), LinearSVC(C=p["C"], max_iter=5000)),
    ),
    "nbsvm": (
        [{"C": c} for c in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30)],
        lambda n, p: (CountVectorizer(ngram_range=(1, 3), min_df=_min_df(n), binary=True,
                                      max_features=800_000),
                      NBSVM(C=p["C"])),
    ),
    "char_lr": (
        [{"C": c} for c in (0.5, 2, 8, 32, 128)],
        lambda n, p: (TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=_min_df(n),
                                      sublinear_tf=True, max_features=300_000),
                      _lr(p["C"])),
    ),
}

PRETTY = {
    "nb": "Multinomial NB (1-2 gram counts)",
    "tfidf_lr": "TF-IDF + Logistic Regression",
    "tfidf_svm": "TF-IDF + Linear SVM",
    "nbsvm": "NB-SVM (1-3 grams)",
    "char_lr": "Char 2-5 gram TF-IDF + LR",
}


def run(name, train, val, test):
    """Tune on val, refit nothing (vectorizer is fit on train only), score test."""
    grid, build = MODELS[name]
    n = len(train)
    xtr, ytr = train.text.tolist(), train.label.values

    t0 = time.perf_counter()
    # every grid point shares one vectorizer setting, so fit it once
    vec, _ = build(n, grid[0])
    Xtr = vec.fit_transform(xtr)
    Xva = vec.transform(val.text.tolist())
    if hasattr(vec, "stop_words_"):
        vec.stop_words_ = None   # only kept for introspection, can be huge
    vec_sec = time.perf_counter() - t0

    best = None
    for params in grid:
        _, clf = build(n, params)
        t1 = time.perf_counter()
        clf.fit(Xtr, ytr)
        fit_sec = time.perf_counter() - t1
        s = scores(val.label.values, clf.predict(Xva))["macro_f1"]
        if best is None or s > best[0]:
            best = (s, params, clf, fit_sec)
    tune_sec = time.perf_counter() - t0
    val_f1, params, clf, fit_sec = best

    t2 = time.perf_counter()
    pred = clf.predict(vec.transform(test.text.tolist()))
    infer_sec = time.perf_counter() - t2

    return {
        "params": params,
        "val_macro_f1": val_f1,
        "test": scores(test.label.values, pred),
        "train_sec": vec_sec + fit_sec,      # one fit with the chosen setting
        "tune_sec": tune_sec,                # whole grid
        "infer_ms_per_1k": 1000 * infer_sec / len(test) * 1000,
        "size_mb": len(pickle.dumps((vec, clf))) / 2**20,
        "n_features": int(Xtr.shape[1]),
    }, pred
