import numpy as np
import pandas as pd
import pytest

from tcbench import metrics
from tcbench.classical import NBSVM
from tcbench.data import RAW, clean_ag, clean_imdb, norm_key, subsample, val_budget
from tcbench.perturb import add_typos


def toy(n=400, seed=0):
    rng = np.random.RandomState(seed)
    pos = ["great", "fun", "loved", "brilliant", "superb"]
    neg = ["awful", "boring", "hated", "dull", "terrible"]
    filler = ["the", "movie", "was", "plot", "acting", "and", "a", "it"]
    rows = []
    for i in range(n):
        y = i % 2
        words = list(rng.choice(filler, 6)) + list(rng.choice(pos if y else neg, 2))
        rng.shuffle(words)
        rows.append((" ".join(words), y))
    return pd.DataFrame(rows, columns=["text", "label"])


# ---------------------------------------------------------------- cleaning

def test_clean_ag_fixes_broken_entities_and_backslashes():
    raw = "Wall St.\\band of ultra-cynics #39;s view, quot;hi quot;"
    assert clean_ag(raw) == "Wall St. band of ultra-cynics 's view, \"hi \""


def test_clean_imdb_strips_br_tags():
    assert clean_imdb("Good.<br /><br />Really &amp; truly.") == "Good. Really & truly."


def test_norm_key_ignores_case_and_punctuation():
    assert norm_key("A great film!!") == norm_key("a  great, film")


# ---------------------------------------------------------------- sampling

def test_subsample_is_stratified_and_exact():
    df = toy(1000)
    s = subsample(df, 100, seed=3)
    assert len(s) == 100
    assert abs(s.label.mean() - 0.5) <= 0.02


def test_subsample_same_seed_same_rows():
    df = toy(1000)
    assert subsample(df, 50, 1).index.equals(subsample(df, 50, 1).index)
    assert not subsample(df, 50, 1).index.equals(subsample(df, 50, 2).index)


def test_full_size_returns_everything():
    df = toy(200)
    assert len(subsample(df, None, 0)) == 200
    assert len(subsample(df, 10_000, 0)) == 200


def test_val_budget_scales_with_train_size():
    val = toy(2000)
    assert len(val_budget(val, 100, 0)) == 100
    assert len(val_budget(val, 3000, 0)) == 750
    assert len(val_budget(val, None, 0)) == 2000


# ----------------------------------------------------------------- metrics

def test_holm_matches_hand_computation():
    # sorted p: .01*3=.03, .02*2=.04, .04*1=.04 (monotone)
    assert metrics.holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_mcnemar_counts_discordant_pairs():
    y = np.array([1, 1, 1, 1, 0, 0])
    a = np.array([1, 1, 1, 0, 0, 0])
    b = np.array([1, 0, 0, 1, 0, 0])
    r = metrics.mcnemar(y, a, b)
    assert (r["a_only"], r["b_only"]) == (2, 1)
    assert 0 < r["p"] <= 1


def test_identical_predictions_are_not_significant():
    y = np.array([0, 1, 1, 0])
    assert metrics.mcnemar(y, y, y)["p"] == 1.0


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 2, 500)
    p = np.where(rng.rand(500) < 0.8, y, 1 - y)
    lo, hi = metrics.bootstrap_ci(y, p, n_boot=500)
    assert lo < np.mean(p == y) < hi
    lo, hi = metrics.bootstrap_ci(y, p, metric="macro_f1", n_boot=500)
    assert lo < metrics.scores(y, p)["macro_f1"] < hi


# ------------------------------------------------------------------ models

def test_nbsvm_learns_toy_sentiment():
    from sklearn.feature_extraction.text import CountVectorizer
    tr, te = toy(400, 0), toy(200, 1)
    vec = CountVectorizer(binary=True)
    clf = NBSVM(C=1.0).fit(vec.fit_transform(tr.text), tr.label.values)
    assert (clf.predict(vec.transform(te.text)) == te.label.values).mean() > 0.95


def test_nbsvm_multiclass_shapes():
    from sklearn.feature_extraction.text import CountVectorizer
    df = pd.DataFrame({"text": ["red sky", "cold sea", "dry sand"] * 20, "label": [0, 1, 2] * 20})
    X = CountVectorizer().fit_transform(df.text)
    clf = NBSVM().fit(X, df.label.values)
    assert clf.decision_function(X).shape == (60, 3)
    assert (clf.predict(X) == df.label.values).all()


def test_neural_models_train_on_toy_data():
    torch = pytest.importorskip("torch")
    from tcbench import neural
    torch.set_num_threads(1)
    tr, va, te = toy(300, 0), toy(100, 1), toy(100, 2)
    ft = dict(dim=16, buckets=5000, lr=[0.2], max_epochs=5, patience=2)
    res, pred, _ = neural.run_fasttext(tr, va, te, 2, ft, seed=0)
    assert res["test"]["accuracy"] > 0.9 and len(pred) == 100
    sc = dict(vocab_size=200, d_model=32, layers=1, heads=2, ff=64, dropout=0.1, lr=1e-3,
              batch_size=32, max_epochs=5, patience=2)
    res, pred, net = neural.run_scratch(tr, va, te, 2, sc, max_len=32, seed=0)
    assert res["test"]["accuracy"] > 0.8
    assert net.encode(["great fun"])[0].shape[0] == 1


# ------------------------------------------------------------------ typos

def test_typos_are_deterministic_and_nested():
    t = "The acting was absolutely wonderful but the plot never came together at all"
    assert add_typos(t, 0.2, 7) == add_typos(t, 0.2, 7)
    assert add_typos(t, 0.0, 7) == t
    words = t.split()
    hit = {r: {i for i, (a, b) in enumerate(zip(words, add_typos(t, r, 7).split())) if a != b}
           for r in (0.1, 0.3, 0.6)}
    assert hit[0.1] <= hit[0.3] <= hit[0.6]


def test_typos_leave_short_words_alone():
    assert add_typos("a an to of it", 1.0, 0) == "a an to of it"


# ------------------------------------------------------------------ splits

@pytest.mark.skipif(not (RAW / "sst2_train.tsv").exists(), reason="raw data not downloaded")
def test_saved_splits_match_raw_data():
    from tcbench.data import load
    df = load("sst2")
    assert set(df.split) == {"train", "val", "test"}
    tr = set(df[df.split == "train"].text.map(norm_key))
    te = set(df[df.split == "test"].text.map(norm_key))
    assert not tr & te
