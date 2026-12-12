"""Loading, cleaning and splitting the three datasets.

Raw files come from scripts/fetch_data.sh and live in data/raw/ (not committed).
The split assignment for every example is written to data/splits/<name>.csv so
anyone re-running the code gets exactly the same train/val/test rows.
"""
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"

DATASETS = ("ag_news", "sst2", "imdb")
LABELS = {
    "ag_news": ["World", "Sports", "Business", "Sci/Tech"],
    "sst2": ["negative", "positive"],
    "imdb": ["negative", "positive"],
}

_ws = re.compile(r"\s+")


def clean_ag(text):
    # the CharCNN csv has literal backslashes where newlines used to be and
    # html entities with the '&' stripped off (" #39;" instead of "&#39;")
    text = text.replace("\\", " ")
    text = re.sub(r"(?<!&)#(\d+);", r"&#\1;", text)
    text = re.sub(r"\b(quot|amp|lt|gt);", r"&\1;", text)
    text = html.unescape(text)
    return _ws.sub(" ", text).strip()


def clean_imdb(text):
    text = re.sub(r"<br\s*/?>", " ", text)
    text = html.unescape(text)
    return _ws.sub(" ", text).strip()


def norm_key(text):
    """Key used for duplicate detection: lowercase, alphanumerics only."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _read_raw(name):
    if name == "ag_news":
        frames = []
        for part in ("train", "test"):
            df = pd.read_csv(RAW / f"ag_{part}.csv", header=None, names=["label", "title", "desc"])
            df["text"] = (df.title.map(clean_ag) + ". " + df.desc.map(clean_ag)).str.strip()
            df["label"] = df.label - 1
            df["official"] = part
            frames.append(df[["text", "label", "official"]])
        return pd.concat(frames, ignore_index=True)

    if name == "sst2":
        frames = []
        for part in ("train", "dev", "test"):
            df = pd.read_csv(RAW / f"sst2_{part}.tsv", sep="\t", header=None,
                             names=["text", "label"], quoting=3)
            df["official"] = part
            frames.append(df)
        return pd.concat(frames, ignore_index=True)

    if name == "imdb":
        df = pd.read_csv(RAW / "imdb.csv")
        df["text"] = df.review.map(clean_imdb)
        df["label"] = (df.sentiment == "positive").astype(int)
        df["official"] = "all"   # this copy has the 25k/25k halves merged
        return df[["text", "label", "official"]]

    raise ValueError(f"unknown dataset {name!r}")


def build_splits(name, val_frac=0.05, seed=13):
    """Assign train/val/test to every row and drop duplicates.

    Returns the table and a dict with what was removed, for the report.
    """
    df = _read_raw(name)
    df["key"] = df.text.map(norm_key)
    log = {"raw_rows": len(df)}

    # same text with two different labels: no way to know which is right
    conflict = df.groupby("key").label.transform("nunique") > 1
    log["label_conflicts"] = int(conflict.sum())
    df = df[~conflict]

    rng = np.random.RandomState(seed)

    if name == "imdb":
        before = len(df)
        df = df.drop_duplicates("key").reset_index(drop=True)
        log["exact_duplicates"] = before - len(df)
        split = np.empty(len(df), dtype=object)
        for lab in (0, 1):
            idx = rng.permutation(np.where(df.label.values == lab)[0])
            n_test, n_val = int(0.2 * len(idx)), int(0.1 * len(idx))
            split[idx[:n_test]] = "test"
            split[idx[n_test:n_test + n_val]] = "val"
            split[idx[n_test + n_val:]] = "train"
        df["split"] = split
    else:
        # keep the official test set untouched, remove anything from the
        # training side that also shows up in test (or twice in train)
        test_keys = set(df.loc[df.official == "test", "key"])
        is_test = df.official == "test"
        leak = (~is_test) & df.key.isin(test_keys)
        log["train_test_overlap_removed"] = int(leak.sum())
        df = df[~leak]
        before = len(df)
        df = pd.concat([df[df.official == "test"].drop_duplicates("key"),
                        df[df.official != "test"].drop_duplicates("key")])
        log["exact_duplicates"] = before - len(df)
        df = df.reset_index(drop=True)
        df["split"] = df.official.replace({"dev": "val"})

        if name == "ag_news":   # no official dev set, carve one out of train
            tr = np.where(df.split == "train")[0]
            for lab in sorted(df.label.unique()):
                idx = rng.permutation(tr[df.label.values[tr] == lab])
                df.loc[idx[:int(val_frac * len(idx))], "split"] = "val"

    df = df.drop(columns=["key", "official"]).reset_index(drop=True)
    df.insert(0, "id", np.arange(len(df)))
    log.update({s: int((df.split == s).sum()) for s in ("train", "val", "test")})
    return df, log


def load(name):
    """Cleaned table with a fixed `split` column (needs make_splits.py first)."""
    df, _ = build_splits(name)
    saved = pd.read_csv(SPLITS / f"{name}.csv")
    if len(saved) != len(df) or (saved.split.values != df.split.values).any():
        raise RuntimeError(f"{name}: raw data does not match data/splits/{name}.csv. "
                           "Different download? Re-run scripts/fetch_data.sh.")
    return df


def subsample(train, n, seed):
    """Stratified subset of size n (n=None or >= len means everything)."""
    if n is None or n >= len(train):
        return train
    rng = np.random.RandomState(1000 + seed)
    frac = n / len(train)
    parts = []
    for _, g in train.groupby("label"):
        k = max(1, int(round(frac * len(g))))
        parts.append(g.iloc[rng.choice(len(g), size=k, replace=False)])
    out = pd.concat(parts)
    # rounding can leave us one or two off
    if len(out) > n:
        out = out.iloc[rng.choice(len(out), size=n, replace=False)]
    return out.sample(frac=1.0, random_state=seed)


def val_budget(val, n, seed):
    """Validation set that scales with the training budget.

    Tuning a 100-example model on 6,000 labelled validation examples is not a
    realistic low-resource setting, so the validation set used for model
    selection is a quarter of the training size (at least 100, at most all of
    it). Every model family gets the same validation rows.
    """
    if n is None:
        return val
    k = min(len(val), max(100, n // 4))
    return subsample(val, k, seed + 500)
