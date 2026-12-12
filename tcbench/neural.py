"""Neural models trained from random initialisation.

Two of them, both without any pretraining:

* fastText-style bag of hashed unigrams + bigrams (Joulin et al., 2017).
  A shallow network, the usual "first neural baseline".
* A small Transformer encoder with its own BPE vocabulary. Same architecture
  family as BERT, only 2 layers and no pretraining. It is the ablation that
  separates "attention architecture" from "pretraining on lots of text".

The training loop in `fit` is shared with tcbench/pretrained.py.
"""
import copy
import math
import os
import re
import time
import warnings
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

from .metrics import scores

warnings.filterwarnings("ignore", message="Sparse invariant checks")

# one thread by default: every latency in the report is single-core, and two
# processes sharing the 2-core box were thrashing each other's OpenMP pools
torch.set_num_threads(int(os.environ.get("TC_THREADS", 1)))

# ----------------------------------------------------------------- training


def batches(n, bs, shuffle, rng):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def predict(model, encode, texts, bs=128):
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            out.append(model(*encode(texts[i:i + bs])).argmax(-1).numpy())
    return np.concatenate(out)


def fit(model, encode, train, val, *, lr, bs, max_epochs, patience, seed,
        warmup=0.06, min_steps=400, weight_decay=0.01, adagrad=False, log=None):
    """Train with AdamW + linear warmup/decay, early stop on val macro-F1.

    `encode(list_of_texts)` returns the positional args for model.forward.
    Small training sets get extra epochs so every run sees at least
    `min_steps` updates; otherwise n=100 would stop after a dozen steps.
    """
    rng = np.random.RandomState(seed)
    xtr, ytr = train.text.tolist(), torch.tensor(train.label.values)
    xva, yva = val.text.tolist(), val.label.values

    steps_per_epoch = math.ceil(len(xtr) / bs)
    epochs = min(200, max(max_epochs, math.ceil(min_steps / steps_per_epoch)))
    patience = max(patience, math.ceil(100 / steps_per_epoch))
    total = epochs * steps_per_epoch

    params = list(model.parameters())
    if adagrad:
        # Adagrad for the fastText model. Plain SGD (what fastText itself uses)
        # was unstable here: with mean pooling over ~400 n-grams per IMDB
        # review each embedding row gets a step ~10^4 times smaller than the
        # output layer. Adagrad's per-coordinate scaling fixes that, and unlike
        # SparseAdam it is fast on sparse gradients.
        opts = [torch.optim.Adagrad(params, lr=lr)]
    else:
        opts = [torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)]
    warm = max(1, int(warmup * total))
    sched = [torch.optim.lr_scheduler.LambdaLR(
        o, lambda s: min((s + 1) / warm, max(0.0, (total - s) / (total - warm))))
        for o in opts]

    best, best_state, bad, step = -1.0, None, 0, 0
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for b in batches(len(xtr), bs, True, rng):
            logits = model(*encode([xtr[i] for i in b]))
            loss = F.cross_entropy(logits, ytr[b])
            for o in opts:
                o.zero_grad()
            loss.backward()
            if not adagrad:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
            for o, s in zip(opts, sched):
                o.step()
                s.step()
            step += 1
        f1 = scores(yva, predict(model, encode, xva))["macro_f1"]
        if log:
            log(f"  epoch {ep + 1}/{epochs} loss={loss.item():.3f} val_f1={f1:.4f}")
        if f1 > best:
            best, best_state, bad = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return {"val_macro_f1": best, "epochs_run": ep + 1, "steps": step,
            "train_sec": time.perf_counter() - t0}


def evaluate(model, encode, test, extra_bytes=0):
    t0 = time.perf_counter()
    pred = predict(model, encode, test.text.tolist())
    infer = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "test": scores(test.label.values, pred),
        "infer_ms_per_1k": 1000 * infer / len(test) * 1000,
        "n_params": int(n_params),
        "size_mb": (4 * n_params + extra_bytes) / 2**20,
    }, pred


# ----------------------------------------------------------------- fastText

_tok = re.compile(r"[a-z0-9']+")


class FastText(nn.Module):
    def __init__(self, n_classes, dim, buckets):
        super().__init__()
        self.buckets = buckets
        self.emb = nn.EmbeddingBag(buckets, dim, mode="mean", sparse=True)
        self.out = nn.Linear(dim, n_classes)
        nn.init.uniform_(self.emb.weight, -1 / dim, 1 / dim)

    def encode(self, texts):
        ids, offsets = [], []
        for t in texts:
            w = _tok.findall(t.lower())
            grams = w + [a + " " + b for a, b in zip(w, w[1:])]
            offsets.append(len(ids))
            ids.extend(zlib.crc32(g.encode()) % self.buckets for g in grams or ["<empty>"])
        return torch.tensor(ids), torch.tensor(offsets)

    def forward(self, ids, offsets):
        return self.out(self.emb(ids, offsets))


def run_fasttext(train, val, test, n_classes, cfg, seed, log=None):
    # small lr grid on validation, same treatment the sparse models get
    best, tune_sec = None, 0.0
    for lr in cfg["lr"]:
        torch.manual_seed(seed)
        m = FastText(n_classes, cfg["dim"], cfg["buckets"])
        info = fit(m, m.encode, train, val, lr=lr, bs=32, max_epochs=cfg["max_epochs"],
                   patience=cfg["patience"], seed=seed, adagrad=True, log=log)
        tune_sec += info["train_sec"]
        if best is None or info["val_macro_f1"] > best[1]["val_macro_f1"]:
            best = (m, info, lr)
    m, info, lr = best
    res, pred = evaluate(m, m.encode, test)
    res.update(info)
    res.update({"params": {"lr": lr}, "tune_sec": tune_sec})
    return res, pred, m


# ------------------------------------------------------- tiny transformer


def train_bpe(texts, vocab_size):
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.Sequence([normalizers.NFD(), normalizers.Lowercase(),
                                           normalizers.StripAccents()])
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, special_tokens=["[PAD]", "[UNK]"],
        show_progress=False))
    return tok


class TinyEncoder(nn.Module):
    def __init__(self, vocab, n_classes, d_model, layers, heads, ff, dropout, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, n_classes)
        self.tok = None   # set by run_scratch, kept so a saved model can encode text

    def encode(self, texts):
        enc = self.tok.encode_batch(texts)
        L = max(1, max(len(e.ids) for e in enc))
        ids = torch.zeros(len(enc), L, dtype=torch.long)
        for i, e in enumerate(enc):
            ids[i, :len(e.ids)] = torch.tensor(e.ids)
        return ids, ids != 0

    def forward(self, ids, mask):
        pos = torch.arange(ids.size(1)).unsqueeze(0)
        h = self.enc(self.tok_emb(ids) + self.pos_emb(pos), src_key_padding_mask=~mask)
        h = self.norm(h)
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)   # mean over real tokens
        return self.out(self.drop(pooled))


def run_scratch(train, val, test, n_classes, cfg, max_len, seed, log=None):
    torch.manual_seed(seed)
    tok = train_bpe(train.text.tolist(), cfg["vocab_size"])
    tok.enable_truncation(max_len)

    m = TinyEncoder(tok.get_vocab_size(), n_classes, cfg["d_model"], cfg["layers"],
                    cfg["heads"], cfg["ff"], cfg["dropout"], max_len)
    m.tok = tok
    info = fit(m, m.encode, train, val, lr=cfg["lr"], bs=cfg["batch_size"],
               max_epochs=cfg["max_epochs"], patience=cfg["patience"], seed=seed, log=log)
    res, pred = evaluate(m, m.encode, test, extra_bytes=len(tok.to_str()))
    res.update(info)
    res["vocab"] = tok.get_vocab_size()
    return res, pred, m
