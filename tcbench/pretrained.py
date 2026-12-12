"""Fine-tuning pretrained Hugging Face encoders (DistilBERT and friends).

Uses the same training loop, early stopping and validation budget as the
from-scratch models in neural.py, so the only thing that changes between
`scratch_tf` and a pretrained run is where the weights and vocabulary come from.
"""
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .neural import evaluate, fit


class HFClassifier(nn.Module):
    def __init__(self, name, n_classes):
        super().__init__()
        self.net = AutoModelForSequenceClassification.from_pretrained(name, num_labels=n_classes)

    def forward(self, ids, mask):
        return self.net(input_ids=ids, attention_mask=mask).logits


def run_pretrained(name, train, val, test, n_classes, cfg, max_len, seed, log=None):
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)

    def encode(texts):
        enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"]

    m = HFClassifier(name, n_classes)
    # pretrained models need far fewer updates than random init; 3 epochs is
    # the usual recipe, with a floor of 150 steps for the tiny subsets
    info = fit(m, encode, train, val, lr=cfg["lr"], bs=cfg["batch_size"],
               max_epochs=cfg["epochs"], patience=1, seed=seed, warmup=cfg["warmup"],
               min_steps=150, log=log)
    res, pred = evaluate(m, encode, test)
    res.update(info)
    return res, pred
