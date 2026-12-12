# Traditional NLP vs Transformer models for text classification

How far do classic sparse models (TF-IDF, Naive Bayes, NB-SVM, character n-grams) get compared to neural models on standard text classification, once both sides are tuned the same way and evaluated on the same splits? And how does the answer change with the amount of labelled data?

This repo has the code, the fixed splits, every run's predictions and the analysis behind the numbers below. Everything ran on a 2-core CPU with no GPU.

> Status: The comparison here is between seven models: five sparse ones, a fastText-style network, and a small Transformer encoder trained from scratch. The pretrained arm (DistilBERT, `scripts/run_pretrained.py`) is written and plugs into the same splits, budgets and analysis, but it has not been run yet. The machine I used could not reach the Hugging Face hub. Once it runs, `scripts/analyze.py` picks it up with no other changes. The from-scratch Transformer is there on purpose: it has the attention architecture but no pretraining, so it shows how much of the usual "transformers win" story the architecture explains by itself.

## Findings

1. With all the training data, the sparse linear models are the ones to beat. The best model on every dataset is a sparse one: TF-IDF + linear SVM on AG News (92.59%), char n-grams + LR on SST-2 (81.55%), NB-SVM on IMDB (91.81%). In each case the top four or five models sit within about 0.5 points of each other and are not significantly different after Holm correction. The fastText-style network is in that group on AG News and IMDB.
2. A Transformer without pretraining needs a lot of data and still doesn't catch up. On AG News it is 26 points behind the SVM at 100 examples and 1.6 points behind with all 113k. On SST-2, with only 6.9k sentences, it stays 8 to 13 points behind at every size. Attention alone doesn't explain the usual Transformer advantage on these tasks. Without pretraining it is the weakest model here.
3. With 100 to 300 labelled examples, character n-grams are the safest choice. Char n-grams + LR has the best mean accuracy at 100 and 300 examples on AG News and SST-2 and at 100 on IMDB (69.4% vs 64.8% for TF-IDF + SVM on AG News at n=100). NB-SVM goes the other way: it is the weakest sparse model at 100 examples on AG News and SST-2, and the best on IMDB from 3k examples up.
4. The cost gap is large. On AG News the SVM fits in 13 s and classifies 1,000 documents in 41 ms on one core. The Transformer took 94 minutes to train (about 400 times longer) and needs 1,027 ms per 1,000 documents (25 times slower), for 1.6 points less accuracy.
5. Typos hurt the Transformer most and char n-grams least. With 20% of words misspelt, the Transformer loses 2.9 to 5.5 points. Char n-grams lose 0.6 to 2.0, and the word-level sparse models lose 0.5 to 3.8.
6. Long reviews break the truncated model. The Transformer reads the first 256 tokens. On IMDB reviews longer than 275 words its accuracy drops to 80.7%, from 87.7% on the shortest quartile. TF-IDF + SVM and NB-SVM stay between 91% and 92% across all four length quartiles.
7. Negation is where every bag-of-n-grams model struggles. 20% of SST-2 test sentences contain a negation word (not, n't, never, ...). TF-IDF + SVM gets 76.8% on those sentences and 82.6% on the rest. NB-SVM and char n-grams show a similar gap of 6 to 7 points. This is the case a pretrained contextual model should help with most, so it is the first thing to look at once the DistilBERT runs are in.

For context only (not reproduced here), the DistilBERT paper reports 91.3% on SST-2 dev and 92.8% on IMDB test. That is about 10 points above every model here on SST-2 and about 1 point above NB-SVM on IMDB. If that holds on these splits, pretraining buys a lot on short, compositional sentences and very little on long reviews.


## Data

Three datasets, picked to differ in document length and number of classes:

| Dataset | Task | Classes | Train | Val | Test | Median words |
|---|---|---|---|---|---|---|
| AG News (Zhang et al., 2015) | news topic | 4 | 113,652 | 5,980 | 7,598 | 37 |
| SST-2 (Socher et al., 2013) | sentence sentiment | 2 | 6,909 | 871 | 1,821 | 18 |
| IMDB (Maas et al., 2011) | review sentiment | 2 | 34,704 | 4,957 | 9,915 | 172 |

Things done to the raw files before any model sees them (`tcbench/data.py`):

- AG News in the CharCNN release has `\` where line breaks were and HTML entities with the `&` stripped (`#39;`, `quot;`). Both are repaired; title and description are joined.
- IMDB `<br />` tags are removed. This copy of IMDB has both 25k halves in one file, so I made a stratified 70/10/20 split. 424 exact duplicate reviews are dropped first, so the same review can't land in train and test.
- For AG News and SST-2 the official test set is kept, and any training example whose normalised text also appears in test is removed (29 and 3 rows). 83 AG News texts that appear with two different labels are dropped. AG News has no dev set, so 5% of train (stratified) is held out.
- The split of every row is saved in `data/splits/*.csv`. `tcbench.data.load()` checks the rebuilt splits against these files and refuses to run if they differ.

## Models

| Family | Model | Details |
|---|---|---|
| sparse | Multinomial NB | 1-2 gram counts, alpha tuned |
| sparse | TF-IDF + logistic regression | 1-2 grams, sublinear tf, C tuned |
| sparse | TF-IDF + linear SVM | same features, C tuned |
| sparse | NB-SVM | binary 1-3 grams scaled by NB log-count ratios, then LR (Wang & Manning, 2012); one-vs-rest for AG News |
| sparse | char n-gram + LR | `char_wb` 2-5 grams, 300k features, C tuned |
| neural | fastText-style | hashed unigrams + bigrams (400k buckets, dim 64), mean pooled, linear output (Joulin et al., 2017); Adagrad lr tuned |
| neural | Transformer, no pretraining | 2 layers, d=128, 4 heads, own BPE vocab (16k) learned from the training subset, mean pooling, AdamW + warmup |
| pretrained | DistilBERT | `distilbert-base-uncased` fine-tuning (not run yet, see status above) |

## Protocol

Every model is trained on stratified subsets of 100, 300, 1k, 3k and 10k examples, plus the full train split. Each subset size is drawn with 3 seeds. Seed `s` gives the same subset to every model, so differences between models at a given size are paired.

Picking hyperparameters for a 100-example model on 6,000 labelled validation examples is not a real low-resource setting. So model selection uses a validation subset a quarter of the training size (at least 100, at most the whole split), with the same rows for every model.

Sparse models search a log-spaced grid in each run: C over 0.25-256 for LR, 0.03-10 for the SVM and 0.01-30 for NB-SVM, and alpha over 0.03-3 for NB. I widened the grids after a first pass where too many runs picked the edge value. Neural models early-stop on validation macro-F1, and small subsets get extra epochs so every run makes at least 400 updates. The test set is scored once, with the selected model.

Test accuracy gets a 95% percentile-bootstrap CI (2,000 resamples). At full data, each model is compared with the best one on that dataset using McNemar's test on the discordant predictions (exact binomial below 50 disagreements), with Holm correction within the dataset, plus a paired bootstrap CI on the accuracy difference.

All latencies are single-threaded (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) on an Intel Xeon @ 2.3 GHz. The sweeps ran two or three jobs at a time on 2 cores, so their timings are noisy. `scripts/robustness.py` re-measures fit time for the sparse models and inference time for every model, with at most one other single-threaded job on the second core. Those are the numbers in the tables.

CPU time forced some cuts. Neural models get one seed at full data and at 10k examples. The IMDB Transformer (256 tokens) was too slow for the whole grid: it has 3 seeds up to 1k examples, one at 3k, none at 10k, and one full run. The classical models have the complete grid.

## Results

All numbers are test-set accuracy. The tables are generated by `scripts/analyze.py` into `reports/`.

### Full training data

95% bootstrap CI in brackets. Train time is one fit with the chosen hyperparameters (the sparse grid search costs 2-3x that). Inference is single-threaded, including feature extraction or tokenisation.

### AG News (n_train = 113,652, test = 7,598)

| Model | Accuracy [95% CI] | Macro-F1 | Train (s) | Infer (ms / 1k docs) | Size (MB) |
|---|---|---|---|---|---|
| TF-IDF + linear SVM | 92.59 [91.97, 93.21] | 92.57 | 13.3 | 41 | 24.6 |
| NB-SVM | 92.38 [91.77, 92.97] | 92.36 | 39.3 | 85 | 76.6 |
| fastText-style | 92.30 [91.68, 92.88] | 92.29 | 64.5 | 28 | 97.7 |
| Char n-gram + LR | 92.22 [91.62, 92.81] | 92.21 | 131.8 | 252 | 15.3 |
| TF-IDF + LR | 92.22 [91.62, 92.81] | 92.20 | 43.6 | 45 | 24.6 |
| Transformer (no pretraining) | 90.96 [90.33, 91.60] | 90.96 | 5656.4 | 1027 | 9.3 |
| Multinomial NB | 90.76 [90.13, 91.39] | 90.73 | 5.7 | 40 | 34.6 |

### SST-2 (n_train = 6,909, test = 1,821)

| Model | Accuracy [95% CI] | Macro-F1 | Train (s) | Infer (ms / 1k docs) | Size (MB) |
|---|---|---|---|---|---|
| Char n-gram + LR | 81.55 [79.79, 83.42] | 81.54 | 0.9 | 101 | 1.6 |
| TF-IDF + linear SVM | 81.44 [79.68, 83.09] | 81.43 | 0.2 | 12 | 0.5 |
| TF-IDF + LR | 81.44 [79.63, 83.14] | 81.43 | 0.2 | 13 | 0.5 |
| NB-SVM | 81.38 [79.57, 83.20] | 81.36 | 0.4 | 20 | 1.0 |
| Multinomial NB | 81.27 [79.46, 83.03] | 81.27 | 0.1 | 12 | 0.8 |
| fastText-style | 80.12 [78.25, 81.93] | 80.07 | 3.9 | 14 | 97.7 |
| Transformer (no pretraining) | 70.95 [68.81, 72.98] | 70.95 | 216.1 | 446 | 6.9 |

### IMDB (n_train = 34,704, test = 9,915)

| Model | Accuracy [95% CI] | Macro-F1 | Train (s) | Infer (ms / 1k docs) | Size (MB) |
|---|---|---|---|---|---|
| NB-SVM | 91.81 [91.29, 92.33] | 91.81 | 43.3 | 416 | 38.6 |
| TF-IDF + linear SVM | 91.63 [91.08, 92.13] | 91.63 | 13.9 | 243 | 18.4 |
| TF-IDF + LR | 91.47 [90.91, 91.99] | 91.47 | 17.0 | 238 | 18.4 |
| fastText-style | 91.41 [90.83, 91.92] | 91.41 | 98.7 | 135 | 97.7 |
| Char n-gram + LR | 90.01 [89.42, 90.57] | 90.00 | 54.4 | 1298 | 12.2 |
| Multinomial NB | 87.77 [87.10, 88.41] | 87.76 | 10.0 | 243 | 26.9 |
| Transformer (no pretraining) | 85.41 [84.74, 86.11] | 85.39 | 5305.2 | 6151 | 9.4 |

Pairwise tests against the best model per dataset (`reports/significance.csv`):

- AG News: TF-IDF + SVM vs NB-SVM, fastText, char n-grams and TF-IDF + LR is not significant (Holm p ≥ 0.075). It beats the Transformer (+1.6 points, 95% CI [1.1, 2.2]) and NB (+1.8).
- SST-2: the five sparse models and fastText are all within 1.5 points with Holm p ≥ 0.85. Only the Transformer is significantly worse (-10.6 points, CI [8.3, 12.9]).
- IMDB: NB-SVM vs TF-IDF + SVM, TF-IDF + LR and fastText is not significant. Char n-grams (-1.8), NB (-4.0) and the Transformer (-6.4) are significantly worse.

### Learning curves

![learning curves](reports/figures/learning_curves.png)

Mean ± standard deviation over 3 subsamples (one run where no ± is shown). AG News columns read 999 and 2,999 because stratified rounding over 4 classes drops one example.

#### AG News

| Model | 100 | 300 | 999 | 2,999 | 10,000 | 113,652 |
|---|---|---|---|---|---|---|
| Multinomial NB | 65.5 ± 2.7 | 76.7 ± 0.4 | 84.0 ± 0.2 | 86.3 ± 0.2 | 88.6 ± 0.2 | 90.8 |
| TF-IDF + LR | 64.8 ± 3.3 | 76.6 ± 0.8 | 83.3 ± 0.3 | 86.3 ± 0.2 | 89.0 ± 0.3 | 92.2 |
| TF-IDF + linear SVM | 64.8 ± 3.5 | 76.7 ± 0.8 | 83.4 ± 0.2 | 86.4 ± 0.5 | 89.3 ± 0.3 | 92.6 |
| NB-SVM | 59.9 ± 2.7 | 72.3 ± 1.3 | 82.2 ± 0.4 | 86.5 ± 0.2 | 89.3 ± 0.2 | 92.4 |
| Char n-gram + LR | 69.4 ± 1.8 | 78.7 ± 0.9 | 83.7 ± 0.4 | 86.6 ± 0.2 | 88.9 ± 0.4 | 92.2 |
| fastText-style | 63.0 ± 2.7 | 74.8 ± 1.4 | 82.5 ± 0.4 | 86.2 ± 0.2 | 88.9 ± 0.1 | 92.3 |
| Transformer (no pretraining) | 38.6 ± 0.9 | 46.6 ± 1.8 | 58.7 ± 0.8 | 69.4 ± 0.6 | 79.4 | 91.0 |

#### SST-2

| Model | 100 | 300 | 1,000 | 3,000 | 6,909 |
|---|---|---|---|---|---|
| Multinomial NB | 59.9 ± 1.8 | 64.7 ± 1.1 | 70.4 ± 0.9 | 77.8 ± 0.4 | 81.3 |
| TF-IDF + LR | 58.9 ± 1.6 | 64.3 ± 1.0 | 69.2 ± 0.2 | 76.2 ± 0.6 | 81.4 |
| TF-IDF + linear SVM | 59.0 ± 1.7 | 64.2 ± 1.0 | 69.1 ± 0.2 | 76.1 ± 0.6 | 81.4 |
| NB-SVM | 57.6 ± 1.9 | 61.4 ± 1.1 | 69.8 ± 0.7 | 76.9 ± 0.7 | 81.4 |
| Char n-gram + LR | 61.3 ± 1.4 | 66.2 ± 1.0 | 72.7 ± 0.4 | 78.3 ± 0.5 | 81.5 |
| fastText-style | 59.6 ± 2.4 | 63.8 ± 1.8 | 70.3 ± 1.2 | 76.6 ± 1.1 | 80.1 |
| Transformer (no pretraining) | 53.2 ± 3.8 | 57.2 ± 2.4 | 60.7 ± 0.4 | 65.1 ± 1.2 | 71.0 |

#### IMDB

| Model | 100 | 300 | 1,000 | 3,000 | 10,000 | 34,704 |
|---|---|---|---|---|---|---|
| Multinomial NB | 69.8 ± 1.0 | 76.8 ± 0.7 | 82.1 ± 1.3 | 85.1 ± 0.2 | 86.7 ± 0.2 | 87.8 |
| TF-IDF + LR | 70.6 ± 2.0 | 79.6 ± 1.6 | 84.2 ± 0.3 | 87.3 ± 0.1 | 89.4 ± 0.1 | 91.5 |
| TF-IDF + linear SVM | 71.0 ± 1.7 | 79.8 ± 1.4 | 84.3 ± 0.4 | 87.2 ± 0.2 | 89.6 ± 0.1 | 91.6 |
| NB-SVM | 70.4 ± 1.9 | 78.9 ± 1.4 | 84.2 ± 0.4 | 87.5 ± 0.2 | 89.8 ± 0.4 | 91.8 |
| Char n-gram + LR | 72.2 ± 2.2 | 79.5 ± 0.7 | 83.5 ± 0.4 | 86.4 ± 0.4 | 88.5 ± 0.1 | 90.0 |
| fastText-style | 69.8 ± 0.9 | 78.2 ± 1.5 | 83.5 ± 0.3 | 86.8 ± 0.4 | 89.4 ± 0.1 | 91.4 |
| Transformer (no pretraining) | 57.7 ± 1.0 | 63.8 ± 1.3 | 68.1 ± 1.1 | 75.4 | - | 85.4 |

### Cost

![accuracy vs inference cost](reports/figures/cost_vs_accuracy.png)

The fastText model is large on disk (98 MB) only because of its 400k hash buckets. A smaller table is the usual fix when disk size is a concern. The Transformer has 2.3M parameters (9 MB) but is by far the slowest at inference, because it runs 2 attention layers over every token. Its training times come from the sweep, which shared the CPU with other jobs, so treat them as rough. The sparse fit times were re-measured separately (see Protocol).

### Robustness to typos

Accuracy on the clean test set → with 20% of words (3+ letters) given one keyboard typo, as a swap, drop, doubled letter or neighbouring key (`tcbench/perturb.py`). The noise is nested: a word broken at 5% is also broken at 10% and 20%.

| Model | AG News | SST-2 | IMDB |
|---|---|---|---|
| Multinomial NB | 90.8 → 90.3 (-0.5) | 81.3 → 78.9 (-2.4) | 87.8 → 86.8 (-0.9) |
| TF-IDF + LR | 92.2 → 91.0 (-1.2) | 81.4 → 78.1 (-3.3) | 91.5 → 90.2 (-1.3) |
| TF-IDF + linear SVM | 92.6 → 91.7 (-0.9) | 81.4 → 78.0 (-3.4) | 91.6 → 90.4 (-1.2) |
| NB-SVM | 92.4 → 91.3 (-1.1) | 81.4 → 77.5 (-3.8) | 91.8 → 90.6 (-1.3) |
| Char n-gram + LR | 92.2 → 91.7 (-0.6) | 81.5 → 79.5 (-2.0) | 90.0 → 89.4 (-0.6) |
| fastText-style | 92.3 → 90.9 (-1.4) | 80.1 → 77.3 (-2.9) | 91.4 → 90.1 (-1.3) |
| Transformer (no pretraining) | 91.0 → 88.1 (-2.9) | 71.0 → 65.5 (-5.5) | 85.4 → 82.4 (-3.0) |

![robustness](reports/figures/robustness.png)

Character n-grams degrade least because a typo only breaks the few n-grams around it. The word-level models lose the whole word, and the Transformer's BPE splits a misspelt word into unfamiliar pieces.

### Errors by document length

![accuracy by length](reports/figures/accuracy_by_length.png)

`reports/slices.json` also has the agreement between the best sparse and best neural model. On AG News, TF-IDF + SVM and fastText are both right on 91.0% of the test set and both wrong on 6.1%. Each is right where the other is wrong on only 1.6% and 1.3%, so an ensemble of the two has little room to gain.

### Limitations

- No pretrained model yet (see status at the top). The protocol is built so these runs can be added without changing anything else.
- The neural models use fixed architectures and learning rates (only fastText's lr is tuned), while the sparse models get a grid search. That favours the sparse side a little. With early stopping on validation, the neural models still get a fair stopping point.
- Neural numbers at 10k and full data come from one seed, and IMDB is missing the 10k Transformer run (CPU time). The bootstrap CIs cover test-set noise but not seed variance at those points. At smaller sizes the standard deviation across seeds was 0.1 to 3.8 points.
- IMDB is a re-split of the 50k reviews, so the numbers are close to, but not directly comparable with, the official 25k/25k test set.
- Three English datasets, all with balanced classes. Nothing here says much about imbalanced labels, many classes or other languages.


## Reproducing

```bash
pip install -r requirements.txt
make splits        # download data (sha256 checked) and rebuild the fixed splits
make classical     # ~25 min on 2 cores
make neural        # a few hours on CPU, most of it the IMDB Transformer
make robustness    # typo test + clean timings, run it alone
make report        # tables in reports/, figures in reports/figures/
make test
```

Every run appends a line to `results/<dataset>/<model>.jsonl` and its test predictions to `results/<dataset>/<model>.npz`. Finished runs are skipped, so an interrupted sweep can just be restarted. All settings live in `configs/experiment.yaml`.

To add the pretrained arm (needs access to huggingface.co):

```bash
python scripts/run_pretrained.py --datasets sst2 ag_news imdb --sizes 100 300 1000 3000
python scripts/analyze.py
```

## Layout

```
tcbench/
  data.py         cleaning, de-duplication, fixed splits, subsampling
  classical.py    sparse pipelines and NB-SVM
  neural.py       fastText-style model, small Transformer, shared training loop
  pretrained.py   Hugging Face fine-tuning on the same loop
  metrics.py      scores, bootstrap CIs, McNemar, Holm
  perturb.py      keyboard typos for the robustness test
  store.py        results/ read and write
scripts/          fetch_data.sh, make_splits.py, run_*.py, robustness.py, analyze.py
configs/          experiment.yaml
data/splits/      split assignment for every row + summary.json
results/          raw run records and test predictions
reports/          generated tables, json and figures
tests/            pytest suite (runs in CI)
```

## References

- Joulin, Grave, Bojanowski, Mikolov. *Bag of Tricks for Efficient Text Classification.* EACL 2017.
- Wang, Manning. *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification.* ACL 2012.
- Zhang, Zhao, LeCun. *Character-level Convolutional Networks for Text Classification.* NeurIPS 2015.
- Socher et al. *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank.* EMNLP 2013.
- Maas et al. *Learning Word Vectors for Sentiment Analysis.* ACL 2011.
- Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.
- Sanh, Debut, Chaumond, Wolf. *DistilBERT, a distilled version of BERT.* 2019.
- Dietterich. *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms.* Neural Computation, 1998.

## License

MIT, see [LICENSE](LICENSE).
