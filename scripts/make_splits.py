"""Write data/splits/<name>.csv (id, label, split) and data/splits/summary.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcbench.data import DATASETS, SPLITS, build_splits  # noqa: E402

SPLITS.mkdir(parents=True, exist_ok=True)
summary = {}
for name in DATASETS:
    df, log = build_splits(name)
    df[["id", "label", "split"]].to_csv(SPLITS / f"{name}.csv", index=False)
    words = df.text.str.split().str.len()
    log["median_words"] = int(words.median())
    log["p90_words"] = int(words.quantile(0.9))
    log["n_classes"] = int(df.label.nunique())
    summary[name] = log
    print(name, log)

(SPLITS / "summary.json").write_text(json.dumps(summary, indent=2))
