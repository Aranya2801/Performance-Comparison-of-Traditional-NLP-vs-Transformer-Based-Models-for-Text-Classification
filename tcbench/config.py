from pathlib import Path

import yaml

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml").read_text())


def sizes():
    return [None if s == "full" else int(s) for s in CFG["sizes"]]
