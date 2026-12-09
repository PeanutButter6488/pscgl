import argparse
import json
import os

import torch
import yaml

from pscgl.methods import METHODS
from pscgl.train import run

# settings that change the outcome of each method; the rest of the config is fixed
SETTING = ["dataset", "n_cls_per_task", "method"]
RELEVANT = {"random": ["budget", "r"], "mc": ["budget", "r"],
            "pscgl": ["budget", "r", "alpha", "noise"]}

parser = argparse.ArgumentParser()
parser.add_argument("config", help="configs/enzymes.yaml or configs/aromaticity.yaml")
parser.add_argument("--method", default="pscgl", choices=sorted(METHODS))
parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config entries, e.g. r=0.1 budget=20")
parser.add_argument("--seeds", type=int, nargs="+")
parser.add_argument("--out", default="results/runs.jsonl")
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)
for k, v in (kv.split("=", 1) for kv in args.set):
    if k not in cfg and k != "device":
        parser.error(f"unknown config key: {k}")
    cfg[k] = yaml.safe_load(v)
cfg["method"] = args.method
cfg.setdefault("device", "cuda" if torch.cuda.is_available() else "cpu")
setting = {k: cfg[k] for k in SETTING + RELEVANT.get(args.method, [])}
if setting.get("alpha") == 0:
    setting["noise"] = None  # no consistency training

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
for seed in args.seeds or cfg["seeds"]:
    res = run(cfg, seed)
    with open(args.out, "a") as f:
        f.write(json.dumps({**setting, "seed": seed, **res}) + "\n")
    print(setting, seed, {k: round(v * 100, 2) for k, v in res["val"].items()}, flush=True)
