import argparse
import json

import pandas as pd

KEYS = ["dataset", "n_cls_per_task", "method", "budget", "r", "alpha", "noise"]
COLUMNS = {"III": ["AP", "AF", "AF1", "AUC"], "IV": ["AP", "AF", "AF1", "AUC"],
           "VI": ["AP", "AF"], "VII": ["mem_mb", "mem_saved", "time_ms"]}

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+", help="jsonl files written by run.py")
parser.add_argument("--paper", default="results/paper.csv")
parser.add_argument("--split", default="val", choices=["val", "test"])
args = parser.parse_args()

rows = []
for path in args.runs:
    for line in open(path):
        run = json.loads(line)
        row = {k: run.get(k) for k in KEYS + ["seed"]}
        row.update({m: v * 100 for m, v in run[args.split].items()})
        before, after = run.get("buffer_mb", [None, None])
        row.update(time_ms=run["last_task_ms"], mem_mb=after,
                   mem_saved=100 * (1 - after / before) if before else None)
        rows.append(row)
runs = pd.DataFrame(rows).drop_duplicates(KEYS + ["seed"], keep="last")
runs = runs.astype({k: float for k in KEYS[3:] + ["mem_mb", "mem_saved"]})
groups = runs.drop(columns="seed").groupby(KEYS, dropna=False)
ours = groups.mean().join(groups.std(ddof=0), rsuffix="_std").join(groups.size().rename("seeds"))
table = pd.read_csv(args.paper).merge(ours.add_suffix("_ours").reset_index(), on=KEYS, how="left")


def cell(mean, std):
    if pd.isna(mean):
        return ""
    return f"{mean:.2f}" if pd.isna(std) else f"{mean:.2f} ± {std:.2f}"


def num(v):
    return "" if pd.isna(v) else f"{v:g}"


for name, metrics in COLUMNS.items():
    head = ["dataset", "cls/task", "method", "b", "r", "alpha", "seeds"]
    head += [f"{m} {src}" for m in metrics for src in ("paper", "ours")]
    print(f"\nTable {name} ({args.split} split)\n")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for _, row in table[table.table == name].iterrows():
        cells = [row.dataset, num(row.n_cls_per_task), row.method, num(row.budget),
                 num(row.r), num(row.alpha), num(row.seeds_ours)]
        for m in metrics:
            cells += [cell(row[m], row.get(f"{m}_std")),
                      cell(row[f"{m}_ours"], row[f"{m}_std_ours"])]
        print("| " + " | ".join(cells) + " |")
