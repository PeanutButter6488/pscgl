#!/usr/bin/env bash
# Rerun every setting behind Tables III, IV, VI and VII, one process per setting and seed.
# Usage: JOBS=8 bash reproduce.sh && python summarize.py results/runs/*.jsonl
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/runs logs
SEEDS="123 133 143 153 163"  # as in configs/*.yaml
# download and featurize the datasets once, before the parallel runs
python -c "from pscgl.data import load_graphs; [load_graphs(d, 'data') for d in ('enzymes', 'aromaticity')]"

settings() {
  local base="--method pscgl --set"
  for d in aromaticity enzymes; do
    local c=configs/$d.yaml
    # Table III: baselines, and PSCGL at r = 0 to 0.5 (b = 10, 2 classes per task)
    for m in finetune joint ewc mas gem lwf twp; do echo "$c --method $m"; done
    for r in 0.0 0.1 0.2 0.3 0.4 0.5; do echo "$c $base r=$r"; done
    # Table IV: budgets, and PSCGL without consistency training (alpha = 0)
    for b in 10 20 $([ $d = enzymes ] && echo 30); do
      for m in random mc; do echo "$c --method $m --set budget=$b"; done
      echo "$c $base budget=$b alpha=0"
    done
    echo "$c $base budget=20"
    # Table VII: memory and time at b = 30
    local a30=$([ $d = enzymes ] && echo alpha=0.2)
    for r in 0.0 0.5 0.9; do echo "$c $base budget=30 r=$r $a30"; done
  done
  # Table VI: 3 classes per task (Enzymes) and 5 (Aromaticity)
  for d in "aromaticity n_cls_per_task=5" "enzymes n_cls_per_task=3"; do
    set -- $d
    local c=configs/$1.yaml k=$2 opt=$([ $1 = enzymes ] && echo alpha=0.15 || echo noise=0.1)
    for m in finetune ewc mas gem lwf twp random mc; do echo "$c --method $m --set $k"; done
    for r in 0.0 0.1 0.2 0.3 0.4 0.5; do echo "$c $base $k r=$r $opt"; done
  done
}

settings | while read -r args; do
  name=$(echo "$args" | sed 's|configs/||; s|\.yaml||; s|--method ||; s|--set ||' | tr ' =' '_-')
  for s in $SEEDS; do
    echo "python run.py $args --seeds $s --out results/runs/${name}_$s.jsonl > logs/${name}_$s.log 2>&1"
  done
done | xargs -P "${JOBS:-1}" -I{} bash -c {}
