#!/bin/bash
# usage: within_driver.sh <worker_index> <n_workers>
cd "$(dirname "$0")/.."
SUBS=$(curl -s --max-time 60 https://s3.amazonaws.com/openneuro.org/ds007629/participants.tsv | tail -n +2 | cut -f1 | sed 's/sub-/s/')
i=0
for s in $SUBS; do
  i=$((i+1)); [ $(( (i-1) % $2 )) -ne $1 ] && continue
  while [ $(ls cache/${s}_run*_meta.json 2>/dev/null | wc -l) -lt 5 ]; do sleep 20; done
  python3 -I scripts/eval_within.py results/within $s
done
echo WORKER $1 DONE
