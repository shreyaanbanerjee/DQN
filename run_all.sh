#!/usr/bin/env bash
# Reproduce everything: 5 variants x 5 seeds, then evaluation and plots.
set -euo pipefail
cd "$(dirname "$0")"
STEPS=${STEPS:-80000}
JOBS=${JOBS:-8}
mkdir -p runs logs

for v in dqn_no_target dqn ddqn dueling_ddqn dueling_ddqn_mask; do
  for s in 0 1 2 3 4; do
    echo "$v $s"
  done
done | xargs -P "$JOBS" -n 2 sh -c 'python3 train.py --variant "$0" --seed "$1" --steps '"$STEPS"' > logs/"$0"_s"$1".log 2>&1'

python3 evaluate.py
python3 plots.py
