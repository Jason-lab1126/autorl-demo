#!/bin/bash
# v8: iterative LLM proposer and 20 knobs. Run in tmux (attr_v8). LLM calls first (Batch API, LLM venv), replays
# whenever a GPU has room; never touches other users' processes. Usage: bash scripts/attr_v8_pipeline.sh [exp ...]
set -o pipefail
cd ~/autorl-demo
source env.sh >/dev/null 2>&1
EXPS=${*:-"iter7 single20 iter20"}
LLMPY="env -u PYTHONPATH .venv-llm/bin/python"

gpus_free() {  # GPUs with >= 13000 MiB free, comma-separated; waits until there is one
  while true; do
    g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>=13000{printf "%s%s",s,$1; s=","}')
    [ -n "$g" ] && { echo "$g"; return; }
    echo "[attr_v8] $(date +%H:%M) waiting for a GPU with >= 13000 MiB free" >&2; sleep 300
  done
}

replay() {  # retries failed jobs (outputs that exist are skipped)
  for try in 1 2 3 4; do
    g=$(gpus_free)
    echo "[attr_v8] $(date +%H:%M) $* on GPU(s) $g"
    python scripts/llm_iterative.py "$@" --gpus "$g" --workers 8 && return 0
    sleep 60
  done
  echo "[attr_v8] $* still has failed replays after 4 tries"
}

python scripts/llm_iterative.py --phase smoke --gpus "$(gpus_free)" --workers 8
for exp in $EXPS; do
  case $exp in single*) rounds=1 ;; *) rounds=3 ;; esac  # must match EXPS in llm_iterative.py
  for r in $(seq 1 "$rounds"); do
    python scripts/llm_iterative.py --phase prepare --exp "$exp" --round "$r" || exit 1
    [ "$r" = 1 ] && { $LLMPY scripts/llm_round_batch.py --exp "$exp" --round 1 --phase test || exit 1; }
    $LLMPY scripts/llm_round_batch.py --exp "$exp" --round "$r" --phase submit || exit 1
    $LLMPY scripts/llm_round_batch.py --exp "$exp" --round "$r" --phase collect || exit 1
    replay --phase replay --exp "$exp" --round "$r"
  done
done
replay --phase random
python scripts/llm_iterative.py --phase report > logs/attr_v8_report.log 2>&1
echo "[attr_v8] finished with exit $?"
