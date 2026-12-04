#!/bin/bash
# v7 pipeline: batch submit -> collect -> wait for a free GPU -> replays -> report. Never touches other users' processes.
set -o pipefail
cd ~/autorl-demo
env -u PYTHONPATH .venv-llm/bin/python scripts/llm_batch.py --phase submit || exit 1
env -u PYTHONPATH .venv-llm/bin/python scripts/llm_batch.py --phase collect || exit 1
while true; do
  best=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1)
  gpu=${best%%,*}; free=${best##*, }
  if [ "$free" -ge 10000 ]; then break; fi
  echo "[attr_v7] $(date +%H:%M) waiting for GPU memory: best is GPU $gpu with ${free} MiB free"
  sleep 300
done
workers=$(( free / 1700 )); [ $workers -gt 6 ] && workers=6; [ $workers -lt 1 ] && workers=1
echo "[attr_v7] $(date +%H:%M) GPU $gpu has ${free} MiB free: replays on $workers workers"
export DEMO_GPU=$gpu
source env.sh >/dev/null 2>&1
python scripts/attribution_v7.py --phase replay --workers $workers || echo "[attr_v7] replay phase reported failures"
python scripts/attribution_v7.py --phase report > logs/attr_v7_report.log 2>&1
echo "[attr_v7] finished with exit $?"
