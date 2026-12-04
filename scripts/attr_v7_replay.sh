#!/bin/bash
# v7 replays, restarted: one runner per free GPU (8 workers each), retrying failed jobs (existing outputs are skipped)
# after waiting for memory again. Never touches other users' processes. Ends with the report and the "finished" marker
# that tmux attr_v7_post waits for.
cd ~/autorl-demo
source env.sh >/dev/null 2>&1
for round in 1 2 3 4; do
  while true; do
    gpus=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>=13000{printf "%s%s",s,$1; s=","}')
    [ -n "$gpus" ] && break
    echo "[attr_v7] $(date +%H:%M) round $round: waiting for a GPU with >= 13000 MiB free"
    sleep 300
  done
  echo "[attr_v7] $(date +%H:%M) round $round: replays on GPU(s) $gpus, 8 workers each"
  if python scripts/attribution_v7.py --phase replay --workers 8 --gpus "$gpus"; then
    echo "[attr_v7] $(date +%H:%M) all replays done"; break
  fi
  echo "[attr_v7] $(date +%H:%M) round $round reported failures; retrying the missing jobs"
  sleep 60
done
python scripts/attribution_v7.py --phase report > logs/attr_v7_report.log 2>&1
echo "[attr_v7] finished with exit $?"
