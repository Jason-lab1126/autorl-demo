#!/bin/bash
# v8 (7 knobs). Run in tmux. Two stages:
#   bash scripts/attr_v8_pipeline.sh data   # GPU only: new action-delay + gripper calibration batches, summaries, API estimate
#   bash scripts/attr_v8_pipeline.sh run    # API (Batch) + replays: iter7 (3 rounds), single7, random7, validation, report
# On a GPU shared with another user it leaves 8 GB free for them; never touches other users' processes.
cd ~/autorl-demo
source env.sh >/dev/null 2>&1
LLMPY="env -u PYTHONPATH .venv-llm/bin/python"
PY="python scripts/llm_iterative.py"

pick() {  # prints "gpus workers" or nothing
  python - <<'PY'
import subprocess, pwd, os
q = lambda a: [l.split(", ") for l in subprocess.run(["nvidia-smi", f"--query-{a}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines() if l]
gpus = {u: (i, int(f)) for i, u, f in q("gpu=index,uuid,memory.free")}
me = pwd.getpwuid(os.getuid()).pw_name
busy = set()
for u, pid in q("compute-apps=gpu_uuid,pid"):
    try:
        if pwd.getpwuid(os.stat(f"/proc/{pid}").st_uid).pw_name != me:
            busy.add(u)
    except (FileNotFoundError, KeyError):
        busy.add(u)
ok = [(i, min(14, (f - (8000 if u in busy else 0)) // 1600)) for u, (i, f) in gpus.items()]
ok = [(i, w) for i, w in ok if w >= 3]
if ok:
    print(",".join(i for i, _ in ok), ",".join(str(w) for _, w in ok))
PY
}

gpu_run() {  # gpu_run <args...>: retried until it succeeds (existing outputs are skipped); exit 3 = run again
  local fails=0
  while true; do
    while true; do
      sel=$(pick); [ -n "$sel" ] && break
      echo "[attr_v8] $(date +%H:%M) waiting for GPU memory"; sleep 300
    done
    g=${sel% *}; w=${sel#* }
    echo "[attr_v8] $(date +%H:%M) $* on GPU(s) $g, workers $w"
    $PY "$@" --gpus "$g" --workers "$w"
    code=$?
    [ $code = 0 ] && return 0
    [ $code = 3 ] && continue
    fails=$((fails + 1)); echo "[attr_v8] $(date +%H:%M) $* failed ($fails)"
    [ $fails -ge 8 ] && { echo "[attr_v8] giving up on: $*"; return 1; }
    sleep 60
  done
}

llm_round() {  # llm_round <exp> <round>
  $PY --phase prepare --exp "$1" --round "$2" || exit 1
  [ "$2" = 1 ] && { $LLMPY scripts/llm_round_batch.py --exp "$1" --round 1 --phase test || exit 1; }
  $LLMPY scripts/llm_round_batch.py --exp "$1" --round "$2" --phase submit || exit 1
}

case "$1" in
  data)
    gpu_run --phase data || exit 1
    $PY --phase summaries || exit 1
    $PY --phase estimate --exps iter7,single7
    echo "[attr_v8] data stage finished"
    ;;
  run)
    # round 1 of both LLM arms in flight together; the single-shot arm needs no replays between rounds
    llm_round iter7 1
    llm_round single7 1
    $LLMPY scripts/llm_round_batch.py --exp iter7 --round 1 --phase collect || exit 1
    $LLMPY scripts/llm_round_batch.py --exp single7 --round 1 --phase collect || exit 1
    gpu_run --phase replay --exp iter7 --round 1 || exit 1
    for r in 2 3; do
      llm_round iter7 $r
      $LLMPY scripts/llm_round_batch.py --exp iter7 --round $r --phase collect || exit 1
      gpu_run --phase replay --exp iter7 --round $r || exit 1
    done
    gpu_run --phase replay --exp single7 --round 1
    gpu_run --phase random7
    gpu_run --phase validate --max_jobs 300
    $PY --phase report > logs/attr_v8_report.log 2>&1
    echo "[attr_v8] finished with exit $?"
    ;;
  *) echo "usage: $0 data|run"; exit 2 ;;
esac
