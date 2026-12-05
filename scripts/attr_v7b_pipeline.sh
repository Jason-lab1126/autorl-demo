#!/bin/bash
# v7b replays (records of the new solver batches, then hold-out / training replays), retried until complete, then the
# report. On a GPU shared with another user it leaves 8 GB free for them; never touches other users' processes.
cd ~/autorl-demo
source env.sh >/dev/null 2>&1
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
# a GPU shared with another user keeps 8 GB of headroom for them; at least 3 workers (1.6 GB each) or skip it
ok = [(i, min(14, (f - (8000 if u in busy else 0)) // 1600)) for u, (i, f) in gpus.items()]
ok = [(i, w) for i, w in ok if w >= 3]
if ok:
    print(",".join(i for i, _ in ok), ",".join(str(w) for _, w in ok))
PY
}
fails=0
while true; do  # chunks of 300 replays; GPUs and workers are re-picked before every chunk
  while true; do
    sel=$(pick); [ -n "$sel" ] && break
    echo "[attr_v7b] $(date +%H:%M) waiting for GPU memory"; sleep 300
  done
  set -- $sel
  echo "[attr_v7b] $(date +%H:%M) chunk: GPU(s) $1, workers $2"
  python scripts/attribution_v7b.py --phase run --gpus "$1" --workers "$2" --max_jobs 300
  code=$?
  [ $code = 0 ] && { echo "[attr_v7b] $(date +%H:%M) all replays done"; break; }
  [ $code = 3 ] && continue
  fails=$((fails + 1)); echo "[attr_v7b] $(date +%H:%M) chunk had failures ($fails)"
  [ $fails -ge 8 ] && { echo "[attr_v7b] giving up on the failed replays"; break; }
  sleep 60
done
python scripts/attribution_v7b.py --phase report > logs/attr_v7b_report.log 2>&1
echo "[attr_v7b] finished with exit $?"
