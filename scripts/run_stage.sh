#!/usr/bin/env bash
# Run one step with its own timestamped log, a GPU usage record and a status file that pull_results.ps1 /
# pipeline.sh status read.
#   LOG_DIR=runs/<run_id>/logs bash scripts/run_stage.sh arm2 python scripts/train_grpo.py -c configs/grpo_arm2.yaml
#   -> <LOG_DIR>/arm2_<YYYYmmdd_HHMMSS>.log      (one file per attempt, never overwritten)
#   -> <LOG_DIR>/arm2_<YYYYmmdd_HHMMSS>.gpu.csv  (GPU utilization % and memory MiB every 5 s, when a GPU is present)
#   -> <LOG_DIR>/arm2.status                     (one line per attempt: START ... then DONE or FAILED exit=<code>)
# scripts/pipeline.sh sets LOG_DIR to the current run's folder; without it, logs/ is used.
set -u
name=$1; shift
dir=${LOG_DIR:-logs}
mkdir -p "$dir"
stamp=$(date +%Y%m%d_%H%M%S)
log="$dir/${name}_${stamp}.log"
n=1; while [ -e "$log" ]; do log="$dir/${name}_${stamp}_$n.log"; n=$((n + 1)); done   # never overwrite an attempt
gpu="${log%.log}.gpu.csv"
echo "$(date -u +%FT%TZ) START log=$(basename "$log") $*" >> "$dir/$name.status"
echo "===== $(date -u +%FT%TZ) $* =====" > "$log"

mon=""
if command -v nvidia-smi > /dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 5 > "$gpu" 2>/dev/null &
  mon=$!
fi
start=$(date +%s)
"$@" 2>&1 | tee -a "$log"
code=${PIPESTATUS[0]}
[ -n "$mon" ] && kill "$mon" 2> /dev/null

if [ -s "$gpu" ]; then   # one-line summary: is the GPU busy, and how full is its memory?
  awk -F', ' -v secs=$(( $(date +%s) - start )) '
    { n++; u += $2; if ($2 >= 50) busy++; if ($3 > peak) peak = $3; total = $4 }
    END { if (n) printf "[gpu] %d min: average utilization %.0f%%, busy (>=50%%) %.0f%% of the time, peak memory %.1f / %.1f GB (%.0f%%)\n",
          secs / 60, u / n, 100 * busy / n, peak / 1024, total / 1024, 100 * peak / total }' "$gpu" | tee -a "$log"
fi
if [ "$code" -eq 0 ]; then state=DONE; else state=FAILED; fi
echo "$(date -u +%FT%TZ) $state exit=$code log=$(basename "$log")" >> "$dir/$name.status"
exit "$code"
