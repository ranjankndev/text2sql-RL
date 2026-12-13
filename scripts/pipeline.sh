#!/usr/bin/env bash
# The one entry point on the GPU machine. Stages stop at the runbook's human gates; every stage is safe to re-run after
# any crash or lost SSH connection (finished steps are skipped, GRPO resumes from its last complete checkpoint).
# Every number comes from configs/ (read with `cfg` below); arms are the configs/grpo_arm*.yaml files.
#
# Runs go to timestamped folders, never overwritten:
#   runs/run_<YYYYmmdd_HHMMSS>/              full run      (current one remembered in runs/CURRENT_real)
#   runs/sample_<YYYYmmdd_HHMMSS>_<model>/   rehearsal     (current one remembered in runs/CURRENT_sample)
#     checkpoints/ results/ data/ logs/<step>_<time>.log (+ .gpu.csv) logs/<step>.status MODEL_LOCK.txt
#
# From /workspace/script, inside tmux (fresh machine first: bash scripts/gpu_check.sh):
#   bash scripts/pipeline.sh setup       install what is missing, check libraries, freeze versions, pre-download models
#   bash scripts/pipeline.sh preflight   machine, libraries, dataset checksums, tests, every length/batch setting
#   bash scripts/pipeline.sh dry         END-TO-END REHEARSAL on sample records, incl. a forced crash + resume
#   bash scripts/pipeline.sh base        Arm 0 eval, SFT (Arm 1), Arm 1 eval                    -> Gate 2
#   bash scripts/pipeline.sh filter      difficulty filter + smoke test (step time, memory, GPU)  -> Gate 3
#   bash scripts/pipeline.sh rl          each RL arm, then its held-out eval; health log         -> Gate 4
#   bash scripts/pipeline.sh eval        every kept checkpoint + Arm 3 vs Arm 2 + integrity      -> Gate 5
#   bash scripts/pipeline.sh vote        optional: maj@k / pass@k at the last step
#   bash scripts/pipeline.sh watch       health report: progress, ETA, metrics vs healthy bands (any time)
#   bash scripts/pipeline.sh status      what has finished, checkpoints, disk, GPU
#   bash scripts/pipeline.sh clean [--samples]   free the GPU (Vast's auto vLLM server, leftovers), temp files; --samples
#                                        also deletes rehearsal runs (full runs are never touched)
#   bash scripts/pipeline.sh guard <hours> [instance_id]   STOP (not destroy) the instance after <hours>; own tmux window
#   bash scripts/pipeline.sh backup [repo]  upload changed run files to ops.hub_repo every ops.backup_minutes; own window
#   bash scripts/pipeline.sh publish [run_id|sample]  upload a run's checkpoints + results to ops.hub_repo and verify
#     (done automatically after base, filter, each RL arm and eval when HF_TOKEN is set; the laptop pulls no checkpoints)
#
# Environment (optional): NEW_RUN=1 new run · RUN=<run_id> continue that run · MODEL=<hf id> another base model
#   SETS="a.b=1 c.d=x" overrides for every step · HUB_REPO / HF_TOKEN backups · VAST_API_KEY guard
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-$(cd .. && pwd)/.hf_cache}   # model cache on the big /workspace disk, shared by all stages

STAGE=${1:-}
SETV=()                                               # overrides as key=value, applied to every step
[ -n "${MODEL:-}" ] && SETV+=("model.base=$MODEL")
for s in ${SETS:-}; do SETV+=("$s"); done
DRY=configs/overlays/dry_run.yaml
say() { printf '\n==== %s ====\n' "$*"; }

cfg() {  # cfg <config> <expression on c> [overlay]: one value from the configs, the single source of every number
  python -c 'import sys; sys.path.insert(0, "src"); from t2s.config import load_config
f, e, o = sys.argv[1], sys.argv[2], [x for x in sys.argv[3:4] if x]
v = eval(e, {"c": load_config(f, o, sys.argv[4:])})
print(" ".join(map(str, v)) if isinstance(v, (list, tuple)) else v)' "$1" "$2" "${3:-}" "${SETV[@]}"
}

stage_checks() {  # before any GPU stage: stop now on what would otherwise fail, or wait for input, hours later
  local ov="" used busy role; [ "$STAGE" = dry ] && ov=$DRY
  busy=$(cfg configs/base.yaml 'c["ops"]["gpu_busy_gb"]')
  if command -v nvidia-smi > /dev/null; then
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ $(( used / 1024 )) -ge "$busy" ]; then
      echo "STOP: $(( used / 1024 )) GB of GPU memory already in use (limit ops.gpu_busy_gb=$busy):"
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
      echo "Free it: bash scripts/pipeline.sh clean   (Vast's vLLM template restarts its own server after every restart)"; exit 1
    fi
  fi
  case "$STAGE" in   # W&B only where training happens
    dry|base|rl|arm*) if [ "$(cfg configs/sft.yaml 'c["sft"].get("report_to")' $ov)" = wandb ] || [ "$(cfg configs/grpo_common.yaml 'c["grpo"].get("report_to")' $ov)" = wandb ]; then
    [ -n "${WANDB_API_KEY:-}" ] || grep -qsE "wandb|coreweave" ~/.netrc || { echo "STOP: W&B is on but not logged in, so training would wait for input forever."
      echo '  export WANDB_API_KEY=...   or run without W&B: SETS="grpo.report_to=none sft.report_to=none"'; exit 1; }
    fi ;;
  esac
  case "$STAGE" in dry|base|filter|rl|eval) ;; *) return 0 ;; esac   # the stages that publish to the hub
  if [ -z "${HF_TOKEN:-}" ]; then echo "NOTE: HF_TOKEN not set: checkpoints stay on this machine only (nothing is published to the hub)."
  else
    role=$(python -c 'from huggingface_hub import whoami; print(whoami()["auth"]["accessToken"].get("role", "?"))' 2>/dev/null || echo unchecked)
    case "$role" in
      write|fineGrained) echo "HF token: $role (publishing to $(hub_repo))" ;;
      read) echo "STOP: HF_TOKEN is a READ token; publishing needs a WRITE token (huggingface.co/settings/tokens)"; exit 1 ;;
      *) echo "WARNING: could not check the HF token ($role); publishing will tell" ;;
    esac
  fi
}
hub_repo() { echo "${HUB_REPO:-$(cfg configs/base.yaml 'c["ops"]["hub_repo"]')}"; }

# ---- which run folder: continue the current one, or start a new timestamped one
kind=real; [ "$STAGE" = dry ] && kind=sample
pointer=runs/CURRENT_$kind
if [ -n "${RUN:-}" ]; then RUN_ID=$RUN
elif [ "${NEW_RUN:-0}" = 1 ] || [ ! -f "$pointer" ]; then
  RUN_ID="run_$(date +%Y%m%d_%H%M%S)"
  [ "$kind" = sample ] && RUN_ID="sample_$(date +%Y%m%d_%H%M%S)_$(cfg configs/eval.yaml 'c["model"]["base"].split("/")[-1]' $DRY)"
else RUN_ID=$(cat "$pointer"); fi
case "$STAGE" in
  ""|preflight|_preflight|setup|_setup|status|watch|guard|backup|publish|clean) ;;
  *) stage_checks
     mkdir -p "runs/$RUN_ID"; echo "$RUN_ID" > "$pointer"; echo "Run: runs/$RUN_ID"
     [ -f requirements.lock.txt ] && cp -n requirements.lock.txt "runs/$RUN_ID/" ;;   # each run records its versions
esac
SETV+=("run_id=$RUN_ID")
ARGS=(); for s in "${SETV[@]}"; do ARGS+=(--set "$s"); done
LOG_DIR="runs/$RUN_ID/logs"
case "$STAGE" in preflight|_preflight|setup|_setup) LOG_DIR="runs/_preflight/logs";; esac

run() {  # run <step> <command...>: timestamped log per attempt, GPU usage record, status file (START / DONE / FAILED)
  local name=$1; shift
  mkdir -p "$LOG_DIR"
  local stamp; stamp=$(date +%Y%m%d_%H%M%S)
  local log="$LOG_DIR/${name}_${stamp}.log" n=1
  while [ -e "$log" ]; do log="$LOG_DIR/${name}_${stamp}_$n.log"; n=$((n + 1)); done   # never overwrite an attempt
  local gpu="${log%.log}.gpu.csv" mon="" start code
  echo "$(date -u +%FT%TZ) START log=$(basename "$log") $*" >> "$LOG_DIR/$name.status"
  echo "===== $(date -u +%FT%TZ) $* =====" > "$log"
  if command -v nvidia-smi > /dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 5 > "$gpu" 2>/dev/null &
    mon=$!
  fi
  start=$(date +%s)
  set +e; "$@" 2>&1 | tee -a "$log"; code=${PIPESTATUS[0]}; set -e
  [ -n "$mon" ] && { kill "$mon" 2> /dev/null || true; }   # monitor may have exited already; must not abort under set -e
  if [ -s "$gpu" ]; then
    awk -F', ' -v secs=$(( $(date +%s) - start )) -v bp="$(cfg configs/base.yaml 'c["ops"]["gpu_busy_pct"]')" '{ n++; u += $2; if ($2 >= bp) b++; if ($3 > p) p = $3; t = $4 }
      END { if (n) printf "[gpu] %d min: average utilization %.0f%%, busy (>=%d%%) %.0f%% of the time, peak memory %.1f / %.1f GB (%.0f%%)\n",
            secs / 60, u / n, bp, 100 * b / n, p / 1024, t / 1024, 100 * p / t }' "$gpu" | tee -a "$log"
  fi
  echo "$(date -u +%FT%TZ) $([ "$code" -eq 0 ] && echo DONE || echo FAILED) exit=$code log=$(basename "$log")" >> "$LOG_DIR/$name.status"
  return "$code"
}

arms() { for f in configs/grpo_arm*.yaml; do basename "$f" .yaml | sed 's/^grpo_//'; done; }   # arm2 arm3
train() { run "$1" python scripts/train_grpo.py -c "configs/grpo_$1.yaml" "${@:2}"; }
evaluate() { run "eval_$1" python scripts/evaluate.py -c configs/eval.yaml --target "$1" "${@:2}"; }
report() { python scripts/compare_arms.py -c configs/eval.yaml "$@"; }

publish() {  # publish <run_id>: upload runs/<run_id> to the private hub repo, verify, mark it (HUB_SYNCED.txt)
  # Not uploaded: merged Arm 1 weights (rebuilt from the adapter), sft_run/ (SFT's own resume state, dead once SFT is
  # done), smoke-test checkpoints. Checkpoints, results and data are verified by size; logs may still be growing
  # (health log), so they are sent but not verified.
  local r=$1 repo log t0; repo=$(hub_repo)
  if [ -z "${HF_TOKEN:-}" ]; then
    echo "NOTE: HF_TOKEN not set: checkpoints of runs/$r exist only on this machine. Later: HF_TOKEN=<write token> bash scripts/pipeline.sh publish $r"
    return 0
  fi
  mkdir -p "runs/$r/logs"; log="runs/$r/logs/publish_$(date +%Y%m%d_%H%M%S).log"; t0=$(date +%s)
  say "Publishing runs/$r -> hf.co/$repo (private)" | tee -a "$log"
  hf upload "$repo" "runs/$r" "runs/$r" --private --commit-message "publish $r" --exclude "*/merged/*" --exclude "*/sft_run/*" \
    --exclude "*/smoke_*/*" --exclude "*.tmp" --exclude "HUB_SYNCED.txt" 2>&1 | tee -a "$log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "PUBLISH FAILED: upload error (see above)" | tee -a "$log"; return 1; }
  python - "$repo" "runs/$r" "$(( $(date +%s) - t0 ))" <<'EOF' 2>&1 | tee -a "$log"; return "${PIPESTATUS[0]}"
import os, sys, time
from huggingface_hub import HfApi
repo, root, secs = sys.argv[1], sys.argv[2], sys.argv[3]
remote = {f.path: f.size for f in HfApi().list_repo_tree(repo, path_in_repo=root, recursive=True) if getattr(f, "size", None) is not None}
local = {}
for d, dirs, files in os.walk(root):
    dirs[:] = [x for x in dirs if x not in ("merged", "sft_run") and not x.startswith("smoke_")]
    for f in files:
        p = os.path.join(d, f)
        if not f.endswith(".tmp") and f != "HUB_SYNCED.txt":
            local[p] = os.path.getsize(p)
logs = os.path.join(root, "logs") + os.sep
strict = {p: n for p, n in local.items() if not p.startswith(logs)}
bad = [p for p, n in strict.items() if remote.get(p) != n]
moving = sum(1 for p, n in local.items() if p.startswith(logs) and remote.get(p) != n)
for p in bad[:20]:
    print("  not on the hub (or different size):", p)
if bad:
    sys.exit(f"PUBLISH FAILED: {len(bad)} of {len(strict)} files not verified on {repo}; run publish again")
size = sum(strict.values())
with open(os.path.join(root, "HUB_SYNCED.txt"), "w") as fh:
    fh.write(f"repo={repo} files={len(strict)} bytes={size} verified_utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
print(f"PUBLISHED: {len(strict)} checkpoint/result/data files ({size / 1e9:.2f} GB) verified on hf.co/{repo}/{root}; "
      f"upload + check {secs} s" + (f"; {moving} log files still growing (sent, not verified)" if moving else ""))
EOF
}

preflight() {
  local fail=0
  say "Machine (gpu_check.sh)"; bash scripts/gpu_check.sh || fail=1
  if [ -n "${HUB_REPO:-}" ] && [ -z "${HF_TOKEN:-}" ]; then echo "FAIL: HUB_REPO set but HF_TOKEN missing"; fail=1; fi
  say "Dataset checksums"; (cd ../dataset/combined && python check_dataset.py) || fail=1
  say "Tests (Gates 0 and 1, crash/resume, metrics)"; python -m pytest -q || fail=1
  say "Libraries, lengths, settings (check.py)"; python scripts/check.py "${ARGS[@]}" || fail=1
  [ "$fail" -eq 0 ] && say "PREFLIGHT PASSED" || { say "PREFLIGHT FAILED (see above)"; exit 1; }
}

setup() {   # install what is missing, prove the libraries work, pre-download the models; freeze working versions
  local c=(); [ -f requirements.lock.txt ] && c=(-c requirements.lock.txt) && echo "Using pinned versions from requirements.lock.txt"
  if python -c "import vllm, torch" 2>/dev/null; then
    echo "vLLM and torch already installed (vLLM image): keeping them"
    grep -vE "^(vllm|torch)\b" requirements.txt > /tmp/req_light.txt
    pip install -q -r /tmp/req_light.txt "${c[@]}"
  else
    pip install -q -r requirements.txt "${c[@]}"
  fi
  python scripts/check.py --env "${ARGS[@]}" || { say "SETUP FAILED: fix the library above"; exit 1; }
  if [ ! -f requirements.lock.txt ]; then
    pip freeze | grep -iE "^(trl|vllm|transformers|peft|torch|accelerate|datasets|sqlglot|pyyaml|wandb|huggingface.hub|flash.linear.attention|causal.conv1d)==" > requirements.lock.txt
    echo "Froze the working versions to requirements.lock.txt (commit it: later machines install exactly these)"
  fi
  say "Pre-downloading models to $HF_HOME"
  for m in $( (cfg configs/sft.yaml 'c["model"]["base"]'; SETV=(); cfg configs/sft.yaml 'c["model"]["base"]' $DRY) | sort -u); do
    cached=0
    for try in $(seq "$(cfg configs/base.yaml 'c["ops"]["download_retries"]')"); do hf download "$m" --quiet > /dev/null && { echo "  $m: cached"; cached=1; break; }; echo "  $m: attempt $try failed"; sleep 10; done
    [ "$cached" = 1 ] || { say "SETUP FAILED: could not download $m"; exit 1; }
  done
  say "SETUP OK (next: bash scripts/pipeline.sh preflight)"
}

case "$STAGE" in
  _preflight) preflight ;;
  preflight) run preflight bash scripts/pipeline.sh _preflight ;;
  _setup) setup ;;
  setup) run setup bash scripts/pipeline.sh _setup ;;

  dry)
    D=(-o $DRY "${ARGS[@]}")
    last=$(cfg configs/grpo_common.yaml 'max(c["guard"]["keep_checkpoints"])' $DRY)
    crash=$(cfg configs/grpo_common.yaml 'c["rehearsal"]["crash_at_step"]' $DRY)
    evaluate arm0 "${D[@]}"
    run sft python scripts/train_sft.py -c configs/sft.yaml "${D[@]}"
    evaluate arm1 "${D[@]}"
    publish "$RUN_ID" || echo "WARNING: publish failed; re-run: bash scripts/pipeline.sh publish $RUN_ID"      # same points as the real run
    run filter python scripts/filter_pool.py -c configs/filter.yaml "${D[@]}"
    publish "$RUN_ID" || echo "WARNING: publish failed; re-run: bash scripts/pipeline.sh publish $RUN_ID"
    for arm in $(arms); do
      if [ "$arm" = "$(arms | tail -1)" ]; then
        say "$arm with a forced crash after the step-$crash checkpoint (exit 17 expected), then resume"
        train "$arm" "${D[@]}" --set "guard.debug_crash_at_step=$crash" || true
      fi
      train "$arm" "${D[@]}"
      evaluate "${arm}_s$last" "${D[@]}"
      publish "$RUN_ID" || echo "WARNING: publish failed; re-run: bash scripts/pipeline.sh publish $RUN_ID"
    done
    for t in $(cfg configs/eval.yaml 'c["vote"]["arms"]' $DRY); do
      [ "$t" != arm1 ] && t="${t}_s$last"
      run "vote_$t" python scripts/evaluate.py -c configs/eval.yaml --target "$t" --vote "${D[@]}"
    done
    say "Resume test"
    grep -qs "resuming from checkpoint-$crash" "$LOG_DIR"/"$(arms | tail -1)"_2*.log \
      && echo "PASS: resumed from checkpoint-$crash after the crash" || echo "CHECK: no 'resuming from checkpoint-$crash' line in the logs"
    say "Rehearsal summary (sample records, small model: the numbers mean nothing, the files and columns do)"
    report "${D[@]}"
    publish "$RUN_ID" || echo "WARNING: publish failed; re-run: bash scripts/pipeline.sh publish $RUN_ID"
    say "Hub test (checkpoints published, then the SFT adapter and the last RL adapter downloaded back)"
    if [ -z "${HF_TOKEN:-}" ]; then echo "SKIPPED: HF_TOKEN not set"
    elif [ -f "runs/$RUN_ID/HUB_SYNCED.txt" ]; then
      cat "runs/$RUN_ID/HUB_SYNCED.txt"; back=$(mktemp -d); ok=1
      for a in arm1_sft/adapter "$(basename "$(ls -d runs/$RUN_ID/checkpoints/*grpo* | tail -1)")/final"; do
        hf download "$(hub_repo)" --include "runs/$RUN_ID/checkpoints/$a/*" --local-dir "$back" --quiet > /dev/null || ok=0
        diff -rq "runs/$RUN_ID/checkpoints/$a" "$back/runs/$RUN_ID/checkpoints/$a" > /dev/null || ok=0
        echo "  $a: $([ "$ok" = 1 ] && echo 'downloaded back, identical' || echo 'MISMATCH')"
      done; rm -rf "$back"
      [ "$ok" = 1 ] && echo "PASS: checkpoints on the hub and restorable" || echo "CHECK: hub copy differs"
    else echo "CHECK: no HUB_SYNCED.txt: publish failed (see the PUBLISH lines above)"; fi
    say "REHEARSAL COMPLETE (runs/$RUN_ID). Check the table, pull it (pull_results.ps1 -Sample), then: base" ;;

  base)
    evaluate arm0 "${ARGS[@]}"
    run sft python scripts/train_sft.py -c configs/sft.yaml "${ARGS[@]}"
    evaluate arm1 "${ARGS[@]}"
    report "${ARGS[@]}"
    publish "$RUN_ID" || echo "WARNING: publish failed; re-run: bash scripts/pipeline.sh publish $RUN_ID"
    say "STOP: Gate 2. Read 10 Arm 1 outputs in runs/$RUN_ID/results/arm1/*/predictions.jsonl, then: filter" ;;

  filter)
    run filter python scripts/filter_pool.py -c configs/filter.yaml "${ARGS[@]}"
    cat "runs/$RUN_ID/results/filter/summary.json"; echo
    smoke="smoke_$(date +%Y%m%d_%H%M%S)"      # fresh each time: after tuning a setting, re-run this stage to measure it
    run smoke python scripts/train_grpo.py -c "configs/grpo_$(arms | tail -1).yaml" "${ARGS[@]}" --set run_name="$smoke" \
      --set "grpo.max_steps=$(cfg configs/grpo_common.yaml 'c["smoke"]["max_steps"]')" --set grpo.report_to=none \
      --set "guard.keep_checkpoints=[$(cfg configs/grpo_common.yaml 'c["smoke"]["keep_checkpoints"]' | tr ' ' ,)]"
    grep -h "train_runtime\|\[gpu\]" "$(ls -t "$LOG_DIR"/smoke_*.log | head -1)" || true
    publish "$RUN_ID" || echo "WARNING: publish failed; re-run: bash scripts/pipeline.sh publish $RUN_ID"
    say "STOP: Gate 3. In-window count >= $(cfg configs/filter.yaml 'c["filter"]["min_in_window"]')? Step time within monitor.step_seconds_limit? GPU line: tuning table. Then: rl" ;;

  rl)   # each arm is scored right after it trains, so the first arm's held-out results exist before the next starts
    health="$LOG_DIR/health_$(date +%Y%m%d_%H%M%S).log"; mkdir -p "$LOG_DIR"
    every=$(( $(cfg configs/base.yaml 'c["ops"]["health_minutes"]') * 60 ))
    ( while true; do sleep "${HEALTH_SECONDS:-$every}"; python scripts/watch_run.py --run "$RUN_ID" >> "$health" 2>&1 || true
        echo "----" >> "$health"; done ) &
    hpid=$!; trap 'kill $hpid 2>/dev/null' EXIT
    echo "Health report every $(( every / 60 )) min -> $health   (follow it: tail -f $health)"
    for arm in $(arms); do
      train "$arm" "${ARGS[@]}"
      for s in $(cfg configs/grpo_common.yaml 'c["guard"]["keep_checkpoints"]'); do evaluate "${arm}_s$s" "${ARGS[@]}"; done
      python scripts/watch_run.py --run "$RUN_ID" || true     # monitoring must never stop training
      publish "$RUN_ID" || echo "WARNING: publish failed; re-run: bash scripts/pipeline.sh publish $RUN_ID"
    done
    report "${ARGS[@]}"
    say "STOP: Gate 4. Pull results to the laptop now (pull_results.ps1), then: eval (re-checks, skips what is scored)" ;;
  arm*) train "$STAGE" "${ARGS[@]}" ;;     # one arm alone, e.g. pipeline.sh arm2

  eval)
    for arm in $(arms); do
      for s in $(cfg configs/grpo_common.yaml 'c["guard"]["keep_checkpoints"]'); do evaluate "${arm}_s$s" "${ARGS[@]}"; done
    done
    report "${ARGS[@]}"
    publish "$RUN_ID" || echo "WARNING: publish failed; re-run: bash scripts/pipeline.sh publish $RUN_ID"
    say "STOP: Gate 5. Pull results (must print SAFE TO DESTROY) before destroying the machine" ;;

  vote)
    last=$(cfg configs/grpo_common.yaml 'max(c["guard"]["keep_checkpoints"])')
    for t in $(cfg configs/eval.yaml 'c["vote"]["arms"]'); do
      [ "$t" != arm1 ] && t="${t}_s$last"
      run "vote_$t" python scripts/evaluate.py -c configs/eval.yaml --target "$t" --vote "${ARGS[@]}"
    done
    report "${ARGS[@]}"
    say "Voting done: maj@k / pass@k table above; 'voting at step $last' line = does the gain survive voting?" ;;

  watch) python scripts/watch_run.py --run "$RUN_ID" || true ;;

  status)
    for k in real sample; do
      [ -f "runs/CURRENT_$k" ] || continue
      r=$(cat "runs/CURRENT_$k"); say "Current $k run: runs/$r"
      for f in "runs/$r"/logs/*.status; do [ -e "$f" ] && printf '  %-18s %s\n' "$(basename "$f" .status)" "$(tail -n1 "$f")"; done
      for d in "runs/$r"/checkpoints/*/; do [ -d "$d" ] && printf '  %-22s %s %s\n' "$(basename "$d")" "$(ls -d "$d"checkpoint-* 2>/dev/null | sed 's|.*/||' | tr '\n' ' ')" "$({ [ -d "${d}final" ] || [ -d "${d}merged" ]; } && echo '[finished]')"; done
    done
    say "All runs"; ls -1d runs/*/ 2>/dev/null | sed 's|/$||' || true
    say "Disk"; df -h . | tail -1
    say "GPU"; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader || true ;;

  guard)   # STOP (not destroy) this instance after <hours>: GPU billing ends, disk and runs are kept, training resumes
    hours=${2:?usage: pipeline.sh guard <hours> [instance_id]}
    id=${3:-${CONTAINER_ID:-}}; [ -z "$id" ] && [ -n "${VAST_CONTAINERLABEL:-}" ] && id=${VAST_CONTAINERLABEL#C.}
    [ -n "$id" ] || { echo "No instance id: pass it as the third argument (vastai show instances)."; exit 1; }
    [ -n "${VAST_API_KEY:-}" ] || { echo "Set VAST_API_KEY first (cloud.vast.ai -> Account -> API keys)."; exit 1; }
    command -v vastai > /dev/null || pip install -q vastai
    vastai set api-key "$VAST_API_KEY" > /dev/null
    warn=$(( $(cfg configs/base.yaml 'c["ops"]["guard_warn_minutes"]') * 60 ))
    deadline=$(( $(date +%s) + $(awk -v h="$hours" 'BEGIN { printf "%d", h * 3600 }') ))
    mkdir -p runs; msg() { echo "$(date '+%F %T') $*" | tee -a runs/GUARD.txt; }
    msg "spend guard armed: instance $id will be STOPPED at $(date -d @$deadline '+%F %T') ($hours h). Ctrl-C cancels."
    warned=0
    while [ "$(date +%s)" -lt "$deadline" ]; do
      left=$(( deadline - $(date +%s) ))
      [ "$warned" = 0 ] && [ "$left" -le "$warn" ] && { msg "WARNING: instance stops in $(( left / 60 )) min: pull results or restart the guard."; warned=1; }
      sleep "${GUARD_POLL:-60}"
    done
    msg "deadline reached: stopping instance $id (disk and runs kept; training resumes from its last checkpoint)"
    vastai stop instance "$id" ;;

  clean)   # free the GPU and temp files before a stage; never touches a running step or a full run
    if pgrep -f "^python[0-9.]* .*scripts/(train_sft|train_grpo|evaluate|filter_pool)\.py" > /dev/null; then
      echo "STOP: a pipeline step is running; not cleaning:"; pgrep -af "^python[0-9.]* .*scripts/(train_sft|train_grpo|evaluate|filter_pool)\.py"; exit 1
    fi
    if command -v supervisorctl > /dev/null && supervisorctl status vllm 2> /dev/null | grep -q RUNNING; then
      echo "  stopping Vast's vLLM server (supervisorctl stop vllm)"; supervisorctl stop vllm || true
    fi
    for sig in TERM KILL; do
      for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null); do
        ps -p "$pid" -o comm= 2> /dev/null | grep -Eiq 'python|vllm' || continue   # only GPU jobs; never an unknown PID
        echo "  $sig GPU process $pid ($(ps -p "$pid" -o comm= 2> /dev/null))"; kill -s "$sig" "$pid" 2> /dev/null || true
      done; sleep 5
    done
    rm -f /tmp/pull.tgz /tmp/manifest.txt /tmp/sample_small.tgz /tmp/req_light.txt
    for d in runs/sample_*/; do
      [ -d "$d" ] || continue
      if [ "${2:-}" = --samples ]; then echo "  deleting rehearsal $(du -sh "$d" | cut -f1) $d"; rm -rf "$d"
      else echo "  kept rehearsal $(du -sh "$d" | cut -f1) $d (delete with: pipeline.sh clean --samples)"; fi
    done
    [ "${2:-}" = --samples ] && rm -f runs/CURRENT_sample
    echo "  full runs never touched: $(ls -d runs/run_*/ 2> /dev/null | wc -l) kept"
    say "After clean"
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2> /dev/null || true; df -h . | tail -1 ;;

  publish)  # upload a run's checkpoints and results to the private hub repo and verify: pipeline.sh publish [run_id|sample]
    r=${2:-real}; case "$r" in real|sample) r=$(cat "runs/CURRENT_$r");; esac
    [ -d "runs/$r" ] || { echo "No such run: runs/$r"; exit 1; }
    : "${HF_TOKEN:?set HF_TOKEN to a write token first}"
    publish "$r" || exit 1 ;;

  backup)  # every ops.backup_minutes upload changed run files to a PRIVATE HF repo; restore: hf download <repo> --local-dir .
    repo=${2:-$(hub_repo)}
    : "${HF_TOKEN:?set HF_TOKEN to a write token first}"
    every=$(cfg configs/base.yaml 'c["ops"]["backup_minutes"]')
    echo "Backing up runs/ to $repo (private) every $every min. Merged Arm 1 weights are skipped (rebuilt from the adapter)."
    exec hf upload "$repo" . . --private --every "$every" --include "runs/*" --include "requirements.lock.txt" \
      --exclude "*/merged/*" --exclude "*/sft_run/*" --exclude "*/smoke_*/*" --exclude "*.tmp/*" --exclude "*.tmp" ;;

  *) sed -n '2,30p' "$0"; exit 1 ;;
esac
