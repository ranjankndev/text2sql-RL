#!/usr/bin/env bash
# The whole run, in stages that stop at the runbook's human gates. Every stage is safe to re-run after any crash or
# lost SSH connection: finished steps are skipped, GRPO resumes from its last complete checkpoint.
# Every output of a run goes to its own timestamped folder, so nothing is ever overwritten:
#   runs/run_<YYYYmmdd_HHMMSS>/              full run      (current one remembered in runs/CURRENT_real)
#   runs/sample_<YYYYmmdd_HHMMSS>_<model>/   rehearsal     (current one remembered in runs/CURRENT_sample)
#     checkpoints/ results/ data/ logs/<step>_<YYYYmmdd_HHMMSS>.log logs/<step>.status MODEL_LOCK.txt
# Run inside tmux, from /workspace/script. On a freshly rented machine, first: bash scripts/gpu_check.sh
#
#   bash scripts/pipeline.sh setup       install libraries (pinned by requirements.lock.txt if present) + check them
#   bash scripts/pipeline.sh preflight   GPU check, libraries, data checksums, tests, every length/batch setting
#   bash scripts/pipeline.sh dry         END-TO-END REHEARSAL on sample records, incl. a forced crash + resume.
#                                         Prints the summary table. Do this before any full stage.
#   bash scripts/pipeline.sh base        Arm 0 eval, SFT (Arm 1), Arm 1 eval          -> stop at Gate 2
#   bash scripts/pipeline.sh filter      difficulty filter + 25-step smoke test        -> stop at Gate 3
#   bash scripts/pipeline.sh rl          Arm 2, its held-out eval, Arm 3, its eval      -> Gate 4
#   bash scripts/pipeline.sh eval        all six RL checkpoints + Arm 3 vs Arm 2       -> Gate 5
#   bash scripts/pipeline.sh vote        optional: maj@k / pass@k (8 samples) for Arm 1, Arm 2, Arm 3 at step 150
#   bash scripts/pipeline.sh watch       health report: progress, ETA, metrics vs healthy bands (any time)
#   bash scripts/pipeline.sh status      what has finished, latest checkpoints, disk, GPU
#
# Environment (optional):
#   NEW_RUN=1               start a new timestamped run instead of continuing the current one
#   RUN=run_20261212_213000 continue that specific run
#   MODEL=Qwen/Qwen3-4B     use another base model (applied to every step; a run is locked to one model)
#   SETS="a.b=1 c.d=x"      extra config overrides for every step, e.g. SETS="grpo.report_to=none"
#   HUB_REPO=user/repo      checked by preflight; used by scripts/backup.sh for off-machine backups
set -euo pipefail
cd "$(dirname "$0")/.."
# Model downloads live on the big /workspace disk and are shared by every stage (and by vLLM).
export HF_HOME=${HF_HOME:-$(cd .. && pwd)/.hf_cache}

STAGE=${1:-}
SETV=()                                   # overrides as key=value, applied to every step
[ -n "${MODEL:-}" ] && SETV+=("model.base=$MODEL")
for s in ${SETS:-}; do SETV+=("$s"); done
say() { printf '\n==== %s ====\n' "$*"; }

# ---- which run folder: continue the current one, or start a new timestamped one
kind=real; [ "$STAGE" = dry ] && kind=sample
pointer=runs/CURRENT_$kind
if [ -n "${RUN:-}" ]; then RUN_ID=$RUN
elif [ "${NEW_RUN:-0}" = 1 ] || [ ! -f "$pointer" ]; then
  RUN_ID="run_$(date +%Y%m%d_%H%M%S)"
  if [ "$kind" = sample ]; then
    m=$(python -c "import sys; sys.path.insert(0,'src'); from t2s.config import load_config; print(load_config('configs/eval.yaml', ['configs/overlays/dry_run.yaml'], sys.argv[1:])['model']['base'].split('/')[-1])" "${SETV[@]}")
    RUN_ID="sample_$(date +%Y%m%d_%H%M%S)_$m"
  fi
else RUN_ID=$(cat "$pointer"); fi
case "$STAGE" in
  preflight|_preflight|setup|_setup|status|watch|"") ;;
  *) mkdir -p "runs/$RUN_ID"; echo "$RUN_ID" > "$pointer"
     [ -f requirements.lock.txt ] && cp -n requirements.lock.txt "runs/$RUN_ID/" ;;   # each run records its versions
esac
SETV+=("run_id=$RUN_ID")
ARGS=(); for s in "${SETV[@]}"; do ARGS+=(--set "$s"); done
export LOG_DIR="runs/$RUN_ID/logs"
case "$STAGE" in preflight|_preflight|setup|_setup) export LOG_DIR="runs/_preflight/logs";; esac
run() { local name=$1; shift; bash scripts/run_stage.sh "$name" "$@"; }
case "$STAGE" in ""|status|watch|preflight|_preflight|setup|_setup) ;; *) echo "Run: runs/$RUN_ID" ;; esac

preflight() {
  local fail=0
  say "Machine (scripts/gpu_check.sh)"; bash scripts/gpu_check.sh || fail=1
  say "Libraries (scripts/check_env.py)"; python scripts/check_env.py "${ARGS[@]}" || fail=1
  if [ -n "${HUB_REPO:-}" ] && [ -z "${HF_TOKEN:-}" ]; then echo "FAIL: HUB_REPO set but HF_TOKEN missing (backups would fail)"; fail=1; fi
  say "Dataset checksums"; (cd ../dataset/combined && python check_dataset.py) || fail=1
  say "Tests (Gates 0 and 1, crash/resume, metrics)"; python -m pytest -q || fail=1
  say "Lengths and settings"; python scripts/check_model.py --no_model "${ARGS[@]}" || fail=1
  [ "$fail" -eq 0 ] && say "PREFLIGHT PASSED" || { say "PREFLIGHT FAILED (see above)"; exit 1; }
}

setup() {   # install what is missing, prove the libraries work, pre-download the models; freeze working versions
  local c=(); [ -f requirements.lock.txt ] && c=(-c requirements.lock.txt) && echo "Using pinned versions from requirements.lock.txt"
  if python -c "import vllm, torch" 2>/dev/null; then
    echo "vLLM $(python -c 'import vllm; print(vllm.__version__)') and torch already installed (vLLM image): keeping them"
    grep -vE "^(vllm|torch)\b" requirements.txt > /tmp/req_light.txt
    pip install -q -r /tmp/req_light.txt "${c[@]}"
  else
    pip install -q -r requirements.txt "${c[@]}"
  fi
  python scripts/check_env.py "${ARGS[@]}" || { say "SETUP FAILED: fix the library above (often: another version in requirements.txt)"; exit 1; }
  if [ ! -f requirements.lock.txt ]; then
    pip freeze | grep -iE "^(trl|vllm|transformers|peft|torch|accelerate|datasets|sqlglot|pyyaml|wandb|huggingface.hub)==" > requirements.lock.txt
    echo "Froze the working versions to requirements.lock.txt (commit it: later machines install exactly these)"
  fi
  say "Pre-downloading models to $HF_HOME (a network problem shows up now, not in the middle of a stage)"
  local models; models=$(python -c "import sys; sys.path.insert(0,'src'); from t2s.config import load_config as L
print(L('configs/sft.yaml', [], sys.argv[1:])['model']['base']); print(L('configs/sft.yaml', ['configs/overlays/dry_run.yaml'], [a for a in sys.argv[1:] if not a.startswith('model.')])['model']['base'])" "${SETV[@]}")
  for m in $(echo "$models" | sort -u); do
    for try in 1 2 3; do hf download "$m" --quiet > /dev/null && { echo "  $m: cached"; break; }; echo "  $m: attempt $try failed, retrying"; sleep 10; done
  done
  say "SETUP OK (next: bash scripts/pipeline.sh preflight)"
}

report() {  # summary table of everything scored so far, Arm 3 vs Arm 2 when both exist, and the integrity check
  python scripts/compare_arms.py -c configs/eval.yaml "$@"
}

case "${1:-}" in
  _preflight) preflight ;;
  preflight) run preflight bash scripts/pipeline.sh _preflight ;;
  _setup) setup ;;
  setup) run setup bash scripts/pipeline.sh _setup ;;

  dry)
    D=(-o configs/overlays/dry_run.yaml "${ARGS[@]}")
    run arm0   python scripts/evaluate.py    -c configs/eval.yaml --target arm0 "${D[@]}"
    run sft    python scripts/train_sft.py   -c configs/sft.yaml "${D[@]}"
    run arm1   python scripts/evaluate.py    -c configs/eval.yaml --target arm1 "${D[@]}"
    run filter python scripts/filter_pool.py -c configs/filter.yaml "${D[@]}"
    run arm2   python scripts/train_grpo.py  -c configs/grpo_arm2.yaml "${D[@]}"
    say "Arm 3 with a forced crash after the step-4 checkpoint (exit 17 expected), then resume"
    run arm3_crash python scripts/train_grpo.py -c configs/grpo_arm3.yaml "${D[@]}" --set guard.debug_crash_at_step=4 || true
    run arm3   python scripts/train_grpo.py  -c configs/grpo_arm3.yaml "${D[@]}"
    run eval_arm2_s6 python scripts/evaluate.py -c configs/eval.yaml --target arm2_s6 "${D[@]}"
    run eval_arm3_s6 python scripts/evaluate.py -c configs/eval.yaml --target arm3_s6 "${D[@]}"
    for t in arm1 arm2_s6 arm3_s6; do run "vote_$t" python scripts/vote_eval.py -c configs/eval.yaml --target "$t" "${D[@]}"; done
    say "Resume test"
    if grep -qs "resuming from checkpoint-4" "$LOG_DIR"/arm3_2*.log; then echo "PASS: Arm 3 resumed from checkpoint-4 after the crash"
    else echo "CHECK: no 'resuming from checkpoint-4' line in $LOG_DIR/arm3_*.log"; fi
    say "Rehearsal summary (sample records, tiny model: the numbers mean nothing, the files and columns do)"
    report "${D[@]}" --steps 6
    say "REHEARSAL COMPLETE (runs/$RUN_ID). Check the table above, pull it to the laptop (pull_results.ps1 -Sample), then: base" ;;

  base)
    run arm0 python scripts/evaluate.py  -c configs/eval.yaml --target arm0 "${ARGS[@]}"
    run sft  python scripts/train_sft.py -c configs/sft.yaml "${ARGS[@]}"
    run arm1 python scripts/evaluate.py  -c configs/eval.yaml --target arm1 "${ARGS[@]}"
    report "${ARGS[@]}"
    say "STOP: Gate 2 (runbook Phase 5). Read 10 Arm 1 outputs in runs/$RUN_ID/results/arm1/*/predictions.jsonl, then: filter" ;;

  filter)
    run filter python scripts/filter_pool.py -c configs/filter.yaml "${ARGS[@]}"
    cat "runs/$RUN_ID/results/filter/summary.json"
    smoke="smoke_$(date +%Y%m%d_%H%M%S)"      # fresh each time: after tuning a setting, re-run this stage to measure it
    run smoke python scripts/train_grpo.py -c configs/grpo_arm3.yaml "${ARGS[@]}" \
      --set run_name="$smoke" --set grpo.max_steps=25 --set grpo.report_to=none --set "guard.keep_checkpoints=[20]"
    grep -h "train_runtime\|\[gpu\]" "$(ls -t "$LOG_DIR"/smoke_*.log | head -1)" || true
    say "STOP: Gate 3 (runbook Phase 6). In-window count >= 150? Step time <= 75 s? GPU line above: see the tuning table. Then: rl" ;;

  arm2) run arm2 python scripts/train_grpo.py -c configs/grpo_arm2.yaml "${ARGS[@]}" ;;
  arm3) run arm3 python scripts/train_grpo.py -c configs/grpo_arm3.yaml "${ARGS[@]}" ;;
  rl)   # each arm is scored right after it finishes, so Arm 2's held-out results exist before Arm 3 starts
    # Health report appended to logs/health_<time>.log every HEALTH_MINUTES (default 10) while this stage runs.
    health="$LOG_DIR/health_$(date +%Y%m%d_%H%M%S).log"; mkdir -p "$LOG_DIR"
    ( while true; do sleep "${HEALTH_SECONDS:-$(( ${HEALTH_MINUTES:-10} * 60 ))}"; python scripts/watch_run.py --run "$RUN_ID" >> "$health" 2>&1 || true
        echo "----" >> "$health"; done ) &
    hpid=$!; trap 'kill $hpid 2>/dev/null' EXIT
    echo "Health report every ${HEALTH_MINUTES:-10} min -> $health   (follow it: tail -f $health)"
    for arm in arm2 arm3; do
      cfg=configs/grpo_$([ $arm = arm2 ] && echo arm2 || echo arm3).yaml
      run "$arm" python scripts/train_grpo.py -c "$cfg" "${ARGS[@]}"
      for s in 50 100 150; do run "eval_${arm}_s$s" python scripts/evaluate.py -c configs/eval.yaml --target "${arm}_s$s" "${ARGS[@]}"; done
      python scripts/watch_run.py --run "$RUN_ID" || true     # monitoring must never stop training
    done
    report "${ARGS[@]}"
    say "STOP: Gate 4. Pull results to the laptop now (pull_results.ps1), then: eval (re-checks, skips what is scored)" ;;

  eval)
    for t in arm2_s50 arm2_s100 arm2_s150 arm3_s50 arm3_s100 arm3_s150; do
      run "eval_$t" python scripts/evaluate.py -c configs/eval.yaml --target "$t" "${ARGS[@]}"
    done
    report "${ARGS[@]}"
    say "STOP: Gate 5. Pull results (must print SAFE TO DESTROY) before destroying the machine" ;;

  vote)
    for t in arm1 arm2_s150 arm3_s150; do run "vote_$t" python scripts/vote_eval.py -c configs/eval.yaml --target "$t" "${ARGS[@]}"; done
    report "${ARGS[@]}"
    say "Voting done: maj@k / pass@k table above; 'voting at step 150' line = does Arm 3's gain survive voting?" ;;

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

  *) sed -n '2,30p' "$0"; exit 1 ;;
esac
