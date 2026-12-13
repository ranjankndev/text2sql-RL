# Schema- & rule-plan grounded RL for text-to-SQL

TRL `SFTTrainer` + `GRPOTrainer` on Qwen3.5-4B (fallback Qwen3-4B). One ablation: GRPO with an execution-only reward
(Arm 2) vs. GRPO with plan + execution reward (Arm 3), both from the same SFT model (Arm 1).

Every setting lives in `configs/`; scripts only read a config. Run everything from this `script/` folder.

## Getting code and data onto a machine

Code: private GitHub repo (commit and push before renting; every run records its commit, `gpu_check.sh` warns about
uncommitted changes). Data: private Hugging Face dataset repo (GitHub rejects files over 100 MB). Image: the official
vLLM Docker image (`vllm/vllm-openai:<tag>`; PyTorch, CUDA and vLLM pre-matched); `pytorch/pytorch` also works.

```bash
cd /workspace
git clone https://github.com/<you>/t2s-rl.git script
hf download <you>/t2s-rl-data --repo-type dataset --local-dir dataset/combined
```

## Operating it (GPU machine, inside tmux)

```bash
bash scripts/pipeline.sh clean       # 0. free the GPU (Vast's vLLM template runs its own server), temp files
bash scripts/gpu_check.sh            # 1. fresh machine, BEFORE installing: free GPU memory, CUDA driver, bf16, disk, RAM, net
bash scripts/pipeline.sh guard 20    #    (own tmux window) STOP the instance after 20 h: billing ends, disk and runs kept
bash scripts/pipeline.sh setup       # 2. install what is missing + check.py --env + freeze versions + pre-download models
bash scripts/pipeline.sh preflight   # 3. machine + libraries again, data checksums, tests, every length/batch setting
bash scripts/pipeline.sh dry         # END-TO-END REHEARSAL on sample records, incl. a forced crash + resume
bash scripts/pipeline.sh base        # Arm 0 eval, SFT (Arm 1), Arm 1 eval                 -> Gate 2
bash scripts/pipeline.sh filter      # difficulty filter + 25-step smoke test               -> Gate 3
bash scripts/pipeline.sh rl          # Arm 2 + its held-out eval, then Arm 3 + its eval     -> Gate 4
bash scripts/pipeline.sh eval        # six RL checkpoints + Arm 3 vs Arm 2 + integrity      -> Gate 5
bash scripts/pipeline.sh vote        # optional: maj@k / pass@k from 8 samples, Arm 1 / 2 / 3 at step 150 (~1 GPU h)
bash scripts/pipeline.sh watch       # health report while training: progress, ETA, metrics vs healthy bands
bash scripts/pipeline.sh status      # what finished, checkpoints, disk, GPU
```

Options (environment): `NEW_RUN=1` start a new run · `RUN=<run_id>` continue a specific run ·
`MODEL=Qwen/Qwen3-4B` another base model · `SETS="grpo.report_to=none"` extra overrides for every step.
Rehearse with the real model on samples: `MODEL=Qwen/Qwen3.5-4B bash scripts/pipeline.sh dry`.

**Checkpoints go to Hugging Face, not to the laptop.** With `export HF_TOKEN=<write token>` set before the stages, `base`,
`filter`, each RL arm and `eval` end by publishing the run (checkpoints, results, logs; no merged weights) to the private
model repo `ops.hub_repo` (`ranjankn/text2sql-RL-runs`) and verifying every file; the run then holds `HUB_SYNCED.txt`.
By hand: `bash scripts/pipeline.sh publish [run_id|sample]`. During the 7-hour RL stage also run the rolling backup in
another tmux window (`Ctrl-b c`): `HF_TOKEN=... bash scripts/pipeline.sh backup` (every `ops.backup_minutes`).
uploads changed run files to a private Hugging Face repo every 15 min.

**Bring results to the laptop** (PowerShell, in `script\`):
`.\scripts\pull_results.ps1 -HostName <HOST> -Port <PORT> [-Sample] [-WaitFor arm3]` — copies one run's logs, results and
data (not checkpoints; `-IncludeCheckpoints` to copy them too) to `pulled\<run_id>\` and prints `SAFE TO DESTROY` only if
every file arrived with the same size and the checkpoints are verified on the hub.

**Gate 5 error analysis (laptop, CPU):** `python scripts\compare_arms.py -c configs\eval.yaml --audit pulled\<run_id>` writes
`results\audit_pairs.csv`: `audit.n` (30) items where exactly one of Arm 2 / Arm 3 is right, spread over splits and
difficulty. Label `error_category` in Excel, then `--tally <csv>` writes `audit_tally.md`.

## Evaluation metrics

| Metric | Where | Standard? |
|---|---|---|
| `ex` (bag: duplicates count, ORDER BY respected), `set_ex` (BIRD official set comparison) | metrics.json | standard (BIRD/Spider EX) |
| `by_difficulty` (BIRD labels), `by_complexity`, `by_domain` | metrics.json | BIRD reports EX by difficulty |
| `soft_f1`: cell overlap of result tables | metrics.json | BIRD Mini-Dev Soft-F1 |
| `r_ves`: runtime gold / prediction for correct answers, binned (`eval.r_ves`) | metrics.json | BIRD Mini-Dev R-VES |
| `table_/column_precision/recall` vs gold SQL (aliases resolved) | metrics.json | schema-linking analysis |
| error buckets: format, schema hallucination, exec error, timeout, executes-but-wrong | metrics.json | common |
| `wex`, `collision_gap_pp`, `fpr_single` (witness databases) | metrics.json | this project (test-suite-style) |
| `plan_sql_faithful` | metrics.json | this project |
| `maj@k`, `pass@k` (k = 1, 4, 8 from the same 8 samples; vote by result, tie: earliest) | vote.json | standard in RL text-to-SQL |
| McNemar Arm 3 vs Arm 2 per split and step; on maj@8 at the final step | comparison.json | standard paired test |

The Soft-F1 and R-VES definitions follow BIRD Mini-Dev's reference code as remembered (bins in `configs/eval.yaml`):
verify against the official code before publishing.

## Watching a run while it trains

`bash scripts/pipeline.sh watch` (or from the laptop:
`ssh -p <PORT> root@<HOST> "cd /workspace/script && python scripts/watch_run.py"`) reads the newest checkpoint's
metric history (updated every 10 steps) and prints, per arm: step, seconds per step, ETA, minutes since the last
checkpoint (flags a stall), and reward, r_exec, r_format, r_plan, KL, clipped answers, no-signal groups, entropy
(collapse) and mean answer length (length hacking), each with start -> now, its healthy band and OK/WARN/FAIL, plus one
verdict. During the `rl` stage the same report is appended automatically to `logs/health_<time>.log` every 10 min
(`ops.health_minutes` in configs/base.yaml; follow with `tail -f`), and TRL prints the raw metrics every 5 steps into the arm's log. Held-out EX@1 appears as soon as any target is
scored: the `rl` stage scores Arm 2 (steps 50/100/150) before Arm 3 starts, so real held-out numbers exist at ~4 h.
W&B shows the same training curves live every 5 steps. The report only reads files; it can never stop training.
W&B: `export WANDB_API_KEY=...` before the stages; project `wandb_project` in `configs/base.yaml` (text2sql-RL), one group
per run folder (Arm 2 and Arm 3 side by side). Without W&B: `SETS="grpo.report_to=none sft.report_to=none"`.

## GPU utilization: measure, then tune (Gate 3)

Every step records GPU utilization and memory every 5 s (`logs/<step>_<time>.gpu.csv`) and ends its log with a `[gpu]`
line. The `filter` stage's 25-step smoke test prints it with `train_runtime` (÷ 25 = seconds per step). Tune in
`configs/grpo_common.yaml` (applies to both arms, recorded per arm), then re-run `pipeline.sh filter` to measure again
(the filter is skipped; a fresh smoke test runs). Keep **micro-batch × accumulation = 64**: same experiment, only speed.

| Smoke test shows | Change |
|---|---|
| peak memory < 60%, utilization < 70% | `per_device_train_batch_size: 16`, `gradient_accumulation_steps: 4`; optionally `vllm_gpu_memory_utilization: 0.45` |
| peak memory > 90% or out-of-memory | `per_device_train_batch_size: 4`, `gradient_accumulation_steps: 16`; or `vllm_gpu_memory_utilization: 0.30` |
| utilization < 50% with memory fine | CPU-bound: SQL rewards; raise `sql.workers` (8 -> 16) |
| step time > 75 s after tuning | fallback: 6 prompts per step (48 completions) for both arms |

Decide before Arm 2 starts; never change these between the arms.

## Configuration: every number in one place

| File | Holds |
|---|---|
| `configs/base.yaml` | model, paths, prompt, LoRA, SQLite sandbox, **reward weights**, **ops** (hub repo, health/backup/guard intervals, gpu_check thresholds) |
| `configs/sft.yaml` | SFT settings (passed to TRL `SFTConfig`) |
| `configs/grpo_common.yaml` | GRPO settings (TRL `GRPOConfig`), resume, KL guard, kept checkpoints, **smoke test**, **health bands** |
| `configs/grpo_arm2.yaml`, `grpo_arm3.yaml` | the arms: differ only in `reward.include_plan`; the pipeline runs every `grpo_arm*.yaml` |
| `configs/eval.yaml` | evaluation, R-VES bins, voting (n, temperature, k, arms), comparison arms, targets |
| `configs/filter.yaml` | difficulty filter |
| `configs/overlays/dry_run.yaml` | rehearsal sizes, rehearsal crash step |

Scripts read these; nothing is duplicated in code. Override any value for one run with `SETS="a.b=value"`.

## Runs: timestamped, never overwritten

```
runs/run_<YYYYmmdd_HHMMSS>/              a full run        (current one: runs/CURRENT_real)
runs/sample_<YYYYmmdd_HHMMSS>_<model>/   a rehearsal       (current one: runs/CURRENT_sample)
  checkpoints/arm1_sft/{adapter,merged}  checkpoints/arm{2,3}_*/checkpoint-N, final/, resolved_config.json
  results/<target>/<split>/{predictions.jsonl, metrics.json (EX, set EX, W-EX, by domain / difficulty / complexity)}   results/filter/   results/summary.md, comparison.json
  data/grpo_filtered.jsonl               logs/<step>_<YYYYmmdd_HHMMSS>.log (one per attempt)   logs/<step>.status
  MODEL_LOCK.txt                         requirements.lock.txt
```

## Restartability: what happens after a crash

Re-run the same `pipeline.sh` stage; it continues the current run.

| Step | Finished | Crashed |
|---|---|---|
| SFT | `merged/` exists: skipped | resumes from the last epoch checkpoint; if only the merge failed, merges only |
| Evaluation | all `metrics.json` exist (written last): skipped | re-scores that target |
| Filter | output exists: skipped, never overwritten (both arms must share it) | redone |
| GRPO | `final/` exists: skipped | resumes from the last **complete** checkpoint (weights, optimizer, scheduler, RNG, step) |

- GRPO saves every 10 steps (~12 min); keeps steps 50/100/150 (evaluated) + the newest 2.
- A checkpoint cut off mid-save (no readable `trainer_state.json`, which transformers writes last) is moved to `incomplete/`.
- KL guard (KL > 0.15 twice): stops **without** saving the diverged state, writes `KL_STOPPED`, exits 3 (step FAILED).
  Auto-resume then refuses; pick a clean checkpoint: `SETS="resume=runs/<run>/checkpoints/<arm>/checkpoint-N"`.
- Outputs are written to `*.tmp` and renamed, so a crash never leaves a file that looks finished.
- Training file and code are hashed per arm; a changed training file stops the run; `compare_arms.py` checks both arms
  used the same file, code and config (only `run_name` / `include_plan` may differ).
- A run is locked to one base model (`MODEL_LOCK.txt`); mixing models is refused.
- `--force` on any script redoes that step; the old output is renamed, never deleted.
- Machine lost: on a new machine `hf download ranjankn/text2sql-RL-runs --include "runs/<run_id>/*" --local-dir .`, then `RUN=<run_id> bash scripts/pipeline.sh base`
  (re-merges Arm 1 from its adapter) and continue with the stage you were in.

## Folder layout

```
configs/   base (model, paths, prompt, LoRA, sandbox) · sft · grpo_common · grpo_arm2 · grpo_arm3 · eval · filter
           overlays/dry_run.yaml (sample rehearsal)
src/t2s/   config · data · sql_exec · plan_verifier · rewards · modeling · generation · metrics · evaluation · checkpoints
scripts/   pipeline.sh  the one entry point on the GPU machine (stages, incl. guard, backup and publish)
           gpu_check.sh  fresh machine, before installing      pull_results.ps1  laptop: copy a run back, verify
           check.py  libraries / lengths / model load           watch_run.py  health report
           train_sft · train_grpo · evaluate (--vote) · filter_pool · compare_arms
           audit_data.py  data maintenance: per-record audit after a dataset rebuild (not part of a run)
tests/     test_gates (locked Gate 0/1) · test_pipeline · test_checkpoints (crash and resume)
```

The dataset is read in place from `../dataset/combined` and never written (`paths.data_dir`, `paths.db_root`).
On the GPU machine keep `/workspace/script` and `/workspace/dataset/combined` side by side.

## Data format (one JSON object per line)

| Field | Files | Notes |
|---|---|---|
| `id` | all | unique across all files |
| `source`, `domain`, `db_id` | all | `bird` / `custom`; `bird`, `c-banking`, `c-telecom` |
| `db_path`, `witness_db_paths` | all / eval_custom | relative to `paths.db_root` |
| `messages` or `question` + `schema_text` (+ `evidence`) | all | an assistant turn in `messages` is dropped from the prompt |
| `gold_sql`, `gold_completion` | all | `<plan>` (tables, joins, grain, filters) + one ```` ```sql ```` block |
| `ddl_schema`, `join_graph` | all | `{table: {column: type}}`; list of `["a.col", "b.col"]` |
| `trap_sql` | eval_custom | witness gate (6 items) |

Plan grammar: `grain:` = aggregates of the outermost SELECT with table names, DISTINCT kept, else `ROW`.

## Checks before spending GPU time (laptop or GPU machine)

```bash
pytest -v                                   # Gates 0 and 1 + crash/resume behaviour
python scripts/check.py --lengths           # every length and batch setting against every row
python scripts/check.py --model             # model loads, LoRA avoids the vision tower (~16 GB RAM)
python scripts/audit_data.py                # per-record data audit
```

Trained checkpoints (Arms 1–3) are never used as candidate SQL generators in Paper A.
