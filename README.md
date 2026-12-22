<h1 align="center">Beyond Execution Match<br>Trustworthy SQL from a 4B Model</h1>

<p align="center"><b>Plan-grounded reinforcement learning for text-to-SQL with Qwen3.5-4B</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/held--out_accuracy-25.4%25_%E2%86%92_45.7%25-15803d?style=for-the-badge" alt="Held-out accuracy, base to RL: 25.4% to 45.7%">
  <img src="https://img.shields.io/badge/schema_hallucinations-%E2%88%9256%25_vs_SFT-0284b8?style=for-the-badge" alt="Schema hallucinations: 56% fewer than SFT">
  <img src="https://img.shields.io/badge/LLM_judges-0-0b1424?style=for-the-badge" alt="LLM judges in the reward: 0">
</p>

<p align="center">
  <a href="https://huggingface.co/Qwen"><img src="https://img.shields.io/badge/model-Qwen3.5--4B-0284b8?style=flat-square" alt="Model: Qwen3.5-4B"></a>
  <img src="https://img.shields.io/badge/method-LoRA%20SFT%20%2B%20Dr.%20GRPO-0b1424?style=flat-square" alt="Method: LoRA SFT + Dr. GRPO">
  <img src="https://img.shields.io/badge/TRL-1.20-0b1424?style=flat-square" alt="TRL 1.20">
  <img src="https://img.shields.io/badge/python-3.10%2B-0b1424?style=flat-square" alt="Python 3.10+">
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#the-reward">The reward</a> ·
  <a href="#limitations-and-next-steps">Limitations</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="Beyond%20Execution%20Match%20%E2%80%94%20Trustworthy%20SQL%20from%20a%204B%20Model.pdf">Slides (PDF)</a>
</p>

Text-to-SQL models often fail silently: the query runs, but it counts accounts instead of customers, or a join duplicates rows.
A reward that only checks the final result says little about why an answer is wrong. Here the model writes a short query plan
before its SQL, and plain code grades both.

> **Research question.** Does rewarding a code-verified query plan, on top of execution match, improve GRPO over an
> execution-only reward on Qwen3.5-4B?

## How it works

**Training pipeline.** The two RL runs differ in one switch: whether the plan checks are paid.

```mermaid
flowchart LR
    A["<b>Stage 0</b><br/>Qwen3.5-4B<br/>untrained base"] --> B["<b>Stage 1: LoRA SFT</b><br/>176 examples<br/>learns plan + SQL format"]
    B --> C["<b>Stage 2: Dr. GRPO</b><br/>λ = 0, answer-only reward<br/>431 questions"]
    B --> D["<b>Stage 2: Dr. GRPO</b><br/>λ = 1, plan + answer reward<br/>431 questions"]
    C --> E["<b>Held-out test</b><br/>197 questions<br/>119 BIRD, 78 business"]
    D --> E
    classDef plain fill:#f8fafc,stroke:#94a3b8,color:#0f172a
    classDef key fill:#e3f2f9,stroke:#0284b8,stroke-width:2px,color:#0f172a
    class A,B,C,E plain
    class D key
```

**Inside one RL step.** Repeated for 150 steps × 8 questions.

```mermaid
flowchart LR
    Q["<b>Question</b><br/>with its schema"] --> T["<b>8 attempts</b><br/>each a plan, then SQL"]
    T --> G["<b>Code grader</b><br/>sqlglot + SQLite<br/>no LLM judge"]
    G --> M["<b>Compare</b><br/>score minus<br/>group mean"]
    M --> R["<b>Reinforce</b><br/>better answers<br/>become likelier"]
    R -. next question .-> Q
    classDef plain fill:#f8fafc,stroke:#94a3b8,color:#0f172a
    classDef key fill:#e3f2f9,stroke:#0284b8,stroke-width:2px,color:#0f172a
    class Q,T,M,R plain
    class G key
```

## Results

Share of held-out questions whose SQL returns the correct result. RL runs are at step 150.

| Model | Overall (n = 197) | Unseen BIRD databases (n = 119) | Business SQL (n = 78) |
|:--|--:|--:|--:|
| Base model | 50 · 25.4% | 27.7% | 21.8% |
| LoRA SFT | 77 · 39.1% | 37.0% | 42.3% |
| RL: answer-only (λ = 0) | 84 · 42.6% | **49.6%** | 32.1% |
| **RL: plan + answer (λ = 1)** | **90 · 45.7%** | 47.1% | **43.6%** |

- **RL improved on SFT.** Plan + answer RL solved 90 of 197 questions against 77 for SFT (+6.6 points, p = 0.029).
- **The plan reward's overall gain is not statistically significant.** It solved 90 questions against 84 for answer-only (+3.0 points, p = 0.31), and
  gave no extra gain on unseen BIRD databases.
- **The plan reward held business accuracy steady.** At step 150 it scored 43.6%, against 32.1% for answer-only. This is a pilot
  result on 78 questions.
- **Both RL runs cut schema hallucinations by 56%**, from 34 to 15 of 197 answers.

### Accuracy during RL

87% of RL practice was BIRD. Business accuracy fell without the plan reward and ended near the SFT level with it.

| Test set | RL run | SFT start | Step 50 | Step 100 | Step 150 |
|:--|:--|--:|--:|--:|--:|
| Unseen BIRD databases | Answer-only | 37.0% | 45.4% | 45.4% | **49.6%** |
| | Plan + answer | 37.0% | 40.3% | 42.9% | 47.1% |
| Business SQL | Answer-only | 42.3% | 47.4% | 34.6% | 32.1% |
| | Plan + answer | 42.3% | 42.3% | 38.5% | **43.6%** |

Checkpoint choice matters: answer-only peaked early, at step 50, with 91 of 197 correct. That is level with plan + answer at step 150.

### Other measures

RL results are at step 150. Bold marks the best score in a row.

| Metric | SFT | RL: answer-only (λ = 0) | RL: plan + answer (λ = 1) |
|:--|--:|--:|--:|
| Majority vote of 8, BIRD | 44.5% | **52.9%** | **52.9%** |
| Majority vote of 8, business | 43.6% | 38.5% | **44.9%** |
| Hard zero-signal queries solved (n = 40) | 2 | 9 | **13** |
| SQL follows its plan, BIRD (executed SQL) | **80%** | 77% | 75% |
| SQL follows its plan, business (executed SQL) | **95%** | 84% | 88% |
| Schema hallucinations (of 197, lower is better) | 34 | **15** | **15** |

**Silent failures remain the main problem.** Of the 197 answers from plan + answer RL, 90 were correct, 80 ran but returned the wrong
result, and 27 failed with a schema or SQL error.

**No lucky matches found.** All 28 banking test queries were re-checked on two extra databases, and none had passed by coincidence.

## The reward

The model answers with a four-line plan, then one SQLite query:

````text
<plan>
tables: customers, accounts
joins: accounts.customer_id = customers.customer_id
grain: COUNT(DISTINCT customers.customer_id)
filters: dpd >= 30; snapshot_date = '2026-11-30'
</plan>
```sql
SELECT COUNT(DISTINCT c.customer_id)
FROM customers AS c
JOIN accounts AS a ON a.customer_id = c.customer_id
WHERE a.dpd >= 30 AND a.snapshot_date = '2026-11-30';
```
````

`sqlglot` and a read-only SQLite sandbox score it. No LLM judge is involved.

| Check | Reward | Answer-only | Plan + answer |
|:--|--:|:-:|:-:|
| Format: valid four-line plan and one SQL block | 0.05 | ✓ | ✓ |
| Plan: tables and columns exist in the schema | 0.05 | | ✓ |
| Plan: joins are in the allowed join graph | 0.05 | | ✓ |
| Plan: SQL uses the tables and grain the plan states | 0.05 | | ✓ |
| Execution: result matches the gold answer | 1.00 | ✓ | ✓ |
| Execution: runs, but the result is wrong | 0.05 | ✓ | ✓ |
| **Maximum score** | | **1.05** | **1.20** |

```math
R_\lambda = R_{\text{fmt}} + \lambda R_{\text{plan}} + R_{\text{exec}} \qquad \hat{A}_i = r_i - \frac{1}{G}\sum_{j=1}^{G} r_j
```

Three choices keep partial credit from being gamed:

- **Bounded credit.** A wrong answer earns at most 0.25; a correct one earns at least 1.00.
- **Unscaled advantage.** Scores are not divided by the group's standard deviation, so small differences in partial credit stay small.
- **Length-unbiased loss.** Dr. GRPO divides by a constant length, and a KL term (β = 0.02) keeps the model near its SFT start.

## Data and setup

| Split | BIRD | Banking | Telecom | Total |
|:--|--:|--:|--:|--:|
| SFT | 116 | 30 | 30 | 176 |
| RL | 374 | 23 | 34 | 431 |
| Held-out test | 119 | 28 | 50 | 197 |

No question appears in more than one split. The BIRD test uses databases never seen in training. The business test uses new
questions on the training databases.

**Compute:** one RTX A6000 (48 GB), about 16 GPU-hours of training. **RL settings:** 150 steps, 8 questions × 8 attempts per step,
up to 512 tokens per answer.

## Limitations and next steps

| Limitation | Next step |
|:--|:--|
| One training seed | Three seeds |
| 87% of RL questions came from BIRD | A balanced domain mix |
| The plan grader does not check filters | Grade whether the `WHERE` clause follows the plan |
| Accuracy depends on the checkpoint chosen | Select checkpoints on validation data from both domains |

## Quick start

The tests run on a laptop CPU. Those that need the dataset are skipped when it is absent.

```bash
git clone https://github.com/ranjankndev/text2sql-RL.git script && cd script
pip install pytest sqlglot pyyaml
pytest -v
```

The full experiment needs a 48 GB GPU and the dataset, which is not included in this repository. One script runs every stage and
can resume after a crash:

```bash
bash scripts/pipeline.sh setup       # install, check and freeze library versions
bash scripts/pipeline.sh preflight   # machine, data checksums, tests, length limits
bash scripts/pipeline.sh dry         # small end-to-end rehearsal
bash scripts/pipeline.sh base        # score the base model, train and score SFT
bash scripts/pipeline.sh filter      # select RL questions by difficulty
bash scripts/pipeline.sh rl          # train and score both RL runs
bash scripts/pipeline.sh eval        # compare all checkpoints
bash scripts/pipeline.sh vote        # optional: majority vote of 8
```

Read the [operations guide](#operations-guide) first: it covers the dataset location, tokens, monitoring, recovery and metric definitions.

## Repository map

| Path | Contents |
|:--|:--|
| [`src/t2s/plan_verifier.py`](src/t2s/plan_verifier.py) | Plan parser and the three plan checks |
| [`src/t2s/rewards.py`](src/t2s/rewards.py) | The reward passed to GRPO |
| [`src/t2s/sql_exec.py`](src/t2s/sql_exec.py) | SQLite sandbox and result matching |
| [`configs/`](configs) | Every setting; the two RL runs are `grpo_arm2.yaml` (answer-only) and `grpo_arm3.yaml` (plan + answer) |
| [`scripts/`](scripts) | Pipeline, training, evaluation and monitoring |
| [`tests/`](tests) | Data gates, reward checks, crash-and-resume tests |
| [`DECISION_LOG.md`](DECISION_LOG.md) | Dated record of decisions and deviations |
| [`DATASET_FIXES.md`](DATASET_FIXES.md) | Dataset audit and corrections |

Checkpoints and run outputs: [ranjankn/text2sql-RL-runs](https://huggingface.co/ranjankn/text2sql-RL-runs) on Hugging Face.

## Operations guide

<details>
<summary><b>Show the full guide: GPU machine, monitoring, crash recovery, metrics and data format</b></summary>

Every setting lives in `configs/`; scripts only read a config. Run every command from the repository root, called `script/` below.

| Name in code and logs | Name in the README |
|---|---|
| Arm 0 | Base model |
| Arm 1 | LoRA SFT |
| Arm 2 | RL, answer-only reward (λ = 0) |
| Arm 3 | RL, plan + answer reward (λ = 1) |

### Getting code and data onto a machine

Code: this GitHub repo (commit and push before renting; every run records its commit, `gpu_check.sh` warns about
uncommitted changes). Data: private Hugging Face dataset repo (GitHub rejects files over 100 MB). Image: the official
vLLM Docker image (`vllm/vllm-openai:<tag>`; PyTorch, CUDA and vLLM pre-matched); `pytorch/pytorch` also works.

```bash
cd /workspace
git clone https://github.com/ranjankndev/text2sql-RL.git script
hf download <your-hf-user>/t2s-rl-data --repo-type dataset --local-dir dataset/combined
```

### Operating it (GPU machine, inside tmux)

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
By hand: `bash scripts/pipeline.sh publish [run_id|sample]`. During the RL stage (about 12.5 hours at the measured step time) also run the rolling backup in
another tmux window (`Ctrl-b c`): `HF_TOKEN=... bash scripts/pipeline.sh backup` (uploads changed run files every `ops.backup_minutes`, 15 by default).

**Bring results to the laptop** (PowerShell, in `script\`):
`.\scripts\pull_results.ps1 -HostName <HOST> -Port <PORT> [-Sample] [-WaitFor arm3]` — copies one run's logs, results and
data (not checkpoints; `-IncludeCheckpoints` to copy them too) to `pulled\<run_id>\` and prints `SAFE TO DESTROY` only if
every file arrived with the same size and the checkpoints are verified on the hub.

**Gate 5 error analysis (laptop, CPU):** `python scripts\compare_arms.py -c configs\eval.yaml --audit pulled\<run_id>` writes
`results\audit_pairs.csv`: `audit.n` (30) items where exactly one of Arm 2 / Arm 3 is right, spread over splits and
difficulty. Label `error_category` in Excel, then `--tally <csv>` writes `audit_tally.md`.

### Evaluation metrics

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

### Watching a run while it trains

`bash scripts/pipeline.sh watch` (or from the laptop:
`ssh -p <PORT> root@<HOST> "cd /workspace/script && python scripts/watch_run.py"`) reads the newest checkpoint's
metric history (updated every 10 steps) and prints, per arm: step, seconds per step, ETA, minutes since the last
checkpoint (flags a stall), and reward, r_exec, r_format, r_plan, KL, clipped answers, no-signal groups, entropy
(collapse) and mean answer length (length hacking), each with start -> now, its healthy band and OK/WARN/FAIL, plus one
verdict. During the `rl` stage the same report is appended automatically to `logs/health_<time>.log` every 10 min
(`ops.health_minutes` in configs/base.yaml; follow with `tail -f`), and TRL prints the raw metrics every 5 steps into the arm's log. Held-out EX@1 appears as soon as any target is
scored: the `rl` stage scores Arm 2 (steps 50/100/150) before Arm 3 starts, so real held-out numbers exist about halfway through the stage.
W&B shows the same training curves live every 5 steps. The report only reads files; it can never stop training.
W&B: `export WANDB_API_KEY=...` before the stages; project `wandb_project` in `configs/base.yaml` (text2sql-RL), one group
per run folder (Arm 2 and Arm 3 side by side). Without W&B: `SETS="grpo.report_to=none sft.report_to=none"`.

### GPU utilization: measure, then tune (Gate 3)

Every step records GPU utilization and memory every 5 s (`logs/<step>_<time>.gpu.csv`) and ends its log with a `[gpu]`
line. The `filter` stage's 25-step smoke test prints it with `train_runtime` (÷ 25 = seconds per step). Tune in
`configs/grpo_common.yaml` (applies to both arms, recorded per arm), then re-run `pipeline.sh filter` to measure again
(the filter is skipped; a fresh smoke test runs). Keep **micro-batch × accumulation = 64**: same experiment, only speed.

| Smoke test shows | Change |
|---|---|
| peak memory < 60%, utilization < 70% | `per_device_train_batch_size: 16`, `gradient_accumulation_steps: 4`; optionally `vllm_gpu_memory_utilization: 0.45` |
| peak memory > 90% or out-of-memory | `per_device_train_batch_size: 4`, `gradient_accumulation_steps: 16`; or `vllm_gpu_memory_utilization: 0.30` |
| utilization < 50% with memory fine | CPU-bound: SQL rewards; raise `sql.workers` (8 -> 16) |
| step time > 160 s after tuning (`monitor.step_seconds_limit`) | fallback: 6 prompts per step (48 completions) for both arms |

The reported run used `per_device_train_batch_size: 4` × `gradient_accumulation_steps: 16` on an RTX A6000: 8 × 8 peaked at 47 of 48 GB with
out-of-memory retries (DECISION_LOG.md, 13 Dec 11:50).

Decide before Arm 2 starts; never change these between the arms.

### Configuration: every number in one place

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

### Runs: timestamped, never overwritten

```
runs/run_<YYYYmmdd_HHMMSS>/              a full run        (current one: runs/CURRENT_real)
runs/sample_<YYYYmmdd_HHMMSS>_<model>/   a rehearsal       (current one: runs/CURRENT_sample)
  checkpoints/arm1_sft/{adapter,merged}  checkpoints/arm{2,3}_*/checkpoint-N, final/, resolved_config.json
  results/<target>/<split>/{predictions.jsonl, metrics.json (EX, set EX, W-EX, by domain / difficulty / complexity)}   results/filter/   results/summary.md, comparison.json
  data/grpo_filtered.jsonl               logs/<step>_<YYYYmmdd_HHMMSS>.log (one per attempt)   logs/<step>.status
  MODEL_LOCK.txt                         requirements.lock.txt
```

### Restartability: what happens after a crash

Re-run the same `pipeline.sh` stage; it continues the current run.

| Step | Finished | Crashed |
|---|---|---|
| SFT | `merged/` exists: skipped | resumes from the last epoch checkpoint; if only the merge failed, merges only |
| Evaluation | all `metrics.json` exist (written last): skipped | re-scores that target |
| Filter | output exists: skipped, never overwritten (both arms must share it) | redone |
| GRPO | `final/` exists: skipped | resumes from the last **complete** checkpoint (weights, optimizer, scheduler, RNG, step) |

- GRPO saves every 10 steps (~25 min at the measured 148 s per step); keeps steps 50/100/150 (evaluated) + the newest 2.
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

### Folder layout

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

### Data format (one JSON object per line)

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

### Checks before spending GPU time (laptop or GPU machine)

```bash
pytest -v                                   # Gates 0 and 1 + crash/resume behaviour
python scripts/check.py --lengths           # every length and batch setting against every row
python scripts/check.py --model             # model loads, LoRA avoids the vision tower (~16 GB RAM)
python scripts/audit_data.py                # per-record data audit
```

</details>

---

<p align="center"><b>Ranjan Kumar Nayak</b> · Capstone project, AiMasterclass Cohort 6.0</p>
