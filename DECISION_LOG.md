# Decision log

## Day 1 — 2026-12-12 (Sat)

1. **Gate metrics** (real data in `../dataset/combined`, run on the laptop with `pytest -v`): 7 passed, 2 failed.
   - Gate 0 disjoint BIRD splits: **pass** (0 shared databases). No duplicate ids across the four files.
   - Gate 1 CPU checks (partial-credit cap, CTE handling, 100-rollout sandbox speed): **pass**.
   - Gate 1 gold plan rate: **fail**. Full 0.15 on gold SFT traces: BIRD 42%, banking 100%, telecom 83%.
   - Gate 0 witness separation: **fail**. Eval-Custom has 78 items (spec 80); only 6 have `trap_sql`, only the 28 banking items have witness DBs.
2. **Decisions taken (code side, reversible)**
   - Plan verifier, grain definition fixed to the spec's intent: grain = aggregates of the **outermost SELECT** (DISTINCT kept,
     all must appear in the plan), else `ROW`. Before, any aggregate anywhere in the query (subquery, ORDER BY) counted.
   - Plan verifier bug fixed: `CROSS JOIN` to a CTE (one-row scalar) is no longer penalised; base-table CROSS JOIN still is.
   - Collision gap / W-EX@1 computed on the witness subset only (28 banking items); EX@1 also reported per domain.
   - Long banking prompts (~5k tokens): SFT `max_length` 6144; GRPO micro-batch 8 x 8 accumulation (same 64 completions per step);
     vLLM context 7168. TRL 1.20 does not truncate prompts.
   - Code reads the dataset in place (`paths.db_root`); the dataset folder is never written. Generated files go to `data/generated/`.
3. **Open, needs the researcher**
   - **Data fix (Gate 1):** DONE 12:55 (see update below). 1,061 / 1,061 gold records earn the full plan reward.
   - **Gate 0 witness test (APPROVED by researcher 13:02):** accept a recorded deviation instead of building 80 trap items:
     witness separation checked on the 6 items with `trap_sql`; W-EX@1 and collision gap on the 28 banking items; all
     Eval-Custom findings stay labelled exploratory. `tests/test_gates.py` changed accordingly (docstring records it).
   - Gold answers up to ~1,900 characters: the longest may exceed the 512-token completion limit (masked if truncated).
   - BIRD is 82% of the GRPO pool; custom domains get little RL weight unless upsampled.
4. **Surprises**: the plan grammar differed between the BIRD pack (column lists), telecom builder (`GROUP BY …`, `one row per …`)
   and the spec (`ROW` / aggregates). One shared rule now defines it.
5. **Commit**: — (not a git repo yet)   **GPU instance**: none rented

### Update 12:55 — data fix applied
- `dataset/combined/_build/fix_plans.py` applied (also hooked into the end of `build.py`); originals kept in
  `data/processed/../processed_before_plan_fix/`. Changed only: grain line (gold_completion + final messages turn) and 54
  eval join graphs. Re-running changes 0 rows. SHA256SUMS updated for the 8 changed files; 13/13 non-database checksums ok.
- `pytest`: **8 passed, 1 failed** — Gate 1 gold plan rate now passes; only the Gate 0 witness test fails (decision pending).
- Audit after fix: no plan, format, gold-result, schema or witness issues in any file. Informational only: 8 answers near
  the 512-token limit (~470 est.), 2 cold-cache gold timings just over 0.5 s.

### Update 13:05 — extra validation (laptop, fixed data, databases on local disk)
- Leakage: 0 eval questions and 0 eval SQL shapes seen in training; 0 SFT questions in the GRPO pool; 0 duplicate questions.
- Prompts: every gold table appears in its prompt's DDL; every BIRD `evidence` is in its prompt; 0 `LIMIT` without `ORDER BY`.
- Reward on real DBs: gold scores the maximum on 1,061/1,061 (Arm 3 1.20, Arm 2 1.05); wrong-result answers max 0.25.
  Correct SQL without a plan scores 1.00 (format and plan unpaid, execution paid) — by design.
- Reward speed: 64 answers (one GRPO step) 0.6–1.0 s; with 8 runaway joins on a 206 MB DB 4.2 s. Far below the 75 s step budget.
- Time-dependent gold (`now`): 3 items (incl. eval `arcwise_plat_arcwise_full_194`). Gold and answer run together, so kept.
- **Ambiguous gold (tie at the LIMIT cut-off, different answers possible): 2 items** — eval `arcwise_plat_arcwise_full_1002`
  (youngest driver appears in many races), GRPO `bird_platinum_plat_train_956` (two professors tie).
  **Excluded (approved 13:02)** via `EXCLUDE` in `_build/fix_plans.py`: Eval-BIRD 120 -> 119, GRPO pool 687 -> 686.
  README counts and SHA256SUMS updated.

### Update 18:41 — model and parameter check (laptop)
- `check_model.py`: Qwen3.5-4B loads as `Qwen3_5ForCausalLM` (text-only); LoRA 42.5M trainable (1.0%), no vision params.
- `check_model.py --no_model`: **12 PASS, 2 WARN, 0 FAIL.** Nothing truncated: longest SFT prompt+answer 4,726 / 6,144
  (BANKQ_0057); longest GRPO prompt 4,267 + 512 = 4,779 / 7,168; longest eval prompt incl. one-shot 4,417 + 512 / 7,168.
- WARN accepted: 1 GRPO gold answer over 512 tokens (`bird_platinum_plat_train_340`; truncated answers are masked) and
  1 Eval-BIRD gold over 512 (`arcwise_plat_arcwise_full_1482`; unwinnable for every arm equally, caps EX@1 at 118/119).
  Eval budget kept at 512 to match training.

### Update 23:00 — consolidation and single-source configuration
- Scripts 16 -> 10: run_stage.sh, backup.sh, spend_guard.sh became pipeline.sh (function / `guard` / `backup` stages);
  check_env.py + check_model.py -> check.py (--env / --lengths / --model); vote_eval.py -> evaluate.py --vote;
  cpu_smoke overlay removed (replaced by check.py --model). audit_data.py kept as a data-maintenance tool.
- Every number in one place: reward weights (base.yaml reward_weights; a test checks the library defaults match),
  ops intervals and gpu_check thresholds (base.yaml ops), smoke test and health bands (grpo_common.yaml smoke/monitor;
  KL band = guard.max_kl), rehearsal crash step (dry_run.yaml), vote arms and comparison arms (eval.yaml), minimum
  library versions (requirements.txt). Evaluated steps come from guard.keep_checkpoints; arms are the grpo_arm*.yaml files.
- Re-tested: 28 unit tests; stand-in pipeline flows (rehearsal with crash + resume, failing step + re-run, smoke from
  config, rl with health log, eval, vote, single arm, status, watch, guard, backup) all as before.

### Update 22:50 — machine workflow best practices (1-4 adopted)
1. Official vLLM Docker image as the base (PyTorch/CUDA/vLLM pre-matched); `setup` keeps an installed vLLM/torch and
   installs only the rest; pytorch/pytorch remains the fallback if SSH does not come up with the vLLM image.
2. `setup` pre-downloads the base and rehearsal models (3 retries) into HF_HOME=/workspace/.hf_cache.
3. Code in a private GitHub repo, data in a private HF dataset repo; every SFT/GRPO run records its git commit and
   whether the code had uncommitted changes; compare_arms reports both arms' commits; gpu_check.sh warns on dirty code.
4. `scripts/spend_guard.sh <hours>`: stops (not destroys) the instance after N hours, warning 30 min before.
- Rehearsal on a cheap 24 GB card (RTX 3090/4090) first, then the real run on a 48 GB card.

### Update 22:45 — machine and library checks
- `scripts/gpu_check.sh` (adapted from the agentic project's check): run first on a fresh machine, before installing.
  Free GPU memory (40 GB default), CUDA driver >= 13.0, bf16 (compute capability >= 8), leftover GPU processes (--clean
  stops ours), disk, RAM, CPU, internet (HF + PyPI), code and data present. Never moves run folders (runs resume in place).
- `scripts/check_env.py` + `pipeline.sh setup`: install, then verify PyTorch sees the GPU (real bf16 op), transformers
  and vLLM support Qwen3.5 as a text model (Qwen3_5ForCausalLM), TRL accepts every SFT/GRPO setting, W&B / hf when needed.
  Working versions frozen to requirements.lock.txt and used as constraints on any later machine.
- Order on a new machine: gpu_check.sh -> pipeline.sh setup -> pipeline.sh preflight -> dry -> base ...

### Update 22:35 — standard text-to-SQL metrics added
- Every evaluation now also reports Soft-F1 (BIRD Mini-Dev), R-VES (BIRD Mini-Dev; 5 timed runs after a warm-up,
  correct answers only; bins in configs/eval.yaml), and table/column schema-linking precision/recall vs gold.
- Optional `vote` stage: 8 samples (temperature 0.8) for Arm 1, Arm 2 and Arm 3 at step 150; maj@k and pass@k for k =
  1, 4, 8 from the same samples; vote by execution result, tie -> earliest sample. Compare step adds McNemar on maj@8.
  Chosen 8 (not 4/5): 4 and 5 come free from the same samples, pass@8 matches the filter, fewer ties, common in papers.
- Soft-F1 / R-VES definitions written from memory of the BIRD Mini-Dev code (no web access): verify before citing.
- Tests: 27 pass (6 new, hand-computed cases for every new metric).

### Update 22:20 — standard diagnostics added
- Health report now also judges entropy (collapse: WARN < 50% of start, FAIL < 30%) and mean answer length (WARN > 1.5x
  start or >= 400 tokens; FAIL >= 450 of 512). Written automatically to logs/health_<time>.log every 10 min during `rl`.
- metrics.json now has the standard BIRD breakdown by difficulty (difficulty_orig), plus by complexity and domain.
- Web search is not enabled for this account, so the survey of RL text-to-SQL metrics (Arctic-Text2SQL-R1, Databricks,
  SQL-R1, Reasoning-SQL) was answered from knowledge up to mid-2026 and must be verified before citing.

### Update 22:10 — monitoring and GPU tuning
- `scripts/watch_run.py` / `pipeline.sh watch`: mid-run health report from checkpoint metric history (every 10 steps):
  progress, s/step, ETA, stall detection, every metric vs the runbook bands, verdict; held-out scores when present.
- `rl` stage now scores each arm right after it trains (same total time): Arm 2 held-out EX@1 available at ~4 h.
- `run_stage.sh` records GPU utilization/memory every 5 s per step (`.gpu.csv`) and prints a `[gpu]` summary; Gate 3
  tuning table (keep micro-batch x accumulation = 64; decide before Arm 2; identical for both arms).
- Monitoring can never stop training (`|| true`, tolerant of half-written files) — found by testing the stage flow.

### Update 21:20 — operations: restartability, runs, rehearsal (code side, tested)
- Every run in its own timestamped folder `runs/run_<YYYYmmdd_HHMMSS>/` (rehearsals: `runs/sample_<...>_<model>/`); one
  timestamped log per step attempt; nothing is overwritten. One entry point: `scripts/pipeline.sh <stage>`, stopping at gates.
- `dry` stage = end-to-end rehearsal on sample records (Arm 0 eval -> SFT -> Arm 1 eval -> filter -> Arm 2 -> Arm 3 with a
  forced crash + resume -> eval -> comparison -> summary). Must pass before any full stage.
- GRPO resumes from the last complete checkpoint (transformers writes trainer_state.json last and has no temp folder, so
  completeness is checked); saves every 10 steps, keeps 50/100/150 + newest 2. SFT resumes per epoch / merges only.
- KL guard no longer saves the diverged state; it marks KL_STOPPED and exits 3; auto-resume refuses until a clean
  checkpoint is chosen. Filter never overwrites; Arm 1 never rebuilt silently; atomic writes everywhere.
- Ablation integrity automatic: per-arm training-file and code hashes + config diff in compare_arms.py.
- Run locked to one base model (MODEL_LOCK.txt). Preflight fails fast on missing W&B login (would hang), low disk, no GPU.
- Off-machine backup: `scripts/backup.sh` -> private HF repo every 15 min; restore documented in README.
- LoRA now also targets Qwen3.5's linear-attention layers (in_proj_qkv, in_proj_z, out_proj; 3 of every 4 layers),
  not only q/k/v/o (1 in 4). vLLM 0.35 supports Qwen3_5ForCausalLM and LoRA on these modules; the dry run confirms it.
  Fallback if vLLM rejects the adapter: remove the three names from configs/base.yaml (both arms identical either way).
- Tests: 21 pass (incl. 13 crash/resume cases). Orchestration tested with stand-in steps: crash+resume, re-run continues
  the same run, NEW_RUN=1 makes a new folder, a failing step stops the stage and a re-run continues it.

### Data fixes

Full audit and the single list of dataset changes (with drop-in code): see `DATASET_FIXES.md`.
Grain rule (final): outermost-SELECT aggregates with aliases replaced by table names, DISTINCT kept; else ROW
(`t2s.plan_verifier.canonical_grain`). Also: 7 undeclared key joins added to `join_graph` for 3 eval databases.
Code: gold SQL now gets a 10 s limit (cold-cache first runs reached 1.5 s); model SQL keeps 2 s.

## Update 13 Dec 07:00 — rehearsal on RTX 3090 passed; checkpoints go to the hub, not the laptop

- Rehearsal (Qwen3.5-0.8B, 16 records) completed in ~22 min, crash at step 4 and resume from checkpoint-4 PASS.
  Machine fixes found on the way: gpu_check reads CUDA from the driver (nvidia-smi format changed with driver 615),
  `--clean` matches `VLLM::EngineCore`, pypi check fetches one small page. The vllm/vllm-openai Vast template starts a
  vLLM server under supervisord: `supervisorctl stop vllm` and kill the leftover engine before anything else.
- Pulling the rehearsal over SSH ran at ~1.1 MB/s; 1.6 GB of it was checkpoints. Standard practice: model files go to a
  model hub, laptops get logs/metrics. New `pipeline.sh publish` uploads a run (no merged weights) to the private repo
  `ops.hub_repo` and verifies every file by size, writing `HUB_SYNCED.txt`; it runs automatically after base, filter,
  each RL arm and eval when HF_TOKEN is set (a missing token only prints a note; training never fails on it).
  `pull_results.ps1` now skips checkpoints by default and prints SAFE TO DESTROY only when the hub copy is verified and
  newer than every checkpoint (`-IncludeCheckpoints` restores the old behaviour).
- EX = 0 in the rehearsal checked: the 0.8B predictions are genuinely wrong (hallucinated columns, wrong joins) and are
  bucketed correctly; gold answers through the same scorer give 16/16 on both eval sets. Not a bug.
- The rehearsal now publishes at the same five points as the real run and ends with a hub test: the SFT adapter and the
  last RL adapter are downloaded back and compared byte for byte (PASS / CHECK line).
- W&B on again for SFT and GRPO (report_to: wandb), rehearsal included so the login and charts are tested before
  the real run. Project from base.yaml wandb_project (text2sql-RL); one W&B group per run folder, so Arm 2 and Arm 3 of a
  run sit side by side; run id = <run_id>_<job>, so a resume continues its chart and NEW_RUN starts a new one
  (t2s.modeling.wandb_env, used by train_sft and train_grpo). The filter smoke test stays off W&B.

## Update 13 Dec 07:15 — operator review before the second rehearsal

Found by reading every path as it will run, then tested end to end with stand-ins (GPU, nvidia-smi, supervisorctl,
W&B, Hugging Face) and the real `hf` 2.2.0 CLI's option parsing and exclude matching:
- publish during the rl stage would have FAILED: the background health log grows while uploading, so its size never
  matched. Checkpoints, results and data are verified strictly; logs are sent but not verified.
- publish no longer uploads sft_run/ (SFT's own resume state, dead once SFT is done; ~1 GB+ at 4B); backup skips it too.
- Fail-fast checks before every GPU stage (stage_checks): GPU memory already used (ops.gpu_busy_gb; Vast's vLLM
  template restarts its server after any instance restart, e.g. after the spend guard stops it), W&B on without a
  key (training would wait for input forever in tmux), HF token that is read-only (publishing would fail hours in).
- New `pipeline.sh clean [--samples]`: stops Vast's vLLM service and leftover GPU processes, removes /tmp pull
  archives, optionally deletes rehearsal runs; refuses while a training/eval step runs; never touches full runs.
- train_sft: a merge-only re-run (adapter restored from the hub) no longer overwrites resolved_config.json, which
  holds the original git commit and data hash of Arm 1.
- Gate 3 minimum (150 in-window prompts) moved from filter_pool.py to configs/filter.yaml min_in_window.
- pull_results.ps1 deletes its /tmp archive on the GPU machine after download; its hub check ignores sft_run/smoke.
- Each publish writes logs/publish_<time>.log and reports "upload + check N s": the rehearsal measures this host's
  upload speed, which decides how long each publish pauses the real run.

## Update 13 Dec 07:30 — independent review (LLM as judge): GO, 0 blockers, real-run readiness 8/10

A separate reviewer with no access to this work's history read every file, ran the tests and the dry stage with
stand-ins, and checked the hf 2.2.0 CLI. No blockers. Six should-fix items, all fixed and re-tested:
- S1 (could corrupt the ablation silently): the integrity check compared only the FIRST launch of each arm, so a
  `git pull` or a changed setting between a crash and its resume went unnoticed. Every launch now records its config;
  the check requires identical code and settings (bar the allowed per-arm keys) across all launches of both arms.
- S2: `clean` only stops GPU processes that are python/vllm (nvidia-smi may list host PIDs in a container).
- S3: filter skips only when both the filtered pool and summary.json exist (summary is written last).
- S4: last hardcoded numbers moved to configs: watch_run flat/stall rules (monitor.flat_after_frac,
  stall_checkpoints, stall_grace_s, grpo.save_steps), sql.gold_timeout_s, guard.max_loss_minutes,
  ops.gpu_check max_util_pct/min_ram_gb/min_cpus, ops.gpu_busy_pct, ops.download_retries.
- S5: the W&B key check applies only to training stages (dry, base, rl, arm*); the HF token check only to
  publishing stages (dry, base, filter, rl, eval).
- S6: `pipeline.sh publish` prints PUBLISH FAILED and exits 1 on an upload error.
Left for the rehearsal (cannot be checked without a GPU): vLLM LoRA on Qwen3.5 linear-attention modules, TRL passing
log_metric to reward functions (r_format/r_plan/r_exec in the health report), clean Qwen3.5 weight loading.

## Update 13 Dec 07:45 — Gate 5 audit helper

- `compare_arms.py --audit <run folder>` samples `audit.n` (30) disagreements (exactly one of Arm 2 / Arm 3 right at
  the last step), round-robin over split x difficulty with the fixed seed, into results/audit_pairs.csv (question,
  evidence, gold SQL, both SQLs, both plans, result buckets, which arm was right, empty error_category). `--tally <csv>`
  counts the labels per split and winning arm into audit_tally.md and flags empty or unknown labels. Settings in
  configs/eval.yaml `audit`. Added as a mode of compare_arms.py (no new script). Tested on the rehearsal's predictions
  with simulated correctness (the real rehearsal has no disagreements: every arm scored 0).
- Considered and skipped: an automatic gate log. W&B plus results/summary.md, comparison.json and
  results/filter/summary.json already hold every gate number; DECISION_LOG.md stays the lab notebook.

## Update 13 Dec 09:20 — fast kernels for Qwen3.5 before GRPO

- The real SFT log on the A6000 warned that `flash-linear-attention` and `causal_conv1d` are not installed, so
  transformers runs Qwen3.5's linear-attention layers (Gated DeltaNet) with the slow reference PyTorch code:
  same results, much slower. Affects transformers forward/backward only (SFT, smoke test, GRPO training steps);
  vLLM generation and all evals use vLLM's own kernels. SFT (22 steps) was left to finish on the slow path.
- Decision: install flash-linear-attention (Triton, no compile) at Gate 2, before `filter`, so the smoke test and
  BOTH RL arms run on the same fast kernels (the ablation stays identical across arms). causal-conv1d is optional
  (needs a compile for this torch; skipped if it does not build within 15 min). Installed with the version lock as
  constraint so torch/transformers cannot move.
- requirements.txt now lists flash-linear-attention (setup installs it on future machines); check.py warns
  (fast Qwen3.5 kernels) if it is missing; setup's version freeze includes it.
- W&B login check accepts the new CoreWeave host (api.forge.coreweave.com) in ~/.netrc, not only api.wandb.ai.

## Update 13 Dec 11:50 — Gate 2 and Gate 3 passed; option B for RL

- Gate 2 (Qwen3.5-4B): EX Arm 0 -> Arm 1: Eval-BIRD 27.7 -> 37.0 (33 -> 44 of 119; McNemar p=0.027), Eval-Custom
  21.8 -> 42.3 (17 -> 33 of 78; p=0.0004); W-EX 21.4 -> 67.9; faithfulness 43 -> 80 (BIRD); format_ok ~99%,
  truncated ~1%. Banking 25 -> 68 vs telecom 20 -> 28 (30 SFT examples each). Schema hallucination not reduced
  (BIRD 21 -> 22, Custom 7 -> 12): the main remaining error type. SFT: 29 min, loss 0.20, 80 s/step on slow kernels.
- Installed flash-linear-attention 0.6.1 before `filter` (causal-conv1d skipped, optional).
- Gate 3: pool 686 -> in-window 391 (+40 zero-signal) = 431 training prompts; histogram 0/8: 260, 8/8: 35.
  Smoke (25 steps, Arm 3 settings): 148 s/step, GPU 90%, peak 47.0/48.0 GB with recurring OOM-retry warnings,
  reward 0.63 -> 0.81, r_format 0.05, KL 0.019, entropy 0.127 -> 0.078 (watch).
- Decision B, made before any RL results: keep 8 prompts x 8 rollouts per step (DEVIATION from the pre-registered
  "6 prompts if > 75 s" fallback: credit and time allow ~12.5 h, and more rollouts per step better serve the
  pass-rate goal); memory fix per_device 4 x accumulation 16 (same 64 completions, same GRPO maths, half the peak
  memory per micro-batch). Monitoring limits matched to reality: step_seconds_limit 75 -> 160,
  max_loss_minutes 15 -> 30. Both arms identical. vLLM sleep mode kept in reserve if memory stays near 98%.
- Added the 95% CI of the Arm 3 - Arm 2 difference that the pre-registered results table asks for: Agresti-Min
  adjusted Wald interval for paired proportions (good coverage with few discordant items), reported with McNemar
  per split, per step and for maj@k (t2s.metrics.mcnemar ci95_pp; printed by compare_arms.py). To be pulled on the
  GPU machine at Gate 4, after `rl` and before `eval`.
- Secondary comparison added: each RL arm vs Arm 1 (SFT) at every evaluated step and split, McNemar + 95% CI
  (compare.reference: arm1 in eval.yaml; compare_arms.py "vs arm1" lines and comparison.json vs_arm1). Primary
  pre-registered test stays Arm 3 vs Arm 2.
