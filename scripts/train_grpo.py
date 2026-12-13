"""Stage 2 (Arm 2 or Arm 3): GRPO from merged Arm 1 with a fresh LoRA adapter. Safe to re-run after any crash:

    python scripts/train_grpo.py -c configs/grpo_arm2.yaml     # execution-only reward
    python scripts/train_grpo.py -c configs/grpo_arm3.yaml     # plan + execution reward

- finished (final/ exists): skipped.  Crashed: resumes from the last COMPLETE checkpoint (weights, optimizer,
  scheduler, RNG, step). Saves every grpo.save_steps; keeps guard.keep_checkpoints + the newest guard.keep_last.
- KL guard stopped it: refuses to auto-resume. Pick a clean checkpoint: --set resume=<run_dir>/checkpoint-N
  (later checkpoints are moved to discarded/).  --set resume=none starts over; --force moves the old run aside.
- The training file must not change during a run (checked by hash); both arms record data and code hashes.
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from datasets import Dataset  # noqa: E402
from transformers import set_seed  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from t2s.checkpoints import (atomic_write_text, choose_start, finalize_dir, fresh_tmp_dir, git_state,  # noqa: E402
                             move_run_aside, sha256_files)
from t2s.config import cli  # noqa: E402
from t2s.data import load_split, render_prompt, split_path  # noqa: E402
from t2s.modeling import (CrashAt, KLGuard, PruneCheckpoints, assert_no_vision_trainable, load_model,  # noqa: E402
                          load_tokenizer, lora_config)
from t2s.rewards import make_reward_fn  # noqa: E402
from t2s.sql_exec import SingleDBSQLiteBackend  # noqa: E402


def _as_str(v) -> str:
    return v if isinstance(v, str) else json.dumps(v)


def record_run(cfg: dict, out: Path, train_file: Path, ckpt) -> None:
    """Hashes of data and code. Data must not change within a run; compare_arms.py checks both arms match."""
    code = sorted((ROOT / "src" / "t2s").glob("*.py")) + [Path(__file__)]
    now = {"train_file": str(train_file), "train_file_sha256": sha256_files([train_file]), "code_sha256": sha256_files(code),
           "git": git_state(ROOT)}
    f = out / "resolved_config.json"
    if f.exists():
        old = json.loads(f.read_text())
        if old["train_file_sha256"] != now["train_file_sha256"]:
            raise SystemExit(f"Training file changed since this run started ({train_file}). Restore it, or start over "
                             f"with --force.")
        if old["code_sha256"] != now["code_sha256"]:
            print("[warn] code changed since this run started; recorded in resolved_config.json", flush=True)
        now["launches"] = old.get("launches", []) + [{"resumed_from": str(ckpt) if ckpt else None,
                                                      "code_sha256": now["code_sha256"], "git": now["git"]}]
        now["code_sha256"], now["git"] = old["code_sha256"], old.get("git")
    else:
        now["launches"] = [{"resumed_from": None, "code_sha256": now["code_sha256"], "git": now["git"]}]
    atomic_write_text(f, json.dumps({**now, "config": cfg}, indent=2))


def main():
    cfg, args = cli(__doc__, "configs/grpo_arm3.yaml", lock_model=True)
    out = Path(cfg["paths"]["checkpoints"]) / cfg["run_name"]
    if args.force:
        move_run_aside(out)
    elif (out / "final").exists():
        print(f"{out / 'final'} exists: {cfg['run_name']} already finished. Skipping (use --force to retrain).")
        return
    out.mkdir(parents=True, exist_ok=True)
    ckpt = choose_start(out, cfg.get("resume", "auto"))
    train_file = split_path(cfg, cfg["data"]["train_file"])
    record_run(cfg, out, train_file, ckpt)
    print(f"GRPO {cfg['run_name']}: include_plan={cfg['reward']['include_plan']}, "
          f"{'resuming from ' + ckpt.name if ckpt else 'fresh start'}", flush=True)

    set_seed(cfg["seed"])
    init = cfg["model"]["init"]
    tok = load_tokenizer(init)
    rows = load_split(cfg, cfg["data"]["train_file"], cfg["data"]["limit"])
    if not rows:
        raise SystemExit(f"{train_file} has no rows: check results/filter/summary.json.")
    ds = Dataset.from_list([
        {"prompt": render_prompt(r, tok, cfg), "db_path": r["db_path"], "gold_sql": r["gold_sql"],
         # JSON strings: a Dataset would otherwise merge every DB's tables into every row
         "ddl_schema": _as_str(r["ddl_schema"]), "join_graph": _as_str(r.get("join_graph", []))}
        for r in rows
    ])

    g, guard_cfg = cfg["grpo"], cfg["guard"]
    # unique per run folder, so a NEW_RUN=1 run never appends to an older run's chart; a resume continues the same W&B run
    os.environ.setdefault("WANDB_RUN_ID", re.sub(r"[^A-Za-z0-9_.-]", "-", f"{cfg['run_id']}_{cfg['run_name']}"))
    os.environ.setdefault("WANDB_RESUME", "allow")
    guard = KLGuard(guard_cfg["max_kl"], out)
    callbacks = [guard, PruneCheckpoints(out, guard_cfg["keep_checkpoints"], guard_cfg["keep_last"])]
    if guard_cfg.get("debug_crash_at_step"):
        callbacks.append(CrashAt(guard_cfg["debug_crash_at_step"]))

    trainer = GRPOTrainer(
        model=load_model(init, cfg["model"]["dtype"]),
        reward_funcs=make_reward_fn(SingleDBSQLiteBackend(**cfg["sql"]), cfg["reward"]["include_plan"],
                                    g["num_generations"], cfg["reward_weights"]),
        args=GRPOConfig(output_dir=str(out), seed=cfg["seed"], run_name=cfg["run_name"], **g),
        train_dataset=ds,
        processing_class=tok,
        peft_config=lora_config(cfg),
        callbacks=callbacks,
    )
    assert_no_vision_trainable(trainer.model)
    trainer.train(resume_from_checkpoint=str(ckpt) if ckpt else None)
    if guard.triggered is not None:
        sys.exit(3)   # marks the step FAILED, so pipeline.sh stops here
    tmp = fresh_tmp_dir(out / "final")
    trainer.save_model(str(tmp))
    finalize_dir(tmp, out / "final")
    print(f"{cfg['run_name']} finished: {out / 'final'}")


if __name__ == "__main__":
    main()
