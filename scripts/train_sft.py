"""Stage 1 (Arm 1): LoRA SFT on verified traces, then merge the adapter into the base weights. Safe to re-run:

    python scripts/train_sft.py -c configs/sft.yaml

- merged/ exists: skipped (Arm 1 must never change once RL has started from it; --force redoes it, old run kept).
- adapter/ exists but merged/ does not (crash during the merge): merges only, no retraining.
- crashed during training: resumes from the last complete epoch checkpoint in sft_run/.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from datasets import Dataset  # noqa: E402
from transformers import set_seed  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

from t2s.checkpoints import (atomic_write_text, finalize_dir, fresh_tmp_dir, git_state,  # noqa: E402
                             last_complete_checkpoint, move_run_aside, sha256_files)
from t2s.config import cli  # noqa: E402
from t2s.data import load_split, render_prompt, split_path  # noqa: E402
from t2s.modeling import assert_no_vision_trainable, load_model, load_tokenizer, lora_config, wandb_env  # noqa: E402


def train_adapter(cfg: dict, out: Path, tok):
    rows = load_split(cfg, cfg["data"]["train_file"], cfg["data"]["limit"])
    eos = tok.eos_token
    ds = Dataset.from_list([
        {"prompt": render_prompt(r, tok, cfg),
         "completion": r["gold_completion"] if r["gold_completion"].endswith(eos) else r["gold_completion"] + eos}
        for r in rows
    ])
    if len(ds) == 0:
        raise SystemExit(f"{cfg['data']['train_file']} has no rows.")
    print(f"SFT on {len(ds)} rows. First prompt:\n{ds[0]['prompt']}", flush=True)
    run_dir = out / "sft_run"
    ckpt = last_complete_checkpoint(run_dir)
    wandb_env(cfg, cfg["run_name"])
    trainer = SFTTrainer(
        model=load_model(cfg["model"]["base"], cfg["model"]["dtype"]),
        args=SFTConfig(output_dir=str(run_dir), seed=cfg["seed"], run_name=cfg["run_name"], **cfg["sft"]),
        train_dataset=ds,
        processing_class=tok,
        peft_config=lora_config(cfg),
    )
    assert_no_vision_trainable(trainer.model)
    ids = trainer.train_dataset[0]["input_ids"]   # the model must learn to stop with exactly one EOS
    assert ids[-1] == tok.eos_token_id and ids[-2] != tok.eos_token_id, \
        f"first SFT row should end with exactly one {eos!r}: {tok.convert_ids_to_tokens(ids[-6:])}"
    if ckpt:
        print(f"[resume] SFT from {ckpt.name}", flush=True)
    trainer.train(resume_from_checkpoint=str(ckpt) if ckpt else None)
    tmp = fresh_tmp_dir(out / "adapter")
    trainer.save_model(str(tmp))
    finalize_dir(tmp, out / "adapter")
    return trainer.model


def main():
    cfg, args = cli(__doc__, "configs/sft.yaml", lock_model=True)
    set_seed(cfg["seed"])
    out = Path(cfg["paths"]["checkpoints"]) / cfg["run_name"]
    if args.force:
        move_run_aside(out)
    elif (out / "merged" / "config.json").exists():
        print(f"{out / 'merged'} exists: Arm 1 already built. Skipping (use --force to rebuild).")
        return
    out.mkdir(parents=True, exist_ok=True)
    train_file = split_path(cfg, cfg["data"]["train_file"])
    tok = load_tokenizer(cfg["model"]["base"])

    if (out / "adapter" / "adapter_config.json").exists():   # e.g. restored from the hub: keep its original record
        from peft import PeftModel
        print("Adapter already trained; merging only.", flush=True)
        model = PeftModel.from_pretrained(load_model(cfg["model"]["base"], cfg["model"]["dtype"]), str(out / "adapter"))
    else:
        atomic_write_text(out / "resolved_config.json", json.dumps(
            {"train_file": str(train_file), "train_file_sha256": sha256_files([train_file]), "git": git_state(ROOT),
             "config": cfg}, indent=2))
        model = train_adapter(cfg, out, tok)

    # Merge so Arm 1 is a plain model: both RL arms start from it and use it as the KL reference.
    tmp = fresh_tmp_dir(out / "merged")
    model.merge_and_unload().save_pretrained(str(tmp))
    tok.save_pretrained(str(tmp))
    finalize_dir(tmp, out / "merged")
    print(f"Arm 1 saved to {out / 'merged'}")


if __name__ == "__main__":
    main()
