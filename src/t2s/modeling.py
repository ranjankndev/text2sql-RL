"""Model, tokenizer and LoRA helpers shared by SFT and GRPO."""
from __future__ import annotations

import os
import re
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback

from .checkpoints import atomic_write_text, prune


def wandb_env(cfg: dict, job: str) -> None:
    """W&B naming from the config: project wandb_project, one group per run folder (arms side by side), and an id
    unique per run folder + job, so a NEW_RUN never appends to an older chart while a resume continues the same one."""
    rid = re.sub(r"[^A-Za-z0-9_-]", "-", f"{cfg['run_id']}_{job}")
    for k, v in {"WANDB_PROJECT": cfg["wandb_project"], "WANDB_RUN_GROUP": str(cfg["run_id"]),
                 "WANDB_RUN_ID": rid, "WANDB_NAME": rid, "WANDB_RESUME": "allow"}.items():
        os.environ.setdefault(k, v)


def load_tokenizer(path: str):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path: str, dtype: str):
    return AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype))


def lora_config(cfg: dict) -> LoraConfig:
    return LoraConfig(**cfg["lora"])


def assert_no_vision_trainable(model) -> None:
    """Gate 2: LoRA must touch the language model only."""
    bad = [n for n, p in model.named_parameters() if p.requires_grad and ("vision" in n or "visual" in n)]
    assert not bad, f"Vision-tower parameters are trainable: {bad[:3]}"


class KLGuard(TrainerCallback):
    """Stop if KL stays above the limit for two logs in a row. Does NOT save the diverged state: it writes
    <run_dir>/KL_STOPPED, and train_grpo.py refuses to auto-resume until a clean checkpoint is chosen."""

    def __init__(self, max_kl: float, run_dir):
        self.max_kl, self.run_dir, self.hits, self.triggered = max_kl, Path(run_dir), 0, None

    def on_log(self, args, state, control, logs=None, **kw):
        kl = (logs or {}).get("kl")
        if kl is None:
            return
        self.hits = self.hits + 1 if kl > self.max_kl else 0
        if self.hits >= 2:
            self.triggered = state.global_step
            msg = f"KL guard: kl={kl:.3f} > {self.max_kl} twice, stopped at step {state.global_step}"
            print(f"[KLGuard] {msg}")
            atomic_write_text(self.run_dir / "KL_STOPPED", msg + "\n")
            control.should_save = False
            control.should_training_stop = True


class PruneCheckpoints(TrainerCallback):
    """Save often but keep disk bounded: keep the evaluation steps plus the newest `keep_last` checkpoints."""

    def __init__(self, run_dir, keep_steps, keep_last: int = 2):
        self.run_dir, self.keep_steps, self.keep_last = run_dir, list(keep_steps), keep_last

    def on_save(self, args, state, control, **kw):
        prune(self.run_dir, self.keep_steps, self.keep_last)


class CrashAt(TrainerCallback):
    """Dry run only: hard-kill the process right after the checkpoint at `step` is saved, to prove resume works."""

    def __init__(self, step: int):
        self.step = step

    def on_save(self, args, state, control, **kw):
        if state.global_step == self.step:
            print(f"[CrashAt] simulated crash after saving step {self.step}", flush=True)
            os._exit(17)
