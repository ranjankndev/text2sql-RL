"""Evaluation logic shared by scripts/evaluate.py and scripts/filter_pool.py."""
from __future__ import annotations

from pathlib import Path

from .data import render_prompt
from .generation import generate
from .metrics import score_item


def resolve_target(cfg: dict, name: str) -> dict:
    """'arm2_s50' -> arm2's model plus the LoRA adapter saved at step 50; 'arm1' -> merged Arm 1."""
    arm, _, step = name.partition("_s")
    t = dict(cfg["targets"][arm])
    adapter_dir = t.pop("adapter_dir", None)
    t["adapter"] = str(Path(adapter_dir) / f"checkpoint-{step}") if step else None
    t.setdefault("one_shot", False)
    return t


def predict(cfg: dict, target: dict, rows: list[dict], backend, r_ves: dict | None = None) -> list[dict]:
    """Generate for all rows with one model load, then score every sample (R-VES timing only if r_ves is given)."""
    from transformers import AutoTokenizer  # lazy: CPU-only scripts and tests do not need it

    tok = AutoTokenizer.from_pretrained(target["model"])
    prompts = [render_prompt(r, tok, cfg, target["one_shot"]) for r in rows]
    outs = generate(prompts, target["model"], target["adapter"], cfg["eval"], cfg["model"]["dtype"], cfg["seed"])
    return [{**score_item(row, c["text"], backend, r_ves, cfg.get("reward_weights")), "split": row.get("_split"), "sample": k,
             "truncated": c["truncated"], "completion": c["text"]}
            for row, cands in zip(rows, outs) for k, c in enumerate(cands)]
