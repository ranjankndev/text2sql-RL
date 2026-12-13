"""All pre-run checks in one place. Prints PASS / WARN / FAIL per check; exits 1 if anything FAILs.

    python scripts/check.py                 # --env --lengths (what preflight runs)
    python scripts/check.py --env           # libraries work for this model and these settings (seconds, after setup)
    python scripts/check.py --lengths       # every length/batch setting against every row (CPU, tokenizer only)
    python scripts/check.py --model         # load the model, LoRA avoids the vision tower (~16 GB RAM, CPU is fine)
    add -o <overlay> / --set key=value as for every script
"""
import argparse
import importlib
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t2s.config import load_config  # noqa: E402

RESULTS = []


def check(name, fn, warn_only=False):
    """fn returns a detail string (PASS) or (ok, detail); an exception is a FAIL with its message."""
    try:
        out = fn()
        ok, detail = out if isinstance(out, tuple) else (True, out)
    except Exception as e:  # noqa: BLE001 - report every problem, do not stop at the first
        ok, detail = False, f"{type(e).__name__}: {e}"
    status = "PASS" if ok else ("WARN" if warn_only else "FAIL")
    RESULTS.append(status)
    print(f"[{status}] {name}: {detail}")


def minimum_versions() -> dict:
    """Minimums come from requirements.txt (single source), e.g. 'trl>=1.20'."""
    mins = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.-]+)\s*>=\s*([0-9][0-9.]*)", line)
        if m:
            mins[m.group(1).lower()] = m.group(2)
    return mins


def version_of(pkg: str, mins: dict) -> str:
    v = getattr(importlib.import_module(pkg), "__version__", "?")
    if pkg in mins:
        from packaging.version import Version
        if Version(v.split("+")[0]) < Version(mins[pkg]):
            raise RuntimeError(f"{v} is older than the minimum {mins[pkg]} in requirements.txt")
    return v


def env_checks(c: dict) -> None:
    mins, base = minimum_versions(), c["sft"]["model"]["base"]
    check("python", lambda: (sys.version_info >= (3, 10), sys.version.split()[0]))

    def torch_cuda():
        import torch
        version_of("torch", mins)
        if not torch.cuda.is_available():
            raise RuntimeError(f"torch {torch.__version__} sees no GPU (CUDA build {torch.version.cuda})")
        a = torch.ones(256, 256, device="cuda", dtype=torch.bfloat16)
        assert abs((a @ a).float().mean().item() - 256) < 1, "bf16 matmul gave a wrong result"
        return f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}, bf16 OK"
    check("PyTorch + CUDA", torch_cuda)

    def transformers_arch():
        v = version_of("transformers", mins)
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as M
        mt = "qwen3_5" if "Qwen3.5" in base else ("qwen3" if "Qwen3" in base else None)
        if mt and mt not in M:
            raise RuntimeError(f"transformers {v} cannot load {base} as a causal LM: upgrade")
        return f"transformers {v}; {base} -> {M.get(mt, '?')}"
    check("transformers knows the model", transformers_arch)

    def vllm_arch():
        v = version_of("vllm", mins)
        from vllm import ModelRegistry
        need = ["Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration"] if "Qwen3.5" in base else ["Qwen3ForCausalLM"]
        missing = [x for x in need if x not in set(ModelRegistry.get_supported_archs())]
        if missing:
            raise RuntimeError(f"vllm {v} lacks {missing}: use another vllm version")
        return f"vllm {v}; supports {', '.join(need)}"
    check("vLLM knows the model", vllm_arch)

    def trl_configs():
        v = version_of("trl", mins)
        from trl import GRPOConfig, SFTConfig
        with tempfile.TemporaryDirectory() as d:
            SFTConfig(output_dir=d, **{**c["sft"]["sft"], "report_to": "none"})
            GRPOConfig(output_dir=d, **{**c["grpo"]["grpo"], "report_to": "none"})
        return f"trl {v}; SFTConfig and GRPOConfig accept every setting in the configs"
    check("TRL accepts our settings", trl_configs)

    def peft_lora():
        v = version_of("peft", mins)
        from peft import LoraConfig
        LoraConfig(**c["sft"]["lora"])
        return f"peft {v}; LoraConfig OK"
    check("peft", peft_lora)
    for pkg in ("datasets", "sqlglot", "yaml", "accelerate"):
        check(pkg, lambda p=pkg: f"{p} {version_of(p, mins)}")

    def fast_kernels():   # without them transformers runs Qwen3.5's linear attention in slow reference PyTorch
        found = {}
        for mod in ("fla", "causal_conv1d"):
            try:
                found[mod] = getattr(importlib.import_module(mod), "__version__", "?")
            except ImportError:
                pass
        if "fla" not in found:
            return False, "flash-linear-attention missing: GRPO/SFT steps much slower (pip install flash-linear-attention -c requirements.lock.txt)"
        return True, ", ".join(f"{k} {v}" for k, v in found.items()) + ("" if "causal_conv1d" in found else " (causal-conv1d optional, not installed)")
    check("fast Qwen3.5 kernels", fast_kernels, warn_only=True)
    if "wandb" in (c["grpo"]["grpo"].get("report_to"), c["sft"]["sft"].get("report_to")):
        def wandb_login():
            version_of("wandb", mins)
            netrc = Path.home() / ".netrc"
            ok = bool(os.environ.get("WANDB_API_KEY")) or (netrc.exists() and any(h in netrc.read_text(errors="ignore")
                                                                                  for h in ("wandb", "coreweave")))
            return ok, "logged in" if ok else 'no W&B login (training would hang): export WANDB_API_KEY=... or SETS="grpo.report_to=none sft.report_to=none"'
        check("W&B", wandb_login)
    if os.environ.get("HUB_REPO"):
        check("hf CLI for backups", lambda: (bool(shutil.which("hf")), shutil.which("hf") or "hf not found: pip install -U huggingface_hub"))


def length_checks(c: dict) -> None:
    from t2s.data import load_split, render_prompt
    from t2s.modeling import load_tokenizer
    sft, grpo, ev, guard = c["sft"]["sft"], c["grpo"]["grpo"], c["eval"]["eval"], c["grpo"]["guard"]
    tok = load_tokenizer(c["sft"]["model"]["base"])
    n = lambda s: len(tok(s, add_special_tokens=False).input_ids)  # noqa: E731

    def lengths(cfg, split, one_shot=False):
        return [(r["id"], n(render_prompt(r, tok, cfg, one_shot)), n(r["gold_completion"]) + 1) for r in load_split(cfg, split)]

    check("pad token differs from EOS", lambda: (tok.pad_token_id != tok.eos_token_id,
          f"pad {tok.pad_token!r}, eos {tok.eos_token!r} (harmless for TRL SFT, which masks padding by position)"), warn_only=True)
    sample = render_prompt(load_split(c["sft"], c["sft"]["data"]["train_file"], 1)[0], tok, c["sft"])
    check("thinking off", lambda: ("<think>" not in sample or sample.rstrip().endswith("</think>"), "prompt ends with an empty think block"))
    L = lengths(c["sft"], c["sft"]["data"]["train_file"])
    w = max(L, key=lambda x: x[1] + x[2])
    check("SFT prompt+answer <= max_length", lambda: (w[1] + w[2] <= sft["max_length"], f"longest {w[1] + w[2]} ({w[0]}) vs {sft['max_length']}"))
    G = lengths(c["grpo"], c["filter"]["filter"]["input_file"])   # the pool the filtered file is drawn from
    mp, budget, ctx = max(x[1] for x in G), grpo["max_completion_length"], grpo["vllm_max_model_length"]
    check("GRPO prompt+completion <= vLLM context", lambda: (mp + budget <= ctx, f"{mp} + {budget} = {mp + budget} vs {ctx}"))
    over = [x[0] for x in G if x[2] > budget]
    check("GRPO gold answers fit the completion budget", lambda: (not over, f"{len(over)} of {len(G)} exceed {budget} {over[:4]}"), warn_only=True)
    for split in ev["splits"]:
        E = lengths(c["eval"], split) + lengths(c["eval"], split, one_shot=True)
        mp = max(x[1] for x in E)
        check(f"eval {split}: prompt+max_tokens <= max_model_len", lambda: (mp + ev["max_tokens"] <= ev["max_model_len"],
              f"{mp} (incl. one-shot) + {ev['max_tokens']} vs {ev['max_model_len']}"))
        over = sorted({x[0] for x in E if x[2] > ev["max_tokens"]})
        check(f"eval {split}: gold answers fit max_tokens", lambda: (not over, f"{len(over)} exceed {ev['max_tokens']} {over[:4]}"), warn_only=True)
    g = grpo["per_device_train_batch_size"] * grpo["gradient_accumulation_steps"]
    check("GRPO completions per step divisible by num_generations", lambda: (g % grpo["num_generations"] == 0,
          f"{g} = {g // grpo['num_generations']} prompts x {grpo['num_generations']}"))
    check("GRPO samples", lambda: (grpo["temperature"] > 0 and grpo["num_generations"] >= 2, f"temperature {grpo['temperature']}"))
    keep, every = guard["keep_checkpoints"], grpo["save_steps"]
    check("evaluated checkpoints are saved and kept", lambda: (all(k % every == 0 and k <= grpo["max_steps"] for k in keep)
          and grpo["max_steps"] in keep, f"save every {every}, keep {keep} + newest {guard['keep_last']}"))
    lim = c["grpo"]["monitor"]["step_seconds_limit"]
    loss = guard["max_loss_minutes"]
    check(f"crash loses at most ~{loss} min", lambda: (every * lim <= loss * 60, f"{every} steps x {lim} s"))
    check("LoRA rank <= eval max_lora_rank", lambda: (c["grpo"]["lora"]["r"] <= ev["max_lora_rank"], f"r={c['grpo']['lora']['r']}"))
    check("SFT loss on answers only", lambda: (sft.get("completion_only_loss") is True, "completion_only_loss"))
    check("filter keeps a zero-signal slice", lambda: (c["filter"]["filter"]["zero_slice"] > 0, f"zero_slice={c['filter']['filter']['zero_slice']}"))


def model_check(c: dict) -> None:
    def load():
        from peft import get_peft_model
        from t2s.modeling import assert_no_vision_trainable, load_model, lora_config
        model = load_model(c["sft"]["model"]["base"], c["sft"]["model"]["dtype"])
        peft = get_peft_model(model, lora_config(c["sft"]))
        assert_no_vision_trainable(peft)
        trainable = sum(p.numel() for p in peft.parameters() if p.requires_grad)
        return f"{type(model).__name__}; {trainable / 1e6:.1f}M trainable LoRA parameters, none in the vision tower"
    check("model loads, LoRA avoids vision", load)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("--env", "--lengths", "--model"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("-o", "--overlay", action="append", default=[])
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    if not (a.env or a.lengths or a.model):
        a.env = a.lengths = True
    os.chdir(ROOT)
    c = {k: load_config(f"configs/{f}.yaml", a.overlay, a.set)
         for k, f in [("sft", "sft"), ("grpo", "grpo_arm3"), ("eval", "eval"), ("filter", "filter")]}
    for on, fn in ((a.env, env_checks), (a.lengths, length_checks), (a.model, model_check)):
        if on:
            fn(c)
    fails, warns = RESULTS.count("FAIL"), RESULTS.count("WARN")
    print(f"\n{len(RESULTS) - fails - warns} PASS, {warns} WARN, {fails} FAIL")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
