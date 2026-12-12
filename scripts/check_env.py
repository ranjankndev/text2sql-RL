"""Step 2 on the GPU machine, after installing: do the installed libraries work for THIS project? Seconds, no model
download. Exit 0 = OK, 1 = fix before running anything (most fixes: a different version in requirements.txt).

    python scripts/check_env.py
    python scripts/check_env.py --set model.base=Qwen/Qwen3-4B
Checks: Python, PyTorch + a real CUDA op in bf16, transformers/vLLM support for the model's architecture, TRL accepts
our exact SFT/GRPO settings (a renamed option fails here, not after the model has loaded), the other libraries, and the
tools the chosen options need (W&B login, hf CLI).
"""
import argparse
import importlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

RESULTS = []
MIN = {"trl": "1.20", "transformers": "5.0", "peft": "0.10", "vllm": "0.10", "torch": "2.4"}


def check(name, fn, warn_only=False):
    try:
        detail = fn()
        RESULTS.append("PASS")
        print(f"[PASS] {name}: {detail}")
    except Exception as e:  # noqa: BLE001 - report every problem, do not stop at the first
        RESULTS.append("WARN" if warn_only else "FAIL")
        print(f"[{'WARN' if warn_only else 'FAIL'}] {name}: {type(e).__name__}: {e}")


def version_of(pkg):
    mod = importlib.import_module(pkg)
    v = getattr(mod, "__version__", "?")
    if pkg in MIN:
        from packaging.version import Version
        if Version(v.split("+")[0]) < Version(MIN[pkg]):
            raise RuntimeError(f"{v} is older than the minimum {MIN[pkg]}")
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    from t2s.config import load_config
    sft = load_config("configs/sft.yaml", [], a.set)
    grpo = load_config("configs/grpo_arm3.yaml", [], a.set)
    base = sft["model"]["base"]

    def python():
        if sys.version_info < (3, 10):
            raise RuntimeError(f"{sys.version.split()[0]} is older than 3.10")
        return sys.version.split()[0]
    check("python", python)

    def torch_cuda():
        import torch
        version_of("torch")
        if not torch.cuda.is_available():
            raise RuntimeError(f"torch {torch.__version__} sees no GPU (CUDA build {torch.version.cuda}): driver too old "
                               f"for this wheel, or a CPU-only torch was installed")
        x = (torch.ones(256, 256, device="cuda", dtype=torch.bfloat16) @ torch.ones(256, 256, device="cuda",
                                                                                     dtype=torch.bfloat16)).float().mean()
        assert abs(x.item() - 256) < 1, "bf16 matmul gave a wrong result"
        return (f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}, "
                f"bf16 matmul OK, {torch.cuda.mem_get_info()[0] / 2**30:.0f} GB free")
    check("PyTorch + CUDA", torch_cuda)

    def transformers_arch():
        v = version_of("transformers")
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as M
        mt = "qwen3_5" if "Qwen3.5" in base else ("qwen3" if "Qwen3" in base else None)
        if mt and mt not in M:
            raise RuntimeError(f"transformers {v} cannot load {base} as a causal LM (no '{mt}' entry): upgrade")
        return f"transformers {v}; {base} -> {M.get(mt, '?')}"
    check("transformers knows the model", transformers_arch)

    def vllm_arch():
        v = version_of("vllm")
        from vllm import ModelRegistry
        archs = set(ModelRegistry.get_supported_archs())
        need = ["Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration"] if "Qwen3.5" in base else ["Qwen3ForCausalLM"]
        missing = [x for x in need if x not in archs]
        if missing:
            raise RuntimeError(f"vllm {v} lacks {missing} (Arm 1+ are saved as {need[0]}): use another vllm version")
        return f"vllm {v}; supports {', '.join(need)}"
    check("vLLM knows the model", vllm_arch)

    def trl_accepts_configs():
        v = version_of("trl")
        from trl import GRPOConfig, SFTConfig
        with tempfile.TemporaryDirectory() as d:
            SFTConfig(output_dir=d, **{**sft["sft"], "report_to": "none"})
            GRPOConfig(output_dir=d, **{**grpo["grpo"], "report_to": "none"})
        return f"trl {v}; SFTConfig and GRPOConfig accept every setting in configs/sft.yaml and grpo_common.yaml"
    check("TRL accepts our settings", trl_accepts_configs)

    def peft_ok():
        v = version_of("peft")
        from peft import LoraConfig
        LoraConfig(**sft["lora"])
        return f"peft {v}; LoraConfig with {len(sft['lora']['target_modules'])} target modules OK"
    check("peft", peft_ok)
    for pkg in ("datasets", "sqlglot", "yaml", "accelerate"):
        check(pkg, lambda p=pkg: f"{p} {getattr(importlib.import_module(p), '__version__', '?')}")

    if grpo["grpo"].get("report_to") == "wandb":
        def wandb_login():
            version_of("wandb")
            netrc = Path.home() / ".netrc"
            if os.environ.get("WANDB_API_KEY") or (netrc.exists() and "api.wandb.ai" in netrc.read_text(errors="ignore")):
                return "installed and logged in"
            raise RuntimeError("no W&B login: training would hang at a login prompt. export WANDB_API_KEY=... "
                               "or run with SETS=\"grpo.report_to=none\"")
        check("W&B", wandb_login)
    if os.environ.get("HUB_REPO"):
        def hf_cli():
            path = shutil.which("hf")
            if not path:
                raise RuntimeError("hf not found: pip install -U huggingface_hub")
            return path
        check("hf CLI for backups", hf_cli)

    fails, warns = RESULTS.count("FAIL"), RESULTS.count("WARN")
    print(f"\n{len(RESULTS) - fails - warns} PASS, {warns} WARN, {fails} FAIL"
          + ("" if fails else "  -> environment OK (next: bash scripts/pipeline.sh preflight)"))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
