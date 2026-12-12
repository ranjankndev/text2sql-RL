"""Text generation for evaluation and filtering: vLLM on GPU, plain Hugging Face on CPU."""
from __future__ import annotations


def generate(prompts: list[str], model: str, adapter: str | None, ev: dict, dtype: str, seed: int) -> list[list[dict]]:
    """Returns, per prompt, ev['n'] outputs as {'text', 'truncated'}."""
    if ev["backend"] == "vllm":
        return _vllm(prompts, model, adapter, ev, dtype, seed)
    return _hf(prompts, model, adapter, ev, dtype)


def _vllm(prompts, model, adapter, ev, dtype, seed):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model=model, dtype=dtype, seed=seed, enable_lora=adapter is not None,
              max_lora_rank=ev["max_lora_rank"], gpu_memory_utilization=ev["gpu_memory_utilization"],
              max_model_len=ev.get("max_model_len"))
    sp = SamplingParams(n=ev["n"], temperature=ev["temperature"], max_tokens=ev["max_tokens"], seed=seed)
    lora = LoRARequest("adapter", 1, adapter) if adapter else None
    outs = llm.generate(prompts, sp, lora_request=lora)
    return [[{"text": o.text, "truncated": o.finish_reason == "length"} for o in out.outputs] for out in outs]


def _hf(prompts, model, adapter, ev, dtype):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, dtype))
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    m.eval()
    n, greedy, res = ev["n"], ev["temperature"] == 0, []
    for i in range(0, len(prompts), ev["batch_size"]):
        enc = tok(prompts[i:i + ev["batch_size"]], return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            out = m.generate(**enc, max_new_tokens=ev["max_tokens"], do_sample=not greedy,
                             temperature=None if greedy else ev["temperature"], num_return_sequences=n,
                             pad_token_id=tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        trunc = [(row != tok.pad_token_id).sum().item() >= ev["max_tokens"] for row in new]
        for j in range(0, len(texts), n):
            res.append([{"text": t, "truncated": tr} for t, tr in zip(texts[j:j + n], trunc[j:j + n])])
    return res
