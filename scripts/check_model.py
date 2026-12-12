"""Pre-flight check, runs on CPU. Part 1 (tokenizer only, about a minute): every length and batch setting in the configs
against every row of every split, so nothing is silently truncated. Part 2 (about 16 GB RAM): the model loads and LoRA
avoids the vision tower. Prints PASS / WARN / FAIL per check and exits with 1 if anything FAILs.

    python scripts/check_model.py                       # both parts
    python scripts/check_model.py --no_model            # lengths and settings only
    python scripts/check_model.py --set model.base=Qwen/Qwen3-4B
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.config import load_config  # noqa: E402
from t2s.data import load_split, render_prompt  # noqa: E402
from t2s.modeling import load_tokenizer  # noqa: E402

RESULTS = []


def check(name: str, ok: bool, detail: str, warn_only: bool = False):
    status = "PASS" if ok else ("WARN" if warn_only else "FAIL")
    RESULTS.append(status)
    print(f"[{status}] {name}: {detail}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-c", "--config", help="ignored: sft, grpo, eval and filter configs are all checked")
    ap.add_argument("-o", "--overlay", action="append", default=[])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--no_model", action="store_true")
    a = ap.parse_args()
    c = {k: load_config(f"configs/{f}.yaml", a.overlay, a.set)
         for k, f in [("sft", "sft"), ("grpo", "grpo_arm3"), ("eval", "eval"), ("filter", "filter")]}
    sft, grpo, ev = c["sft"]["sft"], c["grpo"]["grpo"], c["eval"]["eval"]
    tok = load_tokenizer(c["sft"]["model"]["base"])
    n = lambda s: len(tok(s, add_special_tokens=False).input_ids)  # noqa: E731

    def lengths(cfg, split, one_shot=False):
        rows = load_split(cfg, split)
        return [(r["id"], n(render_prompt(r, tok, cfg, one_shot)), n(r["gold_completion"]) + 1) for r in rows]

    # thinking must be off
    sample = render_prompt(load_split(c["sft"], "sft_train.jsonl", 1)[0], tok, c["sft"])
    check("thinking off", "<think>" not in sample or sample.rstrip().endswith("</think>"),
          "prompt ends with an empty think block" if "<think>" in sample else "no think block in prompt")

    # SFT: whole sequence (prompt + gold answer + eos) must fit, or the answer itself is cut
    L = lengths(c["sft"], c["sft"]["data"]["train_file"])
    worst = max(L, key=lambda x: x[1] + x[2])
    check("SFT prompt+answer <= max_length", worst[1] + worst[2] <= sft["max_length"],
          f"longest {worst[1] + worst[2]} tokens ({worst[0]}) vs {sft['max_length']}")

    # GRPO: prompt + completion budget must fit the vLLM context (TRL 1.20 never truncates prompts)
    G = lengths(c["grpo"], "grpo_pool.jsonl")
    mp, budget, ctx = max(x[1] for x in G), grpo["max_completion_length"], grpo["vllm_max_model_length"]
    check("GRPO prompt+completion <= vLLM context", mp + budget <= ctx, f"longest prompt {mp} + {budget} = {mp + budget} vs {ctx}")
    over = [x[0] for x in G if x[2] > budget]
    check("GRPO gold answers fit the completion budget", not over,
          f"{len(over)} of {len(G)} gold answers exceed {budget} tokens {over[:4]} (masked if the model matches them)",
          warn_only=True)

    # Eval (and the filter, same settings): base model gets the one-shot example, so check that longer prompt too
    for split in ev["splits"]:
        E = lengths(c["eval"], split) + lengths(c["eval"], split, one_shot=True)
        mp = max(x[1] for x in E)
        check(f"eval {split}: prompt+max_tokens <= max_model_len", mp + ev["max_tokens"] <= ev["max_model_len"],
              f"longest prompt {mp} (incl. one-shot) + {ev['max_tokens']} vs {ev['max_model_len']}")
        over = sorted({x[0] for x in E if x[2] > ev["max_tokens"]})
        check(f"eval {split}: gold answers fit max_tokens", not over,
              f"{len(over)} gold answers exceed {ev['max_tokens']} tokens {over[:4]} (unwinnable at this budget)",
              warn_only=True)

    # Batch and checkpoint settings
    g = grpo["per_device_train_batch_size"] * grpo["gradient_accumulation_steps"]
    check("GRPO completions per step divisible by num_generations", g % grpo["num_generations"] == 0,
          f"{grpo['per_device_train_batch_size']} x {grpo['gradient_accumulation_steps']} = {g} completions = "
          f"{g // grpo['num_generations']} prompts x {grpo['num_generations']}")
    check("GRPO samples (temperature > 0, >= 2 generations)", grpo["temperature"] > 0 and grpo["num_generations"] >= 2,
          f"temperature {grpo['temperature']}, {grpo['num_generations']} generations")
    keep, every = c["grpo"]["guard"]["keep_checkpoints"], grpo["save_steps"]
    check("evaluated checkpoints are saved and kept",
          all(k % every == 0 and k <= grpo["max_steps"] for k in keep) and grpo["max_steps"] in keep,
          f"saves every {every} steps, keeps {keep} + newest {c['grpo']['guard']['keep_last']} (max_steps {grpo['max_steps']})")
    check("crash loses at most ~15 min", every * 75 <= 900, f"save_steps {every} x ~75 s/step = ~{every * 75 // 60} min")
    check("LoRA rank <= eval max_lora_rank", c["grpo"]["lora"]["r"] <= ev["max_lora_rank"],
          f"r={c['grpo']['lora']['r']}, max_lora_rank={ev['max_lora_rank']}")
    check("SFT loss on answers only", sft.get("completion_only_loss") is True, f"completion_only_loss={sft.get('completion_only_loss')}")
    check("filter keeps a zero-signal slice", c["filter"]["filter"]["zero_slice"] > 0, f"zero_slice={c['filter']['filter']['zero_slice']}")

    if not a.no_model:
        from peft import get_peft_model

        from t2s.modeling import assert_no_vision_trainable, load_model, lora_config
        model = load_model(c["sft"]["model"]["base"], c["sft"]["model"]["dtype"])
        peft = get_peft_model(model, lora_config(c["sft"]))
        peft.print_trainable_parameters()
        try:
            assert_no_vision_trainable(peft)
            check("model loads, LoRA avoids vision", True, type(model).__name__)
        except AssertionError as e:
            check("model loads, LoRA avoids vision", False, str(e))

    fails, warns = RESULTS.count("FAIL"), RESULTS.count("WARN")
    print(f"\n{len(RESULTS) - fails - warns} PASS, {warns} WARN, {fails} FAIL")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
