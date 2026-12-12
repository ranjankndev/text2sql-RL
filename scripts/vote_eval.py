"""Self-consistency evaluation: sample vote.n answers per question, run them, and vote by execution RESULT.
Reports maj@k (accuracy of the most common result among the first k samples; tie: earliest sample) and pass@k
(any of the first k correct) for every k in vote.ks, all from the same samples. Greedy results are not touched.

    python scripts/vote_eval.py -c configs/eval.yaml --target arm3_s150
Writes results/<target>/<split>/vote.json (last, marks completion) and vote_predictions.jsonl. Re-run safe; --force redoes.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.checkpoints import atomic_write_text  # noqa: E402
from t2s.config import cli  # noqa: E402
from t2s.data import load_split, split_path, write_jsonl  # noqa: E402
from t2s.evaluation import predict, resolve_target  # noqa: E402
from t2s.sql_exec import SingleDBSQLiteBackend  # noqa: E402


def vote(samples: list[dict], k: int) -> tuple[bool, bool]:
    """(maj@k correct, pass@k correct) for one question from its samples ordered by sample index."""
    first = samples[:k]
    counts = Counter(s["result_hash"] for s in first if s["result_hash"])
    if not counts:
        return False, False
    top = max(counts.values())
    winner = next(s for s in first if s["result_hash"] and counts[s["result_hash"]] == top)   # tie: earliest sample
    return winner["ex"], any(s["ex"] for s in first)


def summarize(preds: list[dict], ks) -> dict:
    by_item = {}
    for p in sorted(preds, key=lambda p: (p["id"], p["sample"])):
        by_item.setdefault(p["id"], []).append(p)
    out = {"n_items": len(by_item), "per_item": {}}
    for k in ks:
        res = {i: vote(s, k) for i, s in by_item.items()}
        out[f"maj@{k}"] = round(100 * sum(m for m, _ in res.values()) / max(len(res), 1), 2)
        out[f"pass@{k}"] = round(100 * sum(p for _, p in res.values()) / max(len(res), 1), 2)
        for i, (m, _) in res.items():
            out["per_item"].setdefault(i, {})[f"maj@{k}"] = m
    return out


def main():
    cfg, args = cli(__doc__, "configs/eval.yaml", lambda ap: ap.add_argument("--target", required=True), lock_model=True)
    v = cfg["vote"]
    cfg["eval"] = {**cfg["eval"], "n": v["n"], "temperature": v["temperature"]}
    res = Path(cfg["paths"]["results"]) / args.target
    names = [Path(s).stem for s in cfg["eval"]["splits"] if split_path(cfg, s).exists()]
    if not args.force and names and all((res / n / "vote.json").exists() for n in names):
        print(f"{res}: vote already done. Skipping (use --force to redo).")
        return
    target = resolve_target(cfg, args.target)
    rows = [dict(r, _split=n) for s in cfg["eval"]["splits"] if (n := Path(s).stem) in names
            for r in load_split(cfg, s, cfg["data"]["limit"])]
    preds = predict(cfg, target, rows, SingleDBSQLiteBackend(**cfg["sql"]))       # no R-VES timing for samples
    for name in names:
        ps = [p for p in preds if p["split"] == name]
        out = res / name
        write_jsonl(out / "vote_predictions.jsonl", ps)
        summary = {"target": args.target, "split": name, "n": v["n"], "temperature": v["temperature"],
                   "tie_rule": "earliest sample among the most common results", **summarize(ps, v["ks"])}
        atomic_write_text(out / "vote.json", json.dumps(summary, indent=2))
        print(json.dumps({k: x for k, x in summary.items() if k != "per_item"}, indent=2))


if __name__ == "__main__":
    main()
