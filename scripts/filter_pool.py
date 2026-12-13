"""Difficulty filter: sample 8 answers per GRPO pool prompt with Arm 1, keep prompts solved 1..7 times,
plus a fixed seeded slice of 0/8 prompts shared by both arms (H4).
Never overwrites an existing filtered file (both RL arms must train on the same one); --force redoes it.

    python scripts/filter_pool.py -c configs/filter.yaml
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.checkpoints import atomic_write_text, sha256_files  # noqa: E402
from t2s.config import cli  # noqa: E402
from t2s.data import load_jsonl, load_split, split_path, write_jsonl  # noqa: E402
from t2s.evaluation import predict, resolve_target  # noqa: E402
from t2s.sql_exec import SingleDBSQLiteBackend  # noqa: E402


def main():
    cfg, args = cli(__doc__, "configs/filter.yaml", lock_model=True)
    f, n = cfg["filter"], cfg["eval"]["n"]
    dest = split_path(cfg, f["output_file"])
    out = Path(cfg["paths"]["results"]) / "filter"
    if dest.exists() and (out / "summary.json").exists() and not args.force:   # summary is written last: both = finished
        print(f"{dest} exists. Skipping: both RL arms must use the same filtered file (use --force to redo it).")
        return
    rows = load_split(cfg, f["input_file"], cfg["data"]["limit"])
    preds = predict(cfg, resolve_target(cfg, f["target"]), rows, SingleDBSQLiteBackend(**cfg["sql"]))

    passes = Counter()
    for p in preds:
        passes[p["id"]] += p["ex"]
    raw = load_jsonl(split_path(cfg, f["input_file"]), cfg["data"]["limit"])   # keep original relative paths
    in_window = [dict(r, pass_k=passes[r["id"]], slice="in_window") for r in raw if 0 < passes[r["id"]] < n]
    zeros = [dict(r, pass_k=0, slice="zero_signal") for r in raw if passes[r["id"]] == 0]
    zeros = random.Random(cfg["seed"]).sample(zeros, min(f["zero_slice"], len(zeros)))

    write_jsonl(out / "predictions.jsonl", preds)
    write_jsonl(dest, in_window + zeros)
    hist = Counter(passes[r["id"]] for r in rows)
    summary = {"pool": len(rows), "in_window": len(in_window), "zero_slice": len(zeros),
               "histogram_pass_of_n": dict(sorted(hist.items())), "gate3_min_in_window": f["min_in_window"],
               "output_file": str(dest), "output_sha256": sha256_files([dest])}
    atomic_write_text(out / "summary.json", json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
