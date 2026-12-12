"""Score one checkpoint on the held-out splits, greedy (default) or by self-consistency voting (--vote).

    python scripts/evaluate.py -c configs/eval.yaml --target arm3_s150            # -> metrics.json, predictions.jsonl
    python scripts/evaluate.py -c configs/eval.yaml --target arm3_s150 --vote     # -> vote.json, vote_predictions.jsonl
Written to results/<target>/<split>/. Safe to re-run: a target whose metrics.json (or vote.json) files all exist is
skipped (that file is written last); --force redoes it. Settings: eval.* (greedy) and vote.* (n, temperature, ks).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.checkpoints import atomic_write_text  # noqa: E402
from t2s.config import cli  # noqa: E402
from t2s.data import load_split, split_path, write_jsonl  # noqa: E402
from t2s.evaluation import predict, resolve_target  # noqa: E402
from t2s.metrics import aggregate, summarize_votes  # noqa: E402
from t2s.sql_exec import SingleDBSQLiteBackend  # noqa: E402


def main():
    def extra(ap):
        ap.add_argument("--target", required=True)
        ap.add_argument("--vote", action="store_true", help="sample vote.n answers per question and vote by result")
    cfg, args = cli(__doc__, "configs/eval.yaml", extra, lock_model=True)
    done_file, pred_file = ("vote.json", "vote_predictions.jsonl") if args.vote else ("metrics.json", "predictions.jsonl")
    if args.vote:
        cfg["eval"] = {**cfg["eval"], "n": cfg["vote"]["n"], "temperature": cfg["vote"]["temperature"]}
    res = Path(cfg["paths"]["results"]) / args.target
    names = [Path(s).stem for s in cfg["eval"]["splits"] if split_path(cfg, s).exists()]
    if not args.force and names and all((res / n / done_file).exists() for n in names):
        print(f"{res}: {done_file} exists for every split. Skipping (use --force to redo).")
        return
    target = resolve_target(cfg, args.target)
    for key in ("model", "adapter"):
        local = target[key] and (key == "adapter" or target[key].startswith(cfg["paths"]["checkpoints"]))
        if local and not Path(target[key]).exists():
            raise SystemExit(f"{args.target}: {target[key]} not found. Check that the step has finished and that "
                             f"guard.keep_checkpoints contains this step.")
    rows = [dict(r, _split=n) for s in cfg["eval"]["splits"] if (n := Path(s).stem) in names
            for r in load_split(cfg, s, cfg["data"]["limit"])]
    # one model load for all splits; R-VES timing only for greedy answers
    preds = predict(cfg, target, rows, SingleDBSQLiteBackend(**cfg["sql"]), None if args.vote else cfg["eval"].get("r_ves"))

    for name in names:
        ps = [p for p in preds if p["split"] == name]
        out = res / name
        write_jsonl(out / pred_file, ps)
        if args.vote:
            v = cfg["vote"]
            m = {"target": args.target, "split": name, "n": v["n"], "temperature": v["temperature"],
                 "tie_rule": "earliest sample among the most common results", **summarize_votes(ps, v["ks"])}
        else:
            m = {"target": args.target, "split": name, **target, "eval_settings": cfg["eval"], **aggregate(ps)}
        atomic_write_text(out / done_file, json.dumps(m, indent=2))   # written last: marks this split complete
        print(json.dumps({k: x for k, x in m.items() if k != "per_item"}, indent=2))


if __name__ == "__main__":
    main()
