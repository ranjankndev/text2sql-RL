"""Score one checkpoint on the held-out splits. Writes results/<target>/<split>/{predictions.jsonl, metrics.json}.
Safe to re-run: a target whose metrics.json files all exist is skipped (metrics.json is written last); --force redoes it.

    python scripts/evaluate.py -c configs/eval.yaml --target arm0
    python scripts/evaluate.py -c configs/eval.yaml --target arm3_s150
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.checkpoints import atomic_write_text  # noqa: E402
from t2s.config import cli  # noqa: E402
from t2s.data import load_split, split_path, write_jsonl  # noqa: E402
from t2s.evaluation import predict, resolve_target  # noqa: E402
from t2s.metrics import aggregate  # noqa: E402
from t2s.sql_exec import SingleDBSQLiteBackend  # noqa: E402


def main():
    cfg, args = cli(__doc__, "configs/eval.yaml", lambda ap: ap.add_argument("--target", required=True), lock_model=True)
    target = resolve_target(cfg, args.target)
    res = Path(cfg["paths"]["results"]) / args.target
    names = [Path(s).stem for s in cfg["eval"]["splits"] if split_path(cfg, s).exists()]
    if not args.force and names and all((res / n / "metrics.json").exists() for n in names):
        print(f"{res} already scored. Skipping (use --force to rescore).")
        return
    for key in ("model", "adapter"):
        local = target[key] and (key == "adapter" or target[key].startswith(cfg["paths"]["checkpoints"]))
        if local and not Path(target[key]).exists():
            raise SystemExit(f"{args.target}: {target[key]} not found. Check that the step has finished and that "
                             f"guard.keep_checkpoints contains this step.")
    splits = {Path(s).stem: load_split(cfg, s, cfg["data"]["limit"]) for s in cfg["eval"]["splits"]
              if Path(s).stem in names}
    rows = [dict(r, _split=name) for name, rs in splits.items() for r in rs]
    preds = predict(cfg, target, rows, SingleDBSQLiteBackend(**cfg["sql"]), cfg["eval"].get("r_ves"))   # one model load

    for name in splits:
        ps = [p for p in preds if p["split"] == name]
        out = res / name
        write_jsonl(out / "predictions.jsonl", ps)
        m = {"target": args.target, "split": name, **target, "eval_settings": cfg["eval"], **aggregate(ps)}
        atomic_write_text(out / "metrics.json", json.dumps(m, indent=2))   # written last: marks the target complete
        print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
