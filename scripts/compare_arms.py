"""Arm 3 vs Arm 2: McNemar per split (never pooled), sign check across steps, and the summary table.
Reads only results/; writes results/comparison.json and results/summary.md.

    python scripts/compare_arms.py -c configs/eval.yaml
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.config import cli, load_config  # noqa: E402
from t2s.data import load_jsonl  # noqa: E402
from t2s.metrics import mcnemar  # noqa: E402

COLS = ["ex", "set_ex", "soft_f1", "r_ves", "wex", "collision_gap_pp", "plan_sql_faithful", "table_recall",
        "column_recall", "format_ok", "truncated"]
ALLOWED_DIFF = {"run_name", "reward.include_plan", "resume", "guard.debug_crash_at_step"}


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        out.update(_flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
    return out


def integrity(cfg, base: str, treat: str) -> dict:
    """Gate 4, automatic: both arms trained on the same file with the same code; configs differ only by the arm."""
    runs = {a: Path(cfg["targets"][a]["adapter_dir"]) / "resolved_config.json" for a in (base, treat)}
    if not all(p.exists() for p in runs.values()):
        return {"checked": False, "reason": f"missing {[str(p) for p in runs.values() if not p.exists()]}"}
    a, b = (json.loads(p.read_text()) for p in runs.values())
    ref = _flat(a["config"])
    # every launch of both arms (first start and each resume) must match: a `git pull` between a crash and its resume
    # would otherwise train part of one arm on different code or settings
    launches = [(arm, i, l) for arm, r in ((base, a), (treat, b)) for i, l in enumerate(r.get("launches") or [r])]
    codes = {l["code_sha256"] for _, _, l in launches} | {a["code_sha256"], b["code_sha256"]}
    diff = sorted({f"{arm}#{i}:{k}" for arm, i, l in launches for f in [_flat(l.get("config") or (a if arm == base else b)["config"])]
                   for k in set(ref) | set(f) if ref.get(k) != f.get(k) and k not in ALLOWED_DIFF})
    commits = {k: sorted({(l.get("git") or {}).get("commit") for l in (r.get("launches") or [r])} - {None})
               for k, r in ((base, a), (treat, b))}
    same_file = a["train_file_sha256"] == b["train_file_sha256"]
    return {"checked": True, "same_train_file": same_file, "same_code": len(codes) == 1, "launches": len(launches),
            "git_commits": commits, "uncommitted_code": any((l.get("git") or {}).get("dirty") for _, _, l in launches),
            "unexpected_config_differences": diff, "ok": same_file and len(codes) == 1 and not diff}


def extra(ap):
    ap.add_argument("--base", help="default: compare.base in eval.yaml")
    ap.add_argument("--treat", help="default: compare.treat in eval.yaml")
    ap.add_argument("--steps", nargs="+", help="default: guard.keep_checkpoints of the GRPO config")


def main():
    cfg, a = cli(__doc__, "configs/eval.yaml", extra)
    grpo = load_config(Path(a.config).parent / "grpo_common.yaml", a.overlay, a.set)
    a.base, a.treat = a.base or cfg["compare"]["base"], a.treat or cfg["compare"]["treat"]
    a.steps = a.steps or [str(s) for s in grpo["guard"]["keep_checkpoints"]]
    res = Path(cfg["paths"]["results"])
    report = {"ablation_integrity": integrity(cfg, a.base, a.treat)}
    for split in [Path(s).stem for s in cfg["eval"]["splits"]]:
        per_step = {}
        for s in a.steps:
            pa, pb = res / f"{a.base}_s{s}" / split / "predictions.jsonl", res / f"{a.treat}_s{s}" / split / "predictions.jsonl"
            if pa.exists() and pb.exists():
                ex = lambda p: {r["id"]: r["ex"] for r in load_jsonl(p) if r["sample"] == 0}  # noqa: E731
                per_step[s] = mcnemar(ex(pa), ex(pb))
        if per_step:
            report[split] = {"steps": per_step,
                             "sign_consistent_positive": all(v["delta_pp"] > 0 for v in per_step.values())}
        last = a.steps[-1]   # self-consistency at the final step: does the gap survive voting?
        va, vb = res / f"{a.base}_s{last}" / split / "vote.json", res / f"{a.treat}_s{last}" / split / "vote.json"
        if va.exists() and vb.exists():
            ja, jb = json.loads(va.read_text()), json.loads(vb.read_text())
            kmax = max(int(k.split("@")[1]) for k in ja if k.startswith("maj@"))
            report.setdefault(split, {})["vote"] = {
                "step": last, **{f"{a.base}_{k}": ja[k] for k in ja if k.startswith(("maj@", "pass@"))},
                **{f"{a.treat}_{k}": jb[k] for k in jb if k.startswith(("maj@", "pass@"))},
                f"mcnemar_maj@{kmax}": mcnemar({i: v[f"maj@{kmax}"] for i, v in ja["per_item"].items()},
                                               {i: v[f"maj@{kmax}"] for i, v in jb["per_item"].items()})}
    (res / "comparison.json").write_text(json.dumps(report, indent=2))

    vlines = []
    for vfile in sorted(res.glob("*/*/vote.json")):
        v = json.loads(vfile.read_text())
        vlines.append(f"| {v['target']} | {v['split']} | " + " | ".join(str(v[k]) for k in sorted(v) if "@" in k) + " |")
    lines = []
    for mfile in sorted(res.glob("*/*/metrics.json")):
        m = json.loads(mfile.read_text())
        lines.append(f"| {m['target']} | {m['split']} | " + " | ".join(str(m.get(c, "")) for c in COLS) + " |")
    head = "| target | split | " + " | ".join(COLS) + " |\n|" + "---|" * (len(COLS) + 2)
    table = head + "\n" + "\n".join(lines) + "\n"
    if vlines:
        ks = sorted({k for f in res.glob("*/*/vote.json") for k in json.loads(f.read_text()) if "@" in k})
        table += "\n| target | split | " + " | ".join(ks) + " |\n|" + "---|" * (len(ks) + 2) + "\n" + "\n".join(vlines) + "\n"
    (res / "summary.md").write_text(table)
    print(table)
    for split, r in report.items():
        if split != "ablation_integrity":
            for step, m in r.get("steps", {}).items():
                print(f"{split} step {step}: Arm 3 - Arm 2 = {m['delta_pp']:+.2f} pp, McNemar p = {m['p_value']} "
                      f"(only Arm 3 {m['only_treat']}, only Arm 2 {m['only_base']})")
            if "vote" in r:
                v = r["vote"]
                mk = next(k for k in v if k.startswith("mcnemar_"))
                print(f"{split} voting at step {v['step']}: " + ", ".join(f"{k} {x}" for k, x in v.items()
                      if "@" in k and not k.startswith("mcnemar")) + f"; {mk}: delta {v[mk]['delta_pp']:+.2f} pp, p = {v[mk]['p_value']}")
    integ = report["ablation_integrity"]
    print("Ablation integrity:", "OK" if integ.get("ok") else json.dumps(integ))
    print(f"Wrote {res / 'summary.md'} and {res / 'comparison.json'}")


if __name__ == "__main__":
    main()
