"""Arm 3 vs Arm 2: McNemar per split (never pooled), sign check across steps, and the summary table.
Reads only results/; writes results/comparison.json and results/summary.md.

    python scripts/compare_arms.py -c configs/eval.yaml

Gate 5 error analysis (CPU only; on the laptop use the pulled run folder):

    python scripts/compare_arms.py -c configs/eval.yaml --audit pulled/<run_id>    # -> <run>/results/audit_pairs.csv
    python scripts/compare_arms.py -c configs/eval.yaml --tally pulled/<run_id>/results/audit_pairs.csv
"""
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.config import cli, load_config  # noqa: E402
from t2s.data import load_jsonl, load_split  # noqa: E402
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


def audit(cfg, run_dir: Path, base: str, treat: str, step: str) -> None:
    """Write `audit.n` disagreements (exactly one arm right) to a CSV for hand labelling, spread over split x difficulty."""
    res, a = run_dir / "results", cfg["audit"]
    plan = lambda t: (re.search(r"<plan>(.*?)</plan>", t or "", re.S) or [None, ""])[1].strip()  # noqa: E731
    pool = []
    for split_file in cfg["eval"]["splits"]:
        split = Path(split_file).stem
        files = {arm: res / f"{arm}_s{step}" / split / "predictions.jsonl" for arm in (base, treat)}
        if not all(f.exists() for f in files.values()):
            print(f"  {split}: no predictions for {base}_s{step} and {treat}_s{step}; skipped")
            continue
        pred = {arm: {r["id"]: r for r in load_jsonl(f) if r["sample"] == 0} for arm, f in files.items()}
        items = {r["id"]: r for r in load_split(cfg, split_file)}
        for i in sorted(set(pred[base]) & set(pred[treat])):
            pb, pt = pred[base][i], pred[treat][i]
            if bool(pb["ex"]) == bool(pt["ex"]):
                continue
            q = items.get(i, {})
            pool.append({"split": split, "id": i, "difficulty": pb.get("difficulty") or q.get("difficulty_orig", ""),
                         "domain": pb.get("domain", ""), "right": treat if pt["ex"] else base,
                         "question": q.get("question", ""), "evidence": q.get("evidence", ""), "gold_sql": q.get("gold_sql", ""),
                         f"{base}_sql": pb.get("sql") or "", f"{treat}_sql": pt.get("sql") or "",
                         f"{base}_result": pb.get("bucket", ""), f"{treat}_result": pt.get("bucket", ""),
                         f"{base}_plan": plan(pb.get("completion")), f"{treat}_plan": plan(pt.get("completion")),
                         "error_category": "", "notes": ""})
    if not pool:
        sys.exit(f"No disagreements found in {res} at step {step}.")
    groups = defaultdict(list)            # round-robin over (split, difficulty) so no group crowds out the others
    for r in pool:
        groups[(r["split"], r["difficulty"])].append(r)
    rng = random.Random(cfg["seed"])
    for g in groups.values():
        rng.shuffle(g)
    picked, keys = [], sorted(groups)
    while len(picked) < min(a["n"], len(pool)):
        for k in keys:
            if groups[k] and len(picked) < a["n"]:
                picked.append(groups[k].pop())
    out = res / "audit_pairs.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:     # utf-8-sig: Excel opens it correctly
        w = csv.DictWriter(fh, fieldnames=["n", *picked[0].keys()])
        w.writeheader()
        for n, r in enumerate(picked, 1):
            w.writerow({"n": n, **r})
    wins = Counter(r["right"] for r in pool)
    print(f"{len(pool)} disagreements at step {step} ({treat} right {wins[treat]}, {base} right {wins[base]}); "
          f"{len(picked)} sampled -> {out}")
    print(f"Fill error_category (the error of the arm that got it wrong) with one of: {', '.join(a['categories'])}")


def tally(cfg, csv_path: Path) -> None:
    """Count the hand labels per split and per winning arm; flags empty or unknown labels."""
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    cats, bad = cfg["audit"]["categories"], [r["n"] for r in rows if r["error_category"].strip() not in cfg["audit"]["categories"]]
    if bad:
        print(f"WARNING: rows {', '.join(bad)} have an empty or unknown error_category (allowed: {', '.join(cats)})")
    t = Counter((r["split"], r["right"], r["error_category"].strip()) for r in rows if r["n"] not in bad)
    cols = sorted({(s, w) for s, w, _ in t})
    lines = ["| error of the losing arm | " + " | ".join(f"{s}: {w} right" for s, w in cols) + " | total |",
             "|" + "---|" * (len(cols) + 2)]
    for c in cats:
        n = [t[(s, w, c)] for s, w in cols]
        lines.append(f"| {c} | " + " | ".join(map(str, n)) + f" | {sum(n)} |")
    table = "\n".join(lines) + "\n"
    out = csv_path.with_name("audit_tally.md")
    out.write_text(table, encoding="utf-8")
    print(table + f"Wrote {out} ({len(rows) - len(bad)} labelled rows)")


def counts_table(cfg, res: Path, last: str, ex) -> str:
    """Correct answers out of the total per split (and overall) for each arm, RL arms at their last evaluated step,
    then what each model fixed and broke against the one it was trained from (Arm 1 vs Arm 0, RL arms vs Arm 1)."""
    splits = [Path(s).stem for s in cfg["eval"]["splits"]]
    cols = [t if "adapter_dir" not in v else f"{t}_s{last}" for t, v in cfg["targets"].items()]
    pred = {c: {sp: ex(res / c / sp / "predictions.jsonl") for sp in splits if (res / c / sp / "predictions.jsonl").exists()}
            for c in cols}
    cols = [c for c in cols if len(pred[c]) == len(splits)]
    if not cols:
        return ""
    cell = lambda k, n: f"{k} ({100 * k / n:.1f}%)" if n else "-"  # noqa: E731
    out = ["", f"Correct answers (RL arms at step {last})", "",
           "| split (items) | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    tot_n = 0
    for sp in splits:
        n = len(pred[cols[0]][sp])
        tot_n += n
        out.append(f"| {sp} ({n}) | " + " | ".join(cell(sum(pred[c][sp].values()), n) for c in cols) + " |")
    out.append(f"| **total** ({tot_n}) | " + " | ".join(cell(sum(sum(v.values()) for v in pred[c].values()), tot_n)
                                                  for c in cols) + " |")
    ref = cfg["compare"].get("reference")
    parent = {c: (cols[0] if c == ref else ref) for c in cols[1:]}      # Arm 1 from Arm 0; RL arms from Arm 1
    out += ["", "| change | " + " | ".join(splits) + " | total |", "|" + "---|" * (len(splits) + 2)]
    for c, par in parent.items():
        if par not in pred:
            continue
        row, fx_all, br_all = [], 0, 0
        for sp in splits:
            a, b = pred[par][sp], pred[c][sp]
            fx, br = sum(b[i] and not a[i] for i in b if i in a), sum(a[i] and not b[i] for i in b if i in a)
            fx_all, br_all = fx_all + fx, br_all + br
            row.append(f"{fx - br:+d} (fixed {fx}, broke {br})")
        out.append(f"| {c} vs {par} | " + " | ".join(row) + f" | {fx_all - br_all:+d} (fixed {fx_all}, broke {br_all}) |")
    return "\n".join(out) + "\n"


def extra(ap):
    ap.add_argument("--audit", metavar="RUN_DIR", help="write the Gate 5 audit CSV for this run folder")
    ap.add_argument("--tally", metavar="CSV", help="count the labels of a filled audit CSV")
    ap.add_argument("--base", help="default: compare.base in eval.yaml")
    ap.add_argument("--treat", help="default: compare.treat in eval.yaml")
    ap.add_argument("--steps", nargs="+", help="default: guard.keep_checkpoints of the GRPO config")


def main():
    cfg, a = cli(__doc__, "configs/eval.yaml", extra)
    grpo = load_config(Path(a.config).parent / "grpo_common.yaml", a.overlay, a.set)
    a.base, a.treat = a.base or cfg["compare"]["base"], a.treat or cfg["compare"]["treat"]
    a.steps = a.steps or [str(s) for s in grpo["guard"]["keep_checkpoints"]]
    if a.tally:
        return tally(cfg, Path(a.tally))
    if a.audit:
        return audit(cfg, Path(a.audit), a.base, a.treat, str(cfg["audit"]["step"] or a.steps[-1]))
    res = Path(cfg["paths"]["results"])
    report = {"ablation_integrity": integrity(cfg, a.base, a.treat)}
    ex = lambda p: {r["id"]: r["ex"] for r in load_jsonl(p) if r["sample"] == 0}  # noqa: E731
    ref = cfg["compare"].get("reference")
    for split in [Path(s).stem for s in cfg["eval"]["splits"]]:
        per_step = {}
        for s in a.steps:
            pa, pb = res / f"{a.base}_s{s}" / split / "predictions.jsonl", res / f"{a.treat}_s{s}" / split / "predictions.jsonl"
            if pa.exists() and pb.exists():
                per_step[s] = mcnemar(ex(pa), ex(pb))
        if per_step:
            report[split] = {"steps": per_step,
                             "sign_consistent_positive": all(v["delta_pp"] > 0 for v in per_step.values())}
        pr = res / str(ref) / split / "predictions.jsonl"      # secondary: each RL arm vs SFT (reference)
        if ref and pr.exists():
            vs = {f"{arm}_s{s}": mcnemar(ex(pr), ex(res / f"{arm}_s{s}" / split / "predictions.jsonl"))
                  for arm in (a.base, a.treat) for s in a.steps if (res / f"{arm}_s{s}" / split / "predictions.jsonl").exists()}
            if vs:
                report.setdefault(split, {})[f"vs_{ref}"] = vs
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
    table += counts_table(cfg, res, a.steps[-1], ex)
    (res / "summary.md").write_text(table)
    print(table)
    for split, r in report.items():
        if split != "ablation_integrity":
            for tgt, m in r.get(f"vs_{ref}", {}).items():
                print(f"{split} {tgt} vs {ref} (SFT): {m['delta_pp']:+.2f} pp (95% CI {m['ci95_pp'][0]:+.1f} to "
                      f"{m['ci95_pp'][1]:+.1f}), McNemar p = {m['p_value']} (only RL {m['only_treat']}, only SFT {m['only_base']})")
            for step, m in r.get("steps", {}).items():
                ci = m.get("ci95_pp")
                print(f"{split} step {step}: Arm 3 - Arm 2 = {m['delta_pp']:+.2f} pp"
                      + (f" (95% CI {ci[0]:+.1f} to {ci[1]:+.1f})" if ci else "")
                      + f", McNemar p = {m['p_value']} (only Arm 3 {m['only_treat']}, only Arm 2 {m['only_base']})")
            if "vote" in r:
                v = r["vote"]
                mk = next(k for k in v if k.startswith("mcnemar_"))
                print(f"{split} voting at step {v['step']}: " + ", ".join(f"{k} {x}" for k, x in v.items()
                      if "@" in k and not k.startswith("mcnemar")) + f"; {mk}: delta {v[mk]['delta_pp']:+.2f} pp (95% CI {v[mk]['ci95_pp'][0]:+.1f} to {v[mk]['ci95_pp'][1]:+.1f}), p = {v[mk]['p_value']}")
    integ = report["ablation_integrity"]
    print("Ablation integrity:", "OK" if integ.get("ok") else json.dumps(integ))
    print(f"Wrote {res / 'summary.md'} and {res / 'comparison.json'}")


if __name__ == "__main__":
    main()
