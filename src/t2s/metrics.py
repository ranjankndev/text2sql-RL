"""Scoring of saved predictions: EX@1 (bag), BIRD set EX, W-EX@1, collision gap, faithfulness, error buckets,
and the exact McNemar test used to compare two arms."""
from __future__ import annotations

from collections import Counter
from math import comb, sqrt

from .plan_verifier import extract_plan_and_sql, schema_items, score_plan
from .sql_exec import SingleDBSQLiteBackend


def _pr(pred: set, gold: set) -> tuple[float, float]:
    """Precision and recall of predicted schema items against gold."""
    hit = len(pred & gold)
    return (hit / len(pred) if pred else 0.0), (hit / len(gold) if gold else 1.0)


def r_ves_reward(ratio: float | None, bins) -> float:
    """BIRD Mini-Dev R-VES: map gold/pred runtime ratio to a reward via bins [[min_ratio, reward], ...]."""
    if ratio is None:
        return 0.0
    for threshold, reward in sorted(bins, reverse=True):
        if ratio >= threshold:
            return reward
    return 0.0


def score_item(row: dict, text: str, backend: SingleDBSQLiteBackend, r_ves: dict | None = None,
               weights: dict | None = None) -> dict:
    """One prediction -> flat record (saved to predictions.jsonl). r_ves={'repeats','bins'} times correct answers."""
    plan, sql = extract_plan_and_sql(text)
    _, r_plan, d = score_plan(text, row.get("ddl_schema", "{}"), row.get("join_graph", []), weights)
    ex = backend.execute(row["db_path"], row["gold_sql"], sql or "")
    wex = None
    if row.get("witness_db_paths"):
        wex = ex["match"] and all(backend.results_match(w, row["gold_sql"], sql or "") for w in row["witness_db_paths"])

    if plan is None and sql is None:
        bucket = "format_or_parse"
    elif ex["status"] in ("timeout", "row_cap"):
        bucket = ex["status"]
    elif ex["status"] != "ok":
        bucket = "schema_hallucination" if d.get("sql_valid") is False else "exec_error"
    else:
        bucket = "correct" if ex["match"] else "executes_but_wrong"

    gt, gc = schema_items(row["gold_sql"], row.get("ddl_schema", "{}"))
    pt, pc = schema_items(sql, row.get("ddl_schema", "{}")) if sql else (set(), set())
    (tp, tr), (cp, cr) = _pr(pt, gt), _pr(pc, gc)
    ratio = backend.time_ratio(row["db_path"], row["gold_sql"], sql, r_ves["repeats"]) if (
        r_ves and r_ves.get("repeats") and ex["match"]) else None

    return {"id": row["id"], "domain": row.get("domain", row.get("source")),
            "difficulty": row.get("difficulty_orig"), "complexity": row.get("complexity"), "format_ok": plan is not None,
            "sql": sql, "ex": ex["match"], "set_ex": ex["set_match"], "wex": wex, "r_plan": r_plan,
            "faithful": d.get("faithful_ok") if ex["status"] == "ok" else None, "bucket": bucket,
            "soft_f1": ex["soft_f1"], "result_hash": ex["result_hash"],
            "table_p": tp, "table_r": tr, "column_p": cp, "column_r": cr,
            "time_ratio": ratio, "r_ves": r_ves_reward(ratio, r_ves["bins"]) if r_ves and ex["match"] else (0.0 if r_ves else None)}


def aggregate(preds: list[dict]) -> dict:
    n = len(preds)
    rate = lambda xs: round(100 * sum(xs) / len(xs), 2) if xs else None  # noqa: E731
    m = {"n": n,
         "ex": rate([p["ex"] for p in preds]),
         "set_ex": rate([p["set_ex"] for p in preds]),
         "format_ok": rate([p["format_ok"] for p in preds]),
         "plan_sql_faithful": rate([p["faithful"] for p in preds if p["faithful"] is not None]),
         "truncated": rate([p.get("truncated", False) for p in preds]),
         "soft_f1": rate([p["soft_f1"] for p in preds]),
         "table_precision": rate([p["table_p"] for p in preds]), "table_recall": rate([p["table_r"] for p in preds]),
         "column_precision": rate([p["column_p"] for p in preds]), "column_recall": rate([p["column_r"] for p in preds]),
         "buckets": {b: sum(p["bucket"] == b for p in preds) for b in sorted({p["bucket"] for p in preds})}}
    if any(p.get("r_ves") is not None for p in preds):          # BIRD Mini-Dev: mean reward over ALL items, x100
        m["r_ves"] = rate([p["r_ves"] or 0.0 for p in preds])
    witnessed = [p for p in preds if p["wex"] is not None]   # only items with witness DBs (banking)
    if witnessed:
        ex_w = rate([p["ex"] for p in witnessed])
        m["witness_subset"] = {"n": len(witnessed), "ex": ex_w, "wex": rate([p["wex"] for p in witnessed])}
        m["wex"] = m["witness_subset"]["wex"]
        m["collision_gap_pp"] = round(ex_w - m["wex"], 2)
        m["fpr_single"] = round(m["collision_gap_pp"] / ex_w, 3) if ex_w else None
    # Standard breakdowns: BIRD reports EX by its difficulty label (simple / moderate / challenging); complexity is the
    # dataset's own rule applied the same way to every domain; domain separates banking and telecom on Eval-Custom.
    for key, name in (("domain", "by_domain"), ("difficulty", "by_difficulty"), ("complexity", "by_complexity")):
        vals = sorted({p.get(key) for p in preds if p.get(key)})
        if len(vals) > 1:
            m[name] = {v: {"n": sum(p.get(key) == v for p in preds), "ex": rate([p["ex"] for p in preds if p.get(key) == v]),
                           "set_ex": rate([p["set_ex"] for p in preds if p.get(key) == v])} for v in vals}
    return m


def mcnemar(a: dict[str, bool], b: dict[str, bool]) -> dict:
    """Exact two-sided McNemar on paired items. a = baseline (Arm 2), b = treatment (Arm 3)."""
    ids = sorted(set(a) & set(b))
    n10 = sum(b[i] and not a[i] for i in ids)   # solved only by b
    n01 = sum(a[i] and not b[i] for i in ids)   # solved only by a
    k, n = min(n10, n01), n10 + n01
    p = min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    delta = 100 * (sum(b[i] for i in ids) - sum(a[i] for i in ids)) / max(len(ids), 1)
    # 95% CI of the paired difference: Agresti-Min adjusted Wald (add 1/2 to each cell of the 2x2 table), which keeps
    # good coverage when few items are discordant, as in a 100-item pilot
    m, b1, c1 = len(ids) + 2, n10 + 0.5, n01 + 0.5
    d = (b1 - c1) / m
    se = sqrt(max(b1 + c1 - (b1 - c1) ** 2 / m, 0.0)) / m
    ci = [round(100 * max(d - 1.96 * se, -1.0), 2), round(100 * min(d + 1.96 * se, 1.0), 2)]
    return {"n_items": len(ids), "only_treat": n10, "only_base": n01, "delta_pp": round(delta, 2), "ci95_pp": ci,
            "p_value": round(p, 4)}


def vote(samples: list[dict], k: int) -> tuple[bool, bool]:
    """(maj@k, pass@k) for one question: samples ordered by index; vote by execution result; tie -> earliest sample."""
    first = samples[:k]
    counts = Counter(s["result_hash"] for s in first if s["result_hash"])
    if not counts:
        return False, False
    top = max(counts.values())
    winner = next(s for s in first if s["result_hash"] and counts[s["result_hash"]] == top)
    return winner["ex"], any(s["ex"] for s in first)


def summarize_votes(preds: list[dict], ks) -> dict:
    """maj@k and pass@k (percent) for every k, from the same samples (first k of n)."""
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
