"""Audit every record before training: one row per problem, so all dataset fixes can be made in one pass.

    python scripts/audit_data.py                        # all four files
    python scripts/audit_data.py --files grpo_pool.jsonl --shard 1/3
Writes results/data_audit/<file>[.shard]/{issues.jsonl, summary.json}.
"""
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.config import cli  # noqa: E402
from t2s.data import as_join_graph, as_schema, load_split, write_jsonl  # noqa: E402
from t2s.plan_verifier import canonical_grain, extract_plan_and_sql, score_plan  # noqa: E402
from t2s.sql_exec import SingleDBSQLiteBackend, run_sql  # noqa: E402

FILES = ["sft_train.jsonl", "grpo_pool.jsonl", "eval_bird.jsonl", "eval_custom.jsonl"]
_tables = {}


def db_tables(db: str) -> set[str]:
    if db not in _tables:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        _tables[db] = {r[0].lower() for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
                       if not r[0].startswith("sqlite_")}
        con.close()
    return _tables[db]


def degenerate(rows) -> bool:
    return not rows or rows in ([(None,)], [(0,)])


def audit_row(r: dict, b: SingleDBSQLiteBackend, max_chars: int) -> list[str]:
    issues = []
    gc, schema = r.get("gold_completion", ""), as_schema(r["ddl_schema"])
    plan, sql = extract_plan_and_sql(gc)
    if plan is None or sql is None:
        return ["format:gold_completion_unparseable"]
    asst = [m["content"] for m in r.get("messages", []) if m["role"] == "assistant"]
    if asst and asst[-1].strip() != gc.strip():
        issues.append("format:messages_answer_differs_from_gold_completion")
    if len(gc) > max_chars:
        issues.append("length:gold_completion_may_exceed_512_tokens")

    _, _, now = score_plan(gc, schema, r.get("join_graph"))
    fixed_gc = gc.replace(f"grain: {plan['grain']}", f"grain: {canonical_grain(sql, schema)}", 1)
    _, _, d = score_plan(fixed_gc, schema, r.get("join_graph"))
    if not now.get("faithful_ok") and d.get("faithful_ok"):
        issues.append("plan:grain_needs_rewrite")
    for k in ("schema_ok", "joins_ok", "faithful_ok"):
        if not d.get(k):
            issues.append(f"plan:{k}_fails_after_grain_fix")

    t0 = time.monotonic()
    status, rows = run_sql(r["db_path"], r["gold_sql"], 5.0, 10_000)
    dt = time.monotonic() - t0
    if status != "ok":
        issues.append(f"gold:fails|{status[:60]}")
    else:
        if dt > 0.5:
            issues.append(f"gold:slow_over_0.5s|{dt:.2f}s")
        if degenerate(rows):
            issues.append("gold:degenerate_result")
        if not b.results_match(r["db_path"], r["gold_sql"], sql):
            issues.append("gold:completion_sql_result_differs_from_gold_sql")

    missing = {t.lower() for t in schema} - db_tables(r["db_path"])
    if missing:
        issues.append(f"schema:ddl_tables_not_in_db|{sorted(missing)[:3]}")
    cols = {f"{t.lower()}.{c.lower()}" for t, cs in schema.items() for c in cs}
    if any(a.lower() not in cols or c.lower() not in cols for a, c in as_join_graph(r.get("join_graph"))):
        issues.append("schema:join_graph_column_not_in_ddl")

    for w in r.get("witness_db_paths") or []:
        ws, wrows = run_sql(w, r["gold_sql"], 5.0, 10_000)
        if ws != "ok" or degenerate(wrows):
            issues.append(f"witness:gold_fails_or_degenerate|{Path(w).name}")
    if r.get("trap_sql"):
        if not b.results_match(r["db_path"], r["gold_sql"], r["trap_sql"]):
            issues.append("trap:no_collision_on_primary")
        if all(b.results_match(w, r["gold_sql"], r["trap_sql"]) for w in r.get("witness_db_paths") or []):
            issues.append("trap:no_witness_separates")
    return issues


def main():
    def extra(ap):
        ap.add_argument("--files", nargs="+", default=FILES)
        ap.add_argument("--shard", default="1/1", help="k/n: audit every n-th row starting at k")
        ap.add_argument("--max_chars", type=int, default=1500, help="~512 tokens of SQL")
    cfg, a = cli(__doc__, "configs/base.yaml", extra)
    k, n = map(int, a.shard.split("/"))
    b = SingleDBSQLiteBackend(timeout_s=5.0)
    for f in a.files:
        rows = load_split(cfg, f)[k - 1::n]
        found = [{"id": r["id"], "domain": r.get("domain"), "issue": i.split("|")[0], "detail": i.partition("|")[2]}
                 for r in rows for i in audit_row(r, b, a.max_chars)]
        name = Path(f).stem + ("" if n == 1 else f".{k}of{n}")
        out = Path(cfg["paths"]["results"]) / "data_audit" / name
        write_jsonl(out / "issues.jsonl", found)
        summary = {"file": f, "rows": len(rows), "rows_with_issues": len({x["id"] for x in found}),
                   "issues": dict(Counter(f"{x['domain']} | {x['issue']}" for x in found).most_common())}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
