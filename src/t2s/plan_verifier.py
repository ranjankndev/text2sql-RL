"""Deterministic <plan> verifier (no LLM judge, CPU only).

R_format in {0.00, 0.05}: valid 4-key <plan> + exactly one non-empty ```sql block, no <think>.
R_plan   in [0.00, 0.15]: schema grounding + join validity + plan-to-SQL faithfulness (0.05 each).
"""
from __future__ import annotations

import re

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify

from .data import as_join_graph, as_schema

PLAN_RE = re.compile(r"<plan>\s*(.*?)\s*</plan>", re.DOTALL | re.IGNORECASE)
SQL_RE = re.compile(r"```sql\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
PLAN_KEYS = ["tables", "joins", "grain", "filters"]
DEFAULT_WEIGHTS = {"format": 0.05, "plan_each": 0.05, "exec_match": 1.0, "exec_runs": 0.05}   # = configs/base.yaml


def extract_plan_and_sql(text: str) -> tuple[dict | None, str | None]:
    """Returns (plan dict or None, sql or None). Plan is None when the grammar is broken."""
    sqls = SQL_RE.findall(text)
    sql = sqls[0].strip() if len(sqls) == 1 and sqls[0].strip() else None
    m = PLAN_RE.search(text)
    if not m or sql is None or "<think>" in text:
        return None, sql
    lines = [l.strip() for l in m.group(1).splitlines() if l.strip()]
    if len(lines) != 4:
        return None, sql
    plan = {}
    for line, key in zip(lines, PLAN_KEYS):
        if not line.lower().startswith(key + ":"):
            return None, sql
        plan[key] = line.split(":", 1)[1].strip()
    return plan, sql


def _pair(a: str, b: str) -> tuple[str, str]:
    a, b = a.strip().lower(), b.strip().lower()
    return (a, b) if a <= b else (b, a)


def sql_features(sql: str, schema: dict) -> dict:
    """Qualify SQL against the DDL so CTEs and aliases resolve, then read tables, joins and grain."""
    try:
        q = qualify(sqlglot.parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite",
                    validate_qualify_columns=False)
    except Exception:  # noqa: BLE001
        return {"valid": False, "tables": set(), "joins": set(), "aggs": set(), "cross": True}
    ddl = {t.lower(): {c.lower() for c in cols} for t, cols in schema.items()}
    ctes = {c.alias_or_name.lower() for c in q.find_all(exp.CTE)}
    tables = {t.name.lower() for t in q.find_all(exp.Table) if t.name.lower() not in ctes}
    valid = tables.issubset(ddl) and all(
        c.name == "*" or c.table.lower() not in ddl or c.name.lower() in ddl[c.table.lower()]
        for c in q.find_all(exp.Column)
    )
    joins = {
        _pair(f"{e.left.table}.{e.left.name}", f"{e.right.table}.{e.right.name}")
        for e in q.find_all(exp.EQ)
        if isinstance(e.left, exp.Column) and isinstance(e.right, exp.Column)
        and e.left.table and e.right.table and e.left.table.lower() != e.right.table.lower()
    }
    # Grain = aggregates in the OUTERMOST select list (what each output row is), DISTINCT kept, else ROW.
    # Aggregates inside subqueries, CTEs or ORDER BY do not change the grain of the answer.
    outer = q if isinstance(q, exp.Select) else q.find(exp.Select)
    aggs = {a.key.upper() + ("(DISTINCT" if a.find(exp.Distinct) else "(")
            for e in (outer.expressions if outer else []) for a in e.find_all(exp.AggFunc)} or {"ROW"}
    # A CROSS JOIN to a CTE (e.g. a one-row scalar) is fine; only base-table Cartesian products are penalised.
    cross = any((j.args.get("kind") or "").upper() == "CROSS"
                and isinstance(j.this, exp.Table) and j.this.name.lower() not in ctes
                for j in q.find_all(exp.Join))
    return {"valid": valid, "tables": tables, "joins": joins, "aggs": aggs, "cross": cross}


def schema_items(sql: str, schema) -> tuple[set[str], set[str]]:
    """Base tables and table.column references used by a query (aliases resolved, CTE names excluded)."""
    try:
        q = qualify(sqlglot.parse_one(sql, read="sqlite"), schema=as_schema(schema), dialect="sqlite",
                    validate_qualify_columns=False, identify=False)
    except Exception:  # noqa: BLE001
        return set(), set()
    ctes = {c.alias_or_name.lower() for c in q.find_all(exp.CTE)}
    alias = {t.alias_or_name.lower(): t.name.lower() for t in q.find_all(exp.Table) if t.name.lower() not in ctes}
    tables = set(alias.values())
    cols = {f"{alias[c.table.lower()]}.{c.name.lower()}" for c in q.find_all(exp.Column)
            if c.table and c.table.lower() in alias and c.name != "*"}
    return tables, cols


def canonical_grain(sql: str, schema: dict | None = None) -> str:
    """Grain line for gold plans: outermost-SELECT aggregates with aliases replaced by table names
    (DISTINCT kept), e.g. COUNT(DISTINCT customers.customer_id); ROW if there are none."""
    q = sqlglot.parse_one(sql, read="sqlite")
    if schema:
        try:
            q = qualify(q, schema=schema, dialect="sqlite", validate_qualify_columns=False, identify=False)
        except Exception:  # noqa: BLE001
            pass
    names = {t.alias_or_name.lower(): t.name for t in q.find_all(exp.Table)}
    outer = q if isinstance(q, exp.Select) else q.find(exp.Select)
    aggs = []
    for e in outer.expressions if outer else []:
        for agg in e.find_all(exp.AggFunc):
            agg = agg.copy()
            for c in agg.find_all(exp.Column):
                if c.table and c.table.lower() in names:
                    c.set("table", exp.to_identifier(names[c.table.lower()]))
            aggs.append(agg.sql(dialect="sqlite"))
    return ", ".join(dict.fromkeys(aggs)) or "ROW"


def score_plan(text: str, ddl_schema, join_graph, weights: dict | None = None) -> tuple[float, float, dict]:
    """Returns (r_format, r_plan, details). ddl_schema may be a dict or a JSON string."""
    plan, sql = extract_plan_and_sql(text)
    if plan is None:
        return 0.0, 0.0, {"format_ok": False}
    schema = as_schema(ddl_schema)
    graph = {_pair(a, b) for a, b in as_join_graph(join_graph)}
    f = sql_features(sql, schema)

    plan_tables = {t.strip().lower() for t in plan["tables"].split(",") if t.strip()}
    plan_joins = set()
    if plan["joins"].strip().upper() != "NONE":
        plan_joins = {_pair(*j.split("=", 1)) for j in plan["joins"].split(";") if "=" in j}

    schema_ok = f["valid"] and bool(plan_tables) and plan_tables.issubset({t.lower() for t in schema})
    joins_ok = not f["cross"] and plan_joins.issubset(graph)
    grain = plan["grain"].upper().replace(" ", "")
    grain_ok = (grain == "ROW") if f["aggs"] == {"ROW"} else all(a in grain for a in f["aggs"])
    faithful_ok = plan_tables == f["tables"] and grain_ok

    w = weights or DEFAULT_WEIGHTS
    r_plan = w["plan_each"] * (schema_ok + joins_ok + faithful_ok)
    return w["format"], r_plan, {"format_ok": True, "schema_ok": schema_ok, "joins_ok": joins_ok,
                          "faithful_ok": faithful_ok, "sql_valid": f["valid"]}
