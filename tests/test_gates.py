"""
LOCKED SCIENTIFIC GATE ASSERTIONS (Gate 0 & Gate 1)
Do NOT loosen assertions in this file to force a pass.
Run via: pytest tests/ -v   (from the script/ folder)
Ported from scratch-code: imports and data location changed. One approved, recorded deviation: Gate 0 witness test
(see its docstring and DECISION_LOG.md). Every other assertion is unchanged.
"""

import json
import time
from pathlib import Path
import pytest

from t2s.config import load_config
from t2s.data import load_split
from t2s.plan_verifier import score_plan
from t2s.sql_exec import SingleDBSQLiteBackend

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs/base.yaml")
CFG["paths"] = {k: str(ROOT / v) for k, v in CFG["paths"].items()}   # run from any folder
DATA_DIR = Path(CFG["paths"]["data_dir"])


# =====================================================================
# GATE 0: DATA HYGIENE, ZERO LEAKAGE & NON-DEGENERATE GOLD QUERIES
# =====================================================================
def test_gate0_disjoint_bird_splits():
    """BIRD Train (BIRD-Platinum) and Eval-BIRD (Arcwise-Plat) must have 0 DB overlap."""
    sft_path = DATA_DIR / "sft_train.jsonl"
    grpo_path = DATA_DIR / "grpo_pool.jsonl"
    eval_bird_path = DATA_DIR / "eval_bird.jsonl"

    if not (sft_path.exists() and grpo_path.exists() and eval_bird_path.exists()):
        pytest.skip("Processed data files not generated yet (Block 1).")

    train_dbs = set()
    for p in (sft_path, grpo_path):
        for line in p.read_text().splitlines():
            row = json.loads(line)
            if row.get("source") == "bird":
                train_dbs.add(row["db_id"])

    eval_dbs = {
        json.loads(line)["db_id"]
        for line in eval_bird_path.read_text().splitlines()
    }
    overlap = train_dbs.intersection(eval_dbs)
    assert len(overlap) == 0, f"Leakage detected! Overlapping BIRD DBs: {overlap}"


def test_gate0_custom_witness_separation():
    """Every Eval-Custom trap item must have gold == trap on primary DB and gold != trap on >=1 witness DB.

    APPROVED DEVIATION (researcher, 2026-12-12 13:02; see DECISION_LOG.md): the spec's 80 all-trap Eval-Custom items were not
    built. The data has 78 items: 6 with trap_sql, 28 banking items with two witness DBs, 50 telecom items without witnesses.
    The separation check below is unchanged but runs on every trap item; W-EX@1 and the collision gap are reported on the
    28 witnessed items only, and all Eval-Custom findings stay exploratory.
    """
    eval_custom_path = DATA_DIR / "eval_custom.jsonl"
    if not eval_custom_path.exists():
        pytest.skip("eval_custom.jsonl not generated yet (Block 1).")

    backend = SingleDBSQLiteBackend(timeout_s=2.0, max_rows=10_000)
    rows = load_split(CFG, "eval_custom.jsonl")   # resolves db paths
    traps = [r for r in rows if r.get("trap_sql")]
    witnessed = [r for r in rows if r.get("witness_db_paths")]
    assert len(traps) >= 6, f"Expected at least 6 trap items, found {len(traps)}"
    assert len(witnessed) >= 28 and all(len(r["witness_db_paths"]) == 2 for r in witnessed), "Witness DBs missing"

    for row in traps:
        base_match = backend.results_match(row["db_path"], row["gold_sql"], row["trap_sql"])
        assert base_match, f"Item {row['id']}: trap_sql did not collide on primary DB."

        witness_separated = any(
            not backend.results_match(w_db, row["gold_sql"], row["trap_sql"])
            for w_db in row["witness_db_paths"]
        )
        assert witness_separated, f"Item {row['id']}: witnesses failed to separate gold vs trap."


# =====================================================================
# GATE 1: REWARD BOUNDS, CTE SAFETY, GOLD PASS RATE & SANDBOX SPEED
# =====================================================================
def test_gate1_anti_hacking_partial_credit_cap():
    """Non-matching SQL must NEVER exceed 0.25 total reward (preserving 4x bound vs 1.00 exec match)."""
    ddl_schema = {
        "customers": {"customer_id": "INT", "name": "TEXT"},
        "accounts": {"account_id": "INT", "customer_id": "INT", "dpd": "INT"},
    }
    join_graph = {("accounts.customer_id", "customers.customer_id")}


    valid_format_and_plan = (
        "<plan>\n"
        "tables: customers, accounts\n"
        "joins: accounts.customer_id = customers.customer_id\n"
        "grain: COUNT(DISTINCT customers.customer_id)\n"
        "filters: accounts.dpd >= 30\n"
        "</plan>\n"
        "```sql\n"
        "SELECT COUNT(DISTINCT c.customer_id) FROM customers c "
        "JOIN accounts a ON a.customer_id = c.customer_id WHERE a.dpd >= 30;\n"
        "```"
    )
    r_fmt, r_plan, _ = score_plan(valid_format_and_plan, ddl_schema, join_graph)
    # Simulate valid-but-wrong SQL execution (r_exec = 0.05)
    total_wrong = r_fmt + r_plan + 0.05
    assert r_fmt == pytest.approx(0.05)
    assert r_plan == pytest.approx(0.15)
    assert total_wrong <= 0.25 + 1e-9, f"Partial credit cap violated: {total_wrong} > 0.25"


def test_gate1_cte_and_alias_no_false_penalty():
    """sqlglot.qualify must resolve CTEs and aliases so valid advanced SQL gets full 0.15 R_plan."""
    ddl_schema = {
        "customers": {"customer_id": "INT", "segment": "TEXT"},
        "accounts": {"account_id": "INT", "customer_id": "INT", "dpd": "INT"},
    }
    join_graph = {("accounts.customer_id", "customers.customer_id")}

    cte_completion = (
        "<plan>\n"
        "tables: customers, accounts\n"
        "joins: accounts.customer_id = customers.customer_id\n"
        "grain: COUNT(DISTINCT customers.customer_id)\n"
        "filters: accounts.dpd >= 30\n"
        "</plan>\n"
        "```sql\n"
        "WITH overdue AS (\n"
        "  SELECT a.customer_id FROM accounts AS a WHERE a.dpd >= 30\n"
        ")\n"
        "SELECT COUNT(DISTINCT c.customer_id)\n"
        "FROM customers AS c\n"
        "JOIN overdue AS o ON o.customer_id = c.customer_id;\n"
        "```"
    )
    r_fmt, r_plan, details = score_plan(cte_completion, ddl_schema, join_graph)
    assert r_fmt == pytest.approx(0.05)
    assert r_plan == pytest.approx(0.15), f"CTE falsely penalized: {details}"


def test_gate1_gold_plan_scoring_rate():
    """At least 95% of gold SFT traces (BIRD and Custom separately) must earn full 0.15 R_plan."""
    sft_path = DATA_DIR / "sft_train.jsonl"
    if not sft_path.exists():
        pytest.skip("sft_train.jsonl not generated yet (Block 1).")

    by_source = {"bird": [], "custom": []}

    for line in sft_path.read_text().splitlines():
        row = json.loads(line)
        _, r_plan, _ = score_plan(row["gold_completion"], row["ddl_schema"], row["join_graph"])
        by_source[row["source"]].append(r_plan >= 0.149)

    for src, passes in by_source.items():
        if passes:
            rate = sum(passes) / len(passes)
            assert rate >= 0.95, f"Gold plan pass rate for {src} is {rate:.1%} (< 95% Gate 1)."


def test_gate1_sandbox_100_rollout_throughput(tmp_path):
    """100 rollouts including 10 runaway CROSS JOINs must finish in < 4.0s wall-clock."""
    import sqlite3

    db_file = tmp_path / "stress.sqlite"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?, ?)", [(i, i % 10) for i in range(1, 400)])
    conn.commit()
    conn.close()

    backend = SingleDBSQLiteBackend(timeout_s=0.5, max_rows=10_000, workers=8)
    gold_sql = "SELECT COUNT(*) FROM t WHERE v = 1"
    good_sql = "SELECT COUNT(*) FROM t WHERE v = 1"
    # 4-way cross join (400^4 = 25.6B rows) forces timeout
    bomb_sql = "SELECT COUNT(*) FROM t a CROSS JOIN t b CROSS JOIN t c CROSS JOIN t d"

    jobs = [
        (str(db_file), gold_sql, bomb_sql if i < 10 else good_sql)
        for i in range(100)
    ]

    t0 = time.perf_counter()
    scores = backend.score_batch(jobs)
    elapsed = time.perf_counter() - t0

    assert len(scores) == 100
    assert all(s == 0.0 for s in scores[:10]), "Runaway CROSS JOINs must score 0.0."
    assert all(s == 1.0 for s in scores[10:]), "Valid queries must score 1.0."
    assert elapsed < 4.0, f"100-rollout throughput too slow: {elapsed:.2f}s (limit 4.0s)."