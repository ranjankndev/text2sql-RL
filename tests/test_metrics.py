"""New evaluation metrics, checked on hand-computed cases: Soft-F1, R-VES, schema linking, maj@k / pass@k."""
import json
import sqlite3
from pathlib import Path

from t2s.metrics import _pr, aggregate, r_ves_reward, score_item
from t2s.plan_verifier import schema_items
from t2s.sql_exec import SingleDBSQLiteBackend, result_hash, soft_f1

ROOT = Path(__file__).resolve().parents[1]
BINS = [[2.0, 1.25], [1.0, 1.0], [0.5, 0.75], [0.25, 0.5], [0.0, 0.25]]
SCHEMA = {"customers": {"customer_id": "INT", "name": "TEXT"}, "accounts": {"account_id": "INT", "customer_id": "INT", "dpd": "INT"}}


def test_soft_f1_hand_computed():
    assert soft_f1([(1, "a")], [(1, "a")]) == 1.0
    assert soft_f1([], []) == 1.0
    assert soft_f1([(9,)], [(1,)]) == 0.0
    # one of two cells right in the only row: P = R = 0.5
    assert abs(soft_f1([(1, "x")], [(1, "a")]) - 0.5) < 1e-9
    # all gold rows right plus one extra predicted row: P = 2/3, R = 1 -> F1 = 0.8
    assert abs(soft_f1([(1,), (2,), (3,)], [(1,), (2,)]) - 0.8) < 1e-9
    # duplicates are ignored, column order is not
    assert soft_f1([("a", 1), ("a", 1)], [(1, "a")]) == 1.0


def test_r_ves_bins():
    assert r_ves_reward(3.0, BINS) == 1.25 and r_ves_reward(1.0, BINS) == 1.0 and r_ves_reward(0.6, BINS) == 0.75
    assert r_ves_reward(0.3, BINS) == 0.5 and r_ves_reward(0.1, BINS) == 0.25 and r_ves_reward(None, BINS) == 0.0


def test_result_hash_ignores_row_order_but_not_duplicates():
    assert result_hash([(1,), (2,)]) == result_hash([(2,), (1,)])
    assert result_hash([(1,), (1,)]) != result_hash([(1,)])


def test_schema_items_resolve_aliases_and_skip_ctes():
    t, c = schema_items("WITH x AS (SELECT customer_id FROM accounts WHERE dpd > 30) "
                        "SELECT c.name FROM customers c JOIN x ON x.customer_id = c.customer_id", SCHEMA)
    assert t == {"accounts", "customers"}
    assert {"customers.name", "customers.customer_id", "accounts.dpd"} <= c and not any(i.startswith("x.") for i in c)
    assert schema_items("NOT SQL", SCHEMA) == (set(), set())
    assert _pr({"a", "b"}, {"a"}) == (0.5, 1.0) and _pr(set(), {"a"}) == (0.0, 0.0)


def _db(tmp_path):
    p = tmp_path / "b.sqlite"
    con = sqlite3.connect(p)
    con.executescript("CREATE TABLE customers(customer_id INT, name TEXT); CREATE TABLE accounts(account_id INT, customer_id INT, dpd INT);"
                      "INSERT INTO customers VALUES (1,'a'),(2,'b'); INSERT INTO accounts VALUES (1,1,40),(2,1,50),(3,2,0);")
    con.commit()
    con.close()
    return str(p)


def test_score_item_reports_all_new_fields(tmp_path):
    db = _db(tmp_path)
    row = {"id": "q1", "db_path": db, "ddl_schema": json.dumps(SCHEMA), "join_graph": [],
           "gold_sql": "SELECT DISTINCT c.name FROM customers c JOIN accounts a ON a.customer_id = c.customer_id WHERE a.dpd >= 30"}
    good = ("<plan>\ntables: customers, accounts\njoins: accounts.customer_id = customers.customer_id\ngrain: ROW\n"
            "filters: accounts.dpd >= 30\n</plan>\n```sql\n" + row["gold_sql"] + "\n```")
    r = score_item(row, good, SingleDBSQLiteBackend(), {"repeats": 2, "bins": BINS})
    assert r["ex"] and r["soft_f1"] == 1.0 and r["table_p"] == r["table_r"] == 1.0
    assert r["time_ratio"] is not None and r["r_ves"] in {b for _, b in BINS}
    wrong = good.replace("SELECT DISTINCT c.name FROM customers c JOIN accounts a ON a.customer_id = c.customer_id WHERE a.dpd >= 30",
                         "SELECT name FROM customers")
    w = score_item(row, wrong, SingleDBSQLiteBackend(), {"repeats": 2, "bins": BINS})
    assert not w["ex"] and w["r_ves"] == 0.0 and w["table_p"] == 1.0 and w["table_r"] == 0.5 and 0 < w["soft_f1"] < 1
    m = aggregate([r, w])
    assert m["ex"] == 50.0 and "r_ves" in m and "soft_f1" in m and m["table_recall"] == 75.0


def test_majority_vote_and_pass_at_k():
    from t2s.metrics import summarize_votes, vote
    s = lambda i, h, ex: {"id": "q", "sample": i, "result_hash": h, "ex": ex}  # noqa: E731
    samples = [s(0, "B", False), s(1, "A", True), s(2, "A", True), s(3, "B", False), s(4, "A", True),
               s(5, None, False), s(6, "C", False), s(7, "A", True)]
    assert vote(samples, 1) == (False, False)        # greedy-like: first sample wrong
    assert vote(samples, 4) == (False, True)         # 2-2 tie between B and A -> earliest (B) wins; pass@4 true
    assert vote(samples, 8) == (True, True)          # A has 4 of 8 -> correct
    assert vote([s(0, None, False)], 8) == (False, False)   # nothing executed
    out = summarize_votes(samples, [1, 4, 8])
    assert out["maj@8"] == 100.0 and out["maj@4"] == 0.0 and out["pass@4"] == 100.0 and out["n_items"] == 1


def test_mcnemar_ci_paired_difference():
    from t2s.metrics import mcnemar
    a = {f"q{i}": i < 40 for i in range(119)}             # Arm 2 right on q0..q39
    b = {f"q{i}": 5 <= i < 55 for i in range(119)}        # Arm 3 loses 5, gains 15
    m = mcnemar(a, b)
    assert (m["only_treat"], m["only_base"], m["delta_pp"]) == (15, 5, 8.4)
    lo, hi = m["ci95_pp"]
    assert lo < m["delta_pp"] < hi and lo > 0 and hi < 20    # clearly positive, sensible width
    same = mcnemar(a, a)
    assert same["delta_pp"] == 0 and same["ci95_pp"][0] < 0 < same["ci95_pp"][1] and same["p_value"] == 1.0
