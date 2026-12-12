"""CPU checks for the plumbing (no model needed): configs, reward wrapper, scoring and the McNemar test."""
import json
import sqlite3
from pathlib import Path

from t2s.config import load_config
from t2s.evaluation import resolve_target
from t2s.metrics import aggregate, mcnemar, score_item
from t2s.rewards import make_reward_fn
from t2s.sql_exec import SingleDBSQLiteBackend

ROOT = Path(__file__).resolve().parents[1]
GOOD = ("<plan>\ntables: customers, accounts\njoins: accounts.customer_id = customers.customer_id\n"
        "grain: COUNT(DISTINCT customers.customer_id)\nfilters: accounts.dpd >= 30\n</plan>\n```sql\n"
        "SELECT COUNT(DISTINCT c.customer_id) FROM customers c JOIN accounts a ON a.customer_id = c.customer_id "
        "WHERE a.dpd >= 30;\n```")
WRONG = GOOD.replace(">= 30;", ">= 0;")
SCHEMA = json.dumps({"customers": {"customer_id": "INT", "name": "TEXT"},
                     "accounts": {"account_id": "INT", "customer_id": "INT", "dpd": "INT"}})
JG = [["accounts.customer_id", "customers.customer_id"]]


def _db(tmp_path):
    p = tmp_path / "bank.sqlite"
    c = sqlite3.connect(p)
    c.executescript("CREATE TABLE customers(customer_id INT, name TEXT); CREATE TABLE accounts(account_id INT, customer_id INT, dpd INT);"
                    "INSERT INTO customers VALUES (1,'a'),(2,'b'); INSERT INTO accounts VALUES (1,1,40),(2,1,50),(3,2,0);")
    c.commit()
    c.close()
    return str(p)


def test_reward_weights_single_source():
    """The run always passes configs/base.yaml weights; library defaults (used by the locked gate tests) must match."""
    from t2s.plan_verifier import DEFAULT_WEIGHTS
    assert load_config(ROOT / "configs/base.yaml")["reward_weights"] == DEFAULT_WEIGHTS


def test_configs_resolve():
    a2 = load_config(ROOT / "configs/grpo_arm2.yaml")
    a3 = load_config(ROOT / "configs/grpo_arm3.yaml")
    assert a2["model"]["init"] == "runs/manual/checkpoints/arm1_sft/merged"
    assert a2["reward"]["include_plan"] is False and a3["reward"]["include_plan"] is True
    # The ablation: the two arms differ only in run_name and include_plan.
    a2.pop("run_name"), a3.pop("run_name"), a2["reward"].pop("include_plan"), a3["reward"].pop("include_plan")
    assert a2 == a3
    dry = load_config(ROOT / "configs/grpo_arm3.yaml", [ROOT / "configs/overlays/dry_run.yaml"])
    assert dry["model"]["init"].startswith("runs/manual/") and dry["grpo"]["max_steps"] == 6
    ev = load_config(ROOT / "configs/eval.yaml")
    t = resolve_target(ev, "arm3_s150")
    assert t["adapter"].replace("\\", "/") == "runs/manual/checkpoints/arm3_grpo_plan/checkpoint-150"
    assert resolve_target(ev, "arm0")["one_shot"] is True


def test_reward_wrapper_arms(tmp_path):
    db, gold = _db(tmp_path), "SELECT COUNT(DISTINCT customer_id) FROM accounts WHERE dpd >= 30"
    logged = {}
    kw = dict(db_path=[db] * 4, gold_sql=[gold] * 4, ddl_schema=[SCHEMA] * 4, join_graph=[json.dumps(JG)] * 4,
              log_metric=lambda k, v: logged.__setitem__(k, v))
    comps = [GOOD, WRONG, "no answer", GOOD]
    arm3 = make_reward_fn(SingleDBSQLiteBackend(), True, 2)(None, comps, **kw)
    arm2 = make_reward_fn(SingleDBSQLiteBackend(), False, 2)(None, comps, **kw)
    assert arm3 == [1.2, 0.25, 0.0, 1.2]
    assert arm2 == [1.05, 0.1, 0.0, 1.05]
    assert set(logged) == {"r_format", "r_plan", "r_exec", "exec_zero_std_frac"}


def test_scoring_and_mcnemar(tmp_path):
    db = _db(tmp_path)
    row = {"id": "x", "db_path": db, "gold_sql": "SELECT COUNT(DISTINCT customer_id) FROM accounts WHERE dpd >= 30",
           "ddl_schema": SCHEMA, "join_graph": JG, "witness_db_paths": [db]}
    b = SingleDBSQLiteBackend()
    preds = [score_item(row, GOOD, b), score_item(row, WRONG, b), score_item(row, "garbage", b)]
    assert [p["bucket"] for p in preds] == ["correct", "executes_but_wrong", "format_or_parse"]
    m = aggregate(preds)
    assert m["ex"] == 33.33 and m["wex"] == 33.33 and m["collision_gap_pp"] == 0
    r = mcnemar({str(i): False for i in range(6)}, {str(i): True for i in range(6)})
    assert r["only_treat"] == 6 and r["p_value"] == 0.0312
