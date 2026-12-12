# Dataset fixes — one pass

**Status: both required changes APPLIED 2026-12-12 12:55** via `dataset/combined/_build/fix_plans.py`; Gate 1 passes.

Audit of `dataset/combined` (built 2026-12-12 12:31), all 1,061 records in the four training/eval files, run with
`python scripts/audit_data.py` on a local-disk copy of the databases. Re-run the same command after the fix.

## What already passes (no change needed)

| Check | Result |
|---|---|
| Every `gold_completion` parses (4-key plan + one sql block, no `<think>`) | 1,061 / 1,061 |
| SQL inside `gold_completion` returns the same result as `gold_sql` | 1,061 / 1,061 |
| Assistant turn in `messages` equals `gold_completion` | all rows that have one |
| Gold runs, never empty / single NULL / lone 0 | 1,061 / 1,061 |
| Gold under 0.5 s when warm (local disk) | all; first cold runs up to 1.5 s, handled in code |
| Every `ddl_schema` table exists in its database; every `join_graph` column exists in `ddl_schema` | all |
| Banking witness DBs: gold runs and is non-degenerate on both | 28 / 28 |
| The 6 trap queries: collide on primary, separated by a witness | 6 / 6 |
| BIRD train vs eval databases shared; duplicate ids | 0; 0 |

## Required changes (2)

**1. Rewrite the `grain:` line of every gold plan** — 486 records need it (sft 72, grpo 345, eval_bird 60, eval_custom 8);
apply to all records so the style is uniform. Rule: grain = the aggregates of the outermost SELECT, aliases replaced by table
names, DISTINCT kept (`COUNT(DISTINCT customers.customer_id)`); `ROW` if the outer SELECT has no aggregate.
Write the new answer to `gold_completion` **and** to the assistant turn of `messages` (sft_train, all_records).
Why: SFT copies these answers and Arm 3 is rewarded for plans the verifier calls faithful; the two must share one definition.

**2. Add 7 undeclared key joins to `join_graph` for 3 eval databases** (eval_bird rows only; 17 records affected).
BIRD's dev schemas do not declare these as foreign keys and no training query uses these databases:

```python
EXTRA_JOINS = {
    "card_games": [["cards.setCode", "set_translations.setCode"], ["cards.setCode", "sets.code"]],
    "debit_card_specializing": [["customers.CustomerID", "transactions_1k.CustomerID"],
                                ["gasstations.GasStationID", "transactions_1k.GasStationID"],
                                ["products.ProductID", "transactions_1k.ProductID"],
                                ["transactions_1k.CustomerID", "yearmonth.CustomerID"]],
    "toxicology": [["atom.molecule_id", "bond.molecule_id"]],
}
```
Affects only the plan diagnostics on Eval-BIRD (EX@1 is unchanged). Without it a correct plan on these databases loses 0.05.

**Effect of both, measured on a copy:** full 0.15 plan reward on 1,061 / 1,061 gold records (every file, every domain).

### Drop-in for `_build` (uses the verifier's own function, so data and reward cannot drift apart)

```python
import sys
sys.path.insert(0, r"C:\projects\text2sql-RL\script\src")   # needs sqlglot
from t2s.plan_verifier import canonical_grain, extract_plan_and_sql

def fix_record(r: dict) -> dict:
    plan, sql = extract_plan_and_sql(r["gold_completion"])
    new = r["gold_completion"].replace(f"grain: {plan['grain']}", f"grain: {canonical_grain(sql, r['ddl_schema'])}", 1)
    r["gold_completion"] = new
    if r.get("messages") and r["messages"][-1]["role"] == "assistant":
        r["messages"][-1]["content"] = new
    if r.get("split") == "eval_bird":
        have = {tuple(sorted(map(str.lower, p))) for p in r["join_graph"]}
        r["join_graph"] += [p for p in EXTRA_JOINS.get(r["db_id"], []) if tuple(sorted(map(str.lower, p))) not in have]
    return r
```
Apply to every record of all five files (including `all_records.jsonl`), then regenerate `SHA256SUMS`.

## Optional (recommended, cheap)

- **State the grammar in the system prompt** (all rows). It currently says only "Emit a 4-line <plan> (tables, joins, grain,
  filters)". Suggested addition: `grain: aggregates of the final SELECT (keep DISTINCT) or ROW; joins: table.col = table.col; ... or NONE`.
  Helps Arm 0 (untrained, one-shot) and makes the rule explicit to the model.
- Nothing else in the data needs to change.

## Not dataset changes (for the record)

- **Gate 0 witness test**: 78 items / 6 traps vs spec 80 — decision pending (assumed: recorded deviation; see DECISION_LOG).
- **Long answers**: ~2 gold answers likely exceed 512 tokens (eval `arcwise_plat_arcwise_full_1482` ~565, grpo
  `bird_platinum_plat_train_340` ~520). Keep the 512 limit; check exact counts with `scripts/check_model.py`. If you want the eval
  item to be winnable, set `eval.max_tokens: 768` for all arms (fair, eval-only).
- **Slow cold gold queries**: fixed in code (gold SQL now gets a 10 s limit; model SQL keeps 2 s).
- **BIRD is 82% of the GRPO pool**: a design choice, not a defect.
