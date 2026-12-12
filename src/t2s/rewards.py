"""The single scalar GRPO reward: R_format + R_plan + R_exec (Arm 3) or R_format + R_exec (Arm 2).

One wrapper function (not a list) so TRL cannot re-normalise the sub-rewards against each other.
Sub-rewards are logged through TRL's `log_metric` hook, so they show up next to `reward` and `kl`.
"""
from __future__ import annotations

from .plan_verifier import extract_plan_and_sql, score_plan
from .sql_exec import ExecutionBackend


def make_reward_fn(backend: ExecutionBackend, include_plan: bool, group_size: int, weights: dict | None = None):
    def total_reward(prompts, completions, db_path, gold_sql, ddl_schema, join_graph, **kw) -> list[float]:
        texts = [c[0]["content"] if isinstance(c, list) else str(c) for c in completions]
        fmt, plan, jobs = [], [], []
        for t, db, gold, ddl, jg in zip(texts, db_path, gold_sql, ddl_schema, join_graph):
            r_f, r_p, _ = score_plan(t, ddl, jg, weights)
            fmt.append(r_f)
            plan.append(r_p)
            jobs.append((db, gold, extract_plan_and_sql(t)[1] or ""))
        execs = backend.score_batch(jobs, weights)

        log = kw.get("log_metric")
        if log:
            n = len(texts)
            log("r_format", sum(fmt) / n)
            log("r_plan", sum(plan) / n)          # shadow-logged in Arm 2 to watch plan drift (H2)
            log("r_exec", sum(execs) / n)
            groups = [execs[i:i + group_size] for i in range(0, n, group_size)]
            log("exec_zero_std_frac", sum(len(set(g)) == 1 for g in groups) / max(len(groups), 1))

        return [f + (p if include_plan else 0.0) + e for f, p, e in zip(fmt, plan, execs)]

    return total_reward
