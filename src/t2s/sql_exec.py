"""Read-only SQLite sandbox: hard timeout, row cap, multiset comparison, parallel batch scoring.

ExecutionBackend is the Phase 2 plug-in point: a WitnessVerifierBackend only needs score_batch().
"""
from __future__ import annotations

import hashlib
import math
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, Protocol

import sqlglot


class ExecutionBackend(Protocol):
    def score_batch(self, jobs: list[tuple[str, str, str]], weights: dict | None = None) -> list[float]:
        """(db_path, gold_sql, candidate_sql) -> R_exec: weights exec_match / exec_runs / 0 (configs/base.yaml)."""
        ...


def _norm(v: Any) -> Any:
    if isinstance(v, float):
        return str(v) if math.isnan(v) or math.isinf(v) else round(v, 4)
    return v


def run_sql(db_path: str, sql: str, timeout_s: float = 2.0, max_rows: int = 10_000):
    """Returns (status, rows). status: ok | timeout | row_cap | error:<msg>."""
    deadline = time.monotonic() + timeout_s
    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout_s, check_same_thread=False)
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 5000)
        rows = conn.execute(sql).fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            return "row_cap", None
        return "ok", [tuple(_norm(c) for c in r) for r in rows]
    except sqlite3.OperationalError as e:
        return ("timeout" if "interrupted" in str(e).lower() else f"error:{e}"), None
    except Exception as e:  # noqa: BLE001 - any failure of model SQL is just a failed rollout
        return f"error:{type(e).__name__}", None
    finally:
        if conn is not None:
            conn.close()


@lru_cache(maxsize=4096)
def _gold(db_path: str, sql: str, timeout_s: float, max_rows: int):
    return run_sql(db_path, sql, timeout_s, max_rows)


def result_hash(rows) -> str:
    """Identity of a result table for voting: same rows (any order, duplicates counted) -> same hash."""
    return hashlib.sha1(repr(sorted(map(repr, rows))).encode()).hexdigest()[:16]


def soft_f1(pred_rows, gold_rows) -> float:
    """BIRD Mini-Dev Soft-F1 (as in its reference code): de-duplicate rows, align them by position, count cells shared
    by the aligned rows (any column order); extra or missing rows count fully against precision or recall."""
    if not pred_rows and not gold_rows:
        return 1.0
    pred, gold = list(dict.fromkeys(pred_rows or [])), list(dict.fromkeys(gold_rows or []))
    tp = fp = fn = 0.0
    for i, g in enumerate(gold):
        if i >= len(pred):
            fn += 1
            continue
        p, width = pred[i], max(len(g), 1)
        tp += sum(v in g for v in p) / width
        fp += sum(v not in g for v in p) / width
        fn += sum(v not in p for v in g) / width
    fp += max(len(pred) - len(gold), 0)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def mean_runtime(db_path: str, sql: str, repeats: int, timeout_s: float) -> float | None:
    """Average wall time over `repeats` runs (after one warm-up run), or None if it fails."""
    times = []
    for i in range(repeats + 1):
        t = time.perf_counter()
        status, _ = run_sql(db_path, sql, timeout_s, 10**9)
        if status != "ok":
            return None
        if i:
            times.append(time.perf_counter() - t)
    return sum(times) / len(times)


def has_order_by(sql: str) -> bool:
    try:
        return sqlglot.parse_one(sql, read="sqlite").args.get("order") is not None
    except Exception:  # noqa: BLE001
        return False


def same_result(gold_rows, cand_rows, ordered: bool) -> bool:
    return gold_rows == cand_rows if ordered else Counter(gold_rows) == Counter(cand_rows)


class SingleDBSQLiteBackend:
    """Phase 1 backend: one database snapshot per question."""

    def __init__(self, timeout_s: float = 2.0, max_rows: int = 10_000, workers: int = 8, gold_timeout_s: float = 10.0, **_):
        self.timeout_s, self.max_rows, self.workers, self.gold_timeout_s = timeout_s, max_rows, workers, gold_timeout_s

    def execute(self, db_path: str, gold_sql: str, cand_sql: str) -> dict:
        """Full detail for evaluation: status, bag match and set match (official BIRD EX)."""
        fail = {"match": False, "set_match": False, "soft_f1": 0.0, "result_hash": None}
        if not cand_sql or not cand_sql.strip():
            return {"status": "empty", **fail}
        status, cand = run_sql(db_path, cand_sql, self.timeout_s, self.max_rows)
        if status != "ok":
            return {"status": status, **fail}
        # Gold SQL is trusted: give it a longer limit so a cold-cache first run never fails a whole item.
        g_status, gold = _gold(db_path, gold_sql, max(self.timeout_s, self.gold_timeout_s), self.max_rows)
        if g_status != "ok":
            return {"status": "gold_failed", **fail, "result_hash": result_hash(cand)}
        return {
            "status": "ok",
            "match": same_result(gold, cand, has_order_by(gold_sql)),
            "set_match": set(gold) == set(cand),
            "soft_f1": soft_f1(cand, gold),
            "result_hash": result_hash(cand),
        }

    def time_ratio(self, db_path: str, gold_sql: str, cand_sql: str, repeats: int) -> float | None:
        """Gold runtime / predicted runtime (> 1 means the prediction is faster). For R-VES."""
        g = mean_runtime(db_path, gold_sql, repeats, max(self.timeout_s, self.gold_timeout_s))
        c = mean_runtime(db_path, cand_sql, repeats, self.timeout_s)
        return g / c if g and c else None

    def results_match(self, db_path: str, sql_a: str, sql_b: str) -> bool:
        return self.execute(db_path, sql_a, sql_b)["match"]

    def score_batch(self, jobs: list[tuple[str, str, str]], weights: dict | None = None) -> list[float]:
        # Threads, not processes: forking a CUDA/vLLM process can hang, and sqlite3 releases the GIL.
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            results = list(pool.map(lambda j: self.execute(*j), jobs))
        w = weights or {"exec_match": 1.0, "exec_runs": 0.05}
        return [w["exec_match"] if r["match"] else (w["exec_runs"] if r["status"] == "ok" else 0.0) for r in results]
