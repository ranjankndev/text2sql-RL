"""Reading JSONL splits and turning rows into chat prompts (thinking mode always off)."""
from __future__ import annotations

import json
from pathlib import Path


def load_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows[:limit] if limit else rows


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    """Atomic: written to <path>.tmp and renamed, so a crash never leaves a truncated file behind."""
    from .checkpoints import atomic_write_text
    atomic_write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def split_path(cfg: dict, name: str) -> Path:
    """A bare file name lives in paths.data_dir; anything with a folder is used as given."""
    p = Path(name)
    return p if len(p.parts) > 1 else Path(cfg["paths"]["data_dir"]) / p


def load_split(cfg: dict, name: str, limit: int | None = None) -> list[dict]:
    """Load a split and make db_path / witness_db_paths usable from the script/ folder."""
    root = Path(cfg["paths"].get("db_root", "."))
    fix = lambda p: p if Path(p).is_absolute() else str(root / p)  # noqa: E731
    rows = load_jsonl(split_path(cfg, name), limit)
    for r in rows:
        r["db_path"] = fix(r["db_path"])
        if r.get("witness_db_paths"):
            r["witness_db_paths"] = [fix(p) for p in r["witness_db_paths"]]
    return rows


def build_messages(row: dict, cfg: dict, one_shot: bool = False) -> list[dict]:
    """Use the row's own `messages` if present, else system prompt + schema + question."""
    if "messages" in row:
        msgs = [m for m in row["messages"] if m["role"] != "assistant"]
    else:
        user = f"Schema:\n{row['schema_text']}\n"
        if row.get("evidence"):
            user += f"Hint: {row['evidence']}\n"
        user += f"Question: {row['question']}"
        msgs = [{"role": "system", "content": cfg["prompt"]["system"]}, {"role": "user", "content": user}]
    if one_shot:
        ex = cfg["prompt"]["one_shot"]
        shot = [{"role": "user", "content": ex["user"]}, {"role": "assistant", "content": ex["assistant"]}]
        i = 1 if msgs and msgs[0]["role"] == "system" else 0
        msgs = msgs[:i] + shot + msgs[i:]
    return msgs


def render_prompt(row: dict, tokenizer, cfg: dict, one_shot: bool = False) -> str:
    return tokenizer.apply_chat_template(
        build_messages(row, cfg, one_shot), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def as_schema(ddl_schema) -> dict:
    """ddl_schema is stored as a JSON string so Hugging Face Datasets does not merge schemas across rows."""
    return json.loads(ddl_schema) if isinstance(ddl_schema, str) else ddl_schema


def as_join_graph(join_graph) -> set[tuple[str, str]]:
    if isinstance(join_graph, str):
        join_graph = json.loads(join_graph)
    return {tuple(p) for p in (join_graph or [])}
