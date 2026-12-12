"""YAML config loading: `inherit:` chains, overlay files (-o) and dotted overrides (--set a.b=c)."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _read(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = cfg.pop("inherit", None)
    return _merge(_read(path.parent / parent), cfg) if parent else cfg


def _fill(obj, ctx: dict):
    """Replace {base}, {checkpoints}, ... placeholders inside every string."""
    if isinstance(obj, dict):
        return {k: _fill(v, ctx) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fill(v, ctx) for v in obj]
    if isinstance(obj, str):
        for k, v in ctx.items():
            obj = obj.replace("{" + k + "}", str(v))
    return obj


def load_config(path: str, overlays: list[str] | None = None, sets: list[str] | None = None) -> dict:
    cfg = _read(Path(path))
    for o in overlays or []:
        cfg = _merge(cfg, yaml.safe_load(Path(o).read_text(encoding="utf-8")) or {})
    for s in sets or []:
        key, val = s.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    base, run = cfg["model"]["base"], str(cfg.get("run_id", "manual"))
    cfg["run_id"] = run
    ctx = {"base": base, "run": run,
           **{k: str(v).replace("{base}", base).replace("{run}", run) for k, v in cfg["paths"].items()}}
    return _fill(cfg, ctx)


def cli(description: str, default_config: str, extra=None, lock_model: bool = False) -> tuple[dict, argparse.Namespace]:
    """Standard CLI for every script: -c config, -o overlay (repeatable), --set key=value (repeatable), --force.
    Every step skips work that is already finished; --force redoes it (the old output is kept, renamed)."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("-c", "--config", default=default_config)
    ap.add_argument("-o", "--overlay", action="append", default=[], help="extra YAML merged on top")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. --set grpo.max_steps=25")
    ap.add_argument("--force", action="store_true", help="redo this step even if its output exists")
    if extra:
        extra(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.overlay, args.set)
    if lock_model:
        from .checkpoints import model_lock
        model_lock(cfg)
    return cfg, args
