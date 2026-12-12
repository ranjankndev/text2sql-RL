"""Crash-safety helpers (standard library only, unit-tested without a GPU).

- A checkpoint is complete only if its trainer_state.json parses: transformers writes that file last.
- Outputs are written to <name>.tmp and renamed, so a crash never leaves a half-written file that looks finished.
- Nothing is deleted on a resume: unusable checkpoints are moved into a side folder.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

_RE = re.compile(r"^checkpoint-(\d+)$")


def step_of(path) -> int | None:
    m = _RE.match(Path(path).name)
    return int(m.group(1)) if m else None


def checkpoints(run_dir) -> list[Path]:
    d = Path(run_dir)
    if not d.is_dir():
        return []
    return sorted((p for p in d.iterdir() if p.is_dir() and step_of(p) is not None), key=step_of)


def is_complete(ckpt) -> bool:
    try:
        json.loads((Path(ckpt) / "trainer_state.json").read_text())
        return True
    except (OSError, ValueError):
        return False


def set_aside(path, folder: str) -> Path:
    """Move a checkpoint into <run_dir>/<folder>/ (never delete what a resume decides not to use)."""
    p = Path(path)
    dest = p.parent / folder
    dest.mkdir(exist_ok=True)
    target = dest / p.name
    if target.exists():
        target = dest / f"{p.name}.{int(time.time())}"
    shutil.move(str(p), str(target))
    return target


def last_complete_checkpoint(run_dir) -> Path | None:
    """Newest complete checkpoint. Incomplete ones (cut off mid-save) are moved to <run_dir>/incomplete/."""
    for p in checkpoints(run_dir):
        if not is_complete(p):
            print(f"[resume] {p.name} is incomplete (no trainer_state.json); moved to incomplete/")
            set_aside(p, "incomplete")
    done = checkpoints(run_dir)
    return done[-1] if done else None


def discard_after(run_dir, step: int) -> None:
    """Resuming from an earlier step: move later checkpoints to discarded/ so they cannot be mixed in."""
    for p in checkpoints(run_dir):
        if step_of(p) > step:
            print(f"[resume] {p.name} is after step {step}; moved to discarded/")
            set_aside(p, "discarded")


def prune(run_dir, keep_steps, keep_last: int = 2) -> list[Path]:
    """Delete complete checkpoints that are neither evaluation steps nor among the newest `keep_last`."""
    done = [p for p in checkpoints(run_dir) if is_complete(p)]
    newest = set(done[-keep_last:]) if keep_last > 0 else set()
    removed = [p for p in done if step_of(p) not in set(keep_steps) and p not in newest]
    for p in removed:
        shutil.rmtree(p, ignore_errors=True)
    return removed


def atomic_write_text(path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def fresh_tmp_dir(final) -> Path:
    """Empty <final>.tmp folder to save into; call finalize_dir once the save has finished."""
    tmp = Path(final).with_name(Path(final).name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    return tmp


def finalize_dir(tmp, final) -> None:
    final = Path(final)
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)


def move_run_aside(run_dir) -> Path | None:
    """--force: keep the old run for reference instead of deleting it."""
    d = Path(run_dir)
    if not d.exists():
        return None
    target = d.with_name(f"{d.name}.replaced-{time.strftime('%Y%m%d_%H%M%S')}")
    shutil.move(str(d), str(target))
    print(f"[force] previous {d.name} moved to {target.name}")
    return target


def sha256_files(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(map(Path, paths)):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def model_lock(cfg: dict) -> None:
    """All outputs of one run must come from one base model. The first stage records it; later stages must match."""
    lock = Path(cfg["paths"]["checkpoints"]).parent / "MODEL_LOCK.txt"
    base = cfg["model"]["base"]
    if lock.exists():
        locked = lock.read_text(encoding="utf-8").strip()
        if locked != base:
            raise SystemExit(f"This run is locked to {locked} ({lock}). Asked for {base}. To switch models, move "
                             f"{lock.parent} and {cfg['paths']['results']} aside first, so results never mix.")
    else:
        atomic_write_text(lock, base + "\n")


def choose_start(run_dir, resume="auto") -> Path | None:
    """Where a GRPO run starts. auto: last complete checkpoint, but never after a KL stop; none: start over
    (old checkpoints kept in discarded/); a path: that checkpoint, with later ones moved to discarded/."""
    out, marker = Path(run_dir), Path(run_dir) / "KL_STOPPED"
    if resume == "auto":
        if marker.exists():
            raise SystemExit(f"{marker.read_text().strip()}. Not resuming automatically from a diverged run. Choose the "
                             f"last clean checkpoint in {out} and run again with --set resume=<path to checkpoint-N>.")
        return last_complete_checkpoint(out)
    if resume in (None, "none"):
        discard_after(out, -1)
        return None
    ckpt = Path(resume)
    if not is_complete(ckpt):
        raise SystemExit(f"{ckpt} is not a complete checkpoint (no readable trainer_state.json).")
    discard_after(out, step_of(ckpt))
    if marker.exists():
        marker.rename(out / "KL_STOPPED.handled")
    return ckpt


def git_state(folder=".") -> dict | None:
    """Commit of the code that produced a result, and whether it had uncommitted changes. None outside a git repo."""
    def git(*a):
        return subprocess.run(["git", "-C", str(folder), *a], capture_output=True, text=True, timeout=10)
    try:
        head = git("rev-parse", "HEAD")
        if head.returncode != 0:
            return None
        return {"commit": head.stdout.strip(), "dirty": bool(git("status", "--porcelain", "--untracked-files=no").stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return None
