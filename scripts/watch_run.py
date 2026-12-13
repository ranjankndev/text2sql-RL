"""Health report for a running (or finished) GRPO run: progress, ETA and every metric judged against the runbook's
healthy bands. Reads only files (trainer_state.json of the newest checkpoint, written every grpo.save_steps), so it is
safe to run at any time, also while training. No GPU needed.

    python scripts/watch_run.py                 # current full run, every GRPO arm in it
    python scripts/watch_run.py --sample        # current rehearsal
    python scripts/watch_run.py --run run_20261212_213000
From the laptop:  ssh -p <PORT> root@<HOST> "cd /workspace/script && python scripts/watch_run.py"
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t2s.checkpoints import checkpoints, is_complete, step_of  # noqa: E402
from t2s.config import load_config  # noqa: E402

def mean(xs):
    return sum(xs) / len(xs) if xs else None


def judge(arm: str, history: list, cfg: dict) -> list[tuple[str, str, str, str]]:
    """Rows (metric, start -> now, band, verdict). Bands come from the run's own config: monitor.* and guard.max_kl."""
    b, max_kl, step = cfg["monitor"], cfg["guard"]["max_kl"], history[-1]["step"] if history else 0
    up = lambda a, z: z > a + 0.005  # noqa: E731
    down = lambda a, z: z < a - 0.005  # noqa: E731
    flat = "WARN flat (note it, do not change settings)" if step >= b["flat_after_frac"] * cfg["grpo"]["max_steps"] else "early, wait"
    # (log key, label, band text, verdict(first, last, now)) -- first/last = mean of the first/last 3 logged values
    rules = [
        ("reward", "reward", "rising", lambda a, z, n: "OK rising" if up(a, z) else flat),
        ("r_exec", "r_exec (execution)", "rising", lambda a, z, n: "OK rising" if up(a, z) else ("WARN falling" if down(a, z) else flat)),
        ("r_format", "r_format", f">= {b['r_format_ok']}", lambda a, z, n: "OK" if n >= b["r_format_ok"] else
         ("WARN slipping" if n >= b["r_format_fail"] else "FAIL format breaking: read 5 completions")),
        ("r_plan", "r_plan (paid)" if "arm3" in arm else "r_plan (shadow, unpaid)", "rising" if "arm3" in arm else "watch",
         (lambda a, z, n: "OK rising" if up(a, z) else "WARN not rising") if "arm3" in arm else
         (lambda a, z, n: "finding: plan drift (H2)" if down(a, z) else "stable")),
        ("kl", "kl", f"< {max_kl}", lambda a, z, n: "OK" if n < b["kl_warn"] else ("WARN approaching limit" if n < max_kl else
         "FAIL above limit (KL guard stops at 2 in a row)")),
        ("completions/clipped_ratio", "answers cut at the length limit", f"< {b['clipped_ok']}", lambda a, z, n: "OK" if n < b["clipped_ok"]
         else ("WARN" if n <= b["clipped_fail"] else "FAIL inspect long answers")),
        ("exec_zero_std_frac", "groups with no signal", "info", lambda a, z, n: f"{n:.0%} of groups all-equal"),
        ("entropy", "entropy (exploration)", f"> {b['entropy_warn']:.0%} of start", lambda a, z, n: "OK" if z >= b["entropy_warn"] * a
         else ("WARN falling fast (collapse risk)" if z >= b["entropy_fail"] * a else "FAIL collapsed: model stopped exploring")),
        ("completions/mean_length", "mean answer length (tokens)", f"< {b['length_growth_warn']}x start, < {b['length_warn']}",
         lambda a, z, n: "FAIL near the length limit" if n >= b["length_fail"] else
         ("WARN growing (length hacking?)" if z > b["length_growth_warn"] * a or n >= b["length_warn"] else "OK")),
    ]
    rows = []
    for key, label, band, verdict in rules:
        vals = [h[key] for h in history if isinstance(h.get(key), (int, float))]
        if not vals:
            continue
        a, z = mean(vals[:3]), mean(vals[-3:])
        rows.append((label, f"{a:.3f} -> {z:.3f}", band, verdict(a, z, vals[-1]) if len(vals) >= 2 else "early, wait"))
    return rows


def report_arm(arm_dir: Path, cfg: dict) -> list[str]:
    lines, flags, max_steps = [], [], cfg["grpo"]["max_steps"]
    done = [c for c in checkpoints(arm_dir) if is_complete(c)]
    finished = (arm_dir / "final").exists()
    if not done:
        return [f"{arm_dir.name}: no checkpoint yet (first one at step {cfg['grpo']['save_steps']}). Check logs/ for errors."]
    last = done[-1]
    state = json.loads((last / "trainer_state.json").read_text())
    history = [h for h in state.get("log_history", []) if "step" in h]
    step = state.get("global_step", step_of(last))
    age = (time.time() - (last / "trainer_state.json").stat().st_mtime) / 60
    secs = None
    if len(done) >= 2:
        a, b = done[-2], done[-1]
        dt = (b / "trainer_state.json").stat().st_mtime - (a / "trainer_state.json").stat().st_mtime
        secs = dt / max(step_of(b) - step_of(a), 1) if dt > 0 else None
    stopped = (arm_dir / "KL_STOPPED").exists()
    status = "FINISHED" if finished else (f"STOPPED by KL guard near step {step}" if stopped
                                          else f"step {step}/{max_steps} ({100 * step / max_steps:.0f}%)")
    eta = f", about {(max_steps - step) * secs / 3600:.1f} h left" if secs and not finished and not stopped else ""
    speed = f", {secs:.0f} s/step" if secs else ""
    lines.append(f"{arm_dir.name}: {status}{speed}{eta}; last checkpoint {age:.0f} min ago")
    limit = cfg["monitor"]["step_seconds_limit"]
    if secs and secs > limit:
        flags.append(f"step time {secs:.0f} s > {limit} s")
    if not finished and not stopped and secs and age * 60 > cfg["monitor"]["stall_checkpoints"] * secs * cfg["grpo"]["save_steps"] + cfg["monitor"]["stall_grace_s"]:
        flags.append("no new checkpoint for much longer than expected: possibly stalled or crashed (pipeline.sh status)")
    if (arm_dir / "KL_STOPPED").exists():
        flags.append((arm_dir / "KL_STOPPED").read_text().strip() + " -> choose a clean checkpoint to resume")
    rows = judge(arm_dir.name, history, cfg)
    w = max((len(r[0]) for r in rows), default=10)
    for name, shown, band, verdict in rows:
        lines.append(f"   {name:<{w}}  {shown:>17}   band {band:<11}  {verdict}")
        if verdict.startswith(("WARN", "FAIL")):
            flags.append(f"{name}: {verdict}")
    lines.append("   verdict: " + ("HEALTHY" if not flags else "CHECK -> " + "; ".join(flags)))
    return lines


def heldout(run_dir: Path) -> list[str]:
    out = []
    for m in sorted((run_dir / "results").glob("*/*/metrics.json")):
        try:
            d = json.loads(m.read_text())
            extra = f", W-EX {d['wex']}" if d.get("wex") is not None else ""
            out.append(f"   {d['target']:<11} {d['split']:<12} EX@1 {d['ex']}{extra}, format ok {d['format_ok']}%")
        except (ValueError, KeyError):
            out.append(f"   (unreadable: {m})")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="")
    ap.add_argument("--sample", action="store_true")
    a = ap.parse_args()
    run = a.run or Path("runs/CURRENT_" + ("sample" if a.sample else "real")).read_text().strip()
    run_dir = Path("runs") / run
    print(f"Run runs/{run}   ({time.strftime('%Y-%m-%d %H:%M')})")
    arms = [d for d in sorted((run_dir / "checkpoints").glob("*")) if (d / "resolved_config.json").exists()
            and "grpo" in json.loads((d / "resolved_config.json").read_text())["config"]
            and not d.name.startswith("smoke")]
    if not arms:
        print("No GRPO run started yet in this run folder.")
    for arm in arms:
        try:
            cfg = json.loads((arm / "resolved_config.json").read_text())["config"]
            defaults = load_config(Path(__file__).resolve().parents[1] / "configs" / "grpo_arm3.yaml")
            for key in ("monitor", "guard"):          # runs recorded before a setting existed use today's defaults
                cfg[key] = {**defaults[key], **cfg.get(key, {})}
            print()
            print("\n".join(report_arm(arm, cfg)))
        except (OSError, ValueError, KeyError) as e:   # a checkpoint being written right now: report, do not crash
            print(f"\n{arm.name}: could not read yet ({type(e).__name__}); try again in a minute")
    h = heldout(run_dir)
    if h:
        print("\nHeld-out scores so far:")
        print("\n".join(h))


if __name__ == "__main__":
    main()
