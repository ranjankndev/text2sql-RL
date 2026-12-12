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

STEP_SECONDS_LIMIT = 75


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def series(history, key):
    return [(h["step"], h[key]) for h in history if key in h and isinstance(h[key], (int, float))]


def trend(vals, k=3):
    """Mean of the first k and last k logged values."""
    if len(vals) < 2:
        return None, None
    return mean([v for _, v in vals[:k]]), mean([v for _, v in vals[-k:]])


def judge(arm: str, history: list, max_steps: int) -> list[tuple[str, str, str, str]]:
    """Rows: (metric, start -> now, healthy band, verdict)."""
    rows, step = [], history[-1]["step"] if history else 0

    def row(key, label, band, rule):
        s = series(history, key)
        if not s:
            return
        first, last = trend(s)
        now = s[-1][1]
        shown = f"{first:.3f} -> {last:.3f}" if first is not None else f"{now:.3f}"
        rows.append((label, shown, band, rule(first, last, now)))

    rising = lambda a, b: a is not None and b > a + 0.005  # noqa: E731
    falling = lambda a, b: a is not None and b < a - 0.005  # noqa: E731
    row("reward", "reward", "rising", lambda a, b, n: "OK rising" if rising(a, b) else
        ("WARN flat (note it, do not change settings)" if step >= 75 else "early, wait"))
    row("r_exec", "r_exec (execution)", "rising", lambda a, b, n: "OK rising" if rising(a, b) else
        ("WARN falling" if falling(a, b) else ("WARN flat (note it, do not change settings)" if step >= 75 else "early, wait")))
    row("r_format", "r_format", "0.046-0.050", lambda a, b, n: "OK" if n >= 0.046 else
        ("WARN slipping" if n >= 0.042 else "FAIL format breaking: read 5 completions"))
    if "arm3" in arm:
        row("r_plan", "r_plan (paid)", "rising", lambda a, b, n: "OK rising" if rising(a, b) else "WARN not rising")
    else:
        row("r_plan", "r_plan (shadow, unpaid)", "watch", lambda a, b, n:
            "finding: plan drift (H2)" if falling(a, b) else "stable")
    row("kl", "kl", "< 0.15", lambda a, b, n: "OK" if n < 0.10 else ("WARN approaching limit" if n < 0.15 else
        "FAIL above limit (KL guard stops at 2 in a row)"))
    row("completions/clipped_ratio", "answers cut at 512 tokens", "< 0.05", lambda a, b, n: "OK" if n < 0.05 else
        ("WARN" if n <= 0.10 else "FAIL inspect long answers"))
    # Standard GRPO collapse / reward-hacking signals: entropy falling fast, answers growing without need.
    row("entropy", "entropy (exploration)", "> 50% of start", lambda a, b, n: "early, wait" if a is None else
        ("OK" if b >= 0.5 * a else ("WARN falling fast (collapse risk)" if b >= 0.3 * a else "FAIL collapsed: model stopped exploring")))
    row("completions/mean_length", "mean answer length (tokens)", "< 1.5x start, < 400", lambda a, b, n:
        "early, wait" if a is None else ("FAIL near the 512 limit" if n >= 450 else
        ("WARN growing (length hacking?)" if b > 1.5 * a or n >= 400 else "OK")))
    row("exec_zero_std_frac", "groups with no signal", "info", lambda a, b, n: f"{n:.0%} of groups all-equal")
    return rows


def report_arm(run_dir: Path, arm_dir: Path, max_steps: int) -> list[str]:
    lines, flags = [], []
    done = [c for c in checkpoints(arm_dir) if is_complete(c)]
    finished = (arm_dir / "final").exists()
    if not done:
        return [f"{arm_dir.name}: no checkpoint yet (first one at step 10). Check logs/ for errors."]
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
    if secs and secs > STEP_SECONDS_LIMIT:
        flags.append(f"step time {secs:.0f} s > {STEP_SECONDS_LIMIT} s")
    if not finished and not stopped and secs and age * 60 > 3 * secs * 10 + 600:
        flags.append("no new checkpoint for much longer than expected: possibly stalled or crashed (pipeline.sh status)")
    if (arm_dir / "KL_STOPPED").exists():
        flags.append((arm_dir / "KL_STOPPED").read_text().strip() + " -> choose a clean checkpoint to resume")
    rows = judge(arm_dir.name, history, max_steps)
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
    ap.add_argument("--max_steps", type=int, default=0, help="default: read from the run's resolved_config.json")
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
            print()
            print("\n".join(report_arm(run_dir, arm, a.max_steps or cfg["grpo"]["max_steps"])))
        except (OSError, ValueError, KeyError) as e:   # a checkpoint being written right now: report, do not crash
            print(f"\n{arm.name}: could not read yet ({type(e).__name__}); try again in a minute")
    h = heldout(run_dir)
    if h:
        print("\nHeld-out scores so far:")
        print("\n".join(h))


if __name__ == "__main__":
    main()
