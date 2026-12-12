"""Crash and resume behaviour, simulated on disk (no GPU or model needed)."""
import json
import sys
import types
from pathlib import Path

import pytest

from t2s.checkpoints import (atomic_write_text, choose_start, finalize_dir, fresh_tmp_dir, last_complete_checkpoint,
                             model_lock, prune, sha256_files)
from t2s.config import load_config
from t2s.data import write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def ckpt(run, step, complete=True, state_text=None):
    """Mimic transformers: weights first, trainer_state.json last."""
    d = run / f"checkpoint-{step}"
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_text("w")
    if complete:
        (d / "trainer_state.json").write_text(state_text or json.dumps({"global_step": step}))
    return d


def names(run):
    return sorted(p.name for p in run.iterdir() if p.name.startswith("checkpoint-"))


def test_crash_mid_save_resumes_from_previous_complete(tmp_path):
    ckpt(tmp_path, 10), ckpt(tmp_path, 20), ckpt(tmp_path, 30, complete=False)        # died while saving step 30
    assert choose_start(tmp_path, "auto").name == "checkpoint-20"
    assert names(tmp_path) == ["checkpoint-10", "checkpoint-20"]
    assert (tmp_path / "incomplete" / "checkpoint-30").exists()                         # kept, not deleted


def test_truncated_trainer_state_counts_as_incomplete(tmp_path):
    ckpt(tmp_path, 10), ckpt(tmp_path, 20, state_text='{"global_st')
    assert last_complete_checkpoint(tmp_path).name == "checkpoint-10"


def test_fresh_run_has_nothing_to_resume(tmp_path):
    assert choose_start(tmp_path / "new_run", "auto") is None


def test_kl_stop_blocks_auto_resume_until_a_clean_checkpoint_is_chosen(tmp_path):
    for s in (10, 20, 30):
        ckpt(tmp_path, s)
    atomic_write_text(tmp_path / "KL_STOPPED", "KL guard: kl=0.31 > 0.15 twice, stopped at step 34")
    with pytest.raises(SystemExit, match="Not resuming automatically"):
        choose_start(tmp_path, "auto")
    start = choose_start(tmp_path, str(tmp_path / "checkpoint-20"))
    assert start.name == "checkpoint-20"
    assert names(tmp_path) == ["checkpoint-10", "checkpoint-20"]                        # 30 moved to discarded/
    assert (tmp_path / "discarded" / "checkpoint-30").exists()
    assert not (tmp_path / "KL_STOPPED").exists() and (tmp_path / "KL_STOPPED.handled").exists()


def test_explicit_resume_rejects_incomplete_checkpoint(tmp_path):
    ckpt(tmp_path, 10, complete=False)
    with pytest.raises(SystemExit, match="not a complete checkpoint"):
        choose_start(tmp_path, str(tmp_path / "checkpoint-10"))


def test_resume_none_starts_over_but_keeps_old_checkpoints(tmp_path):
    ckpt(tmp_path, 10)
    assert choose_start(tmp_path, "none") is None
    assert names(tmp_path) == [] and (tmp_path / "discarded" / "checkpoint-10").exists()


def test_prune_keeps_eval_steps_and_newest_two(tmp_path):
    for s in range(10, 160, 10):
        ckpt(tmp_path, s)
    prune(tmp_path, keep_steps=[50, 100, 150], keep_last=2)
    assert names(tmp_path) == ["checkpoint-100", "checkpoint-140", "checkpoint-150", "checkpoint-50"]


def test_prune_mid_run_keeps_latest_for_resume(tmp_path):
    for s in (10, 20, 30, 40):
        ckpt(tmp_path, s)
    prune(tmp_path, keep_steps=[50, 100, 150], keep_last=2)
    assert names(tmp_path) == ["checkpoint-30", "checkpoint-40"]


def test_atomic_writes_leave_no_partial_files(tmp_path):
    write_jsonl(tmp_path / "a.jsonl", [{"x": 1}, {"x": 2}])
    atomic_write_text(tmp_path / "m.json", "{}")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.jsonl", "m.json"]
    assert len((tmp_path / "a.jsonl").read_text().splitlines()) == 2


def test_tmp_dir_then_finalize_replaces_atomically(tmp_path):
    final = tmp_path / "final"
    t = fresh_tmp_dir(final)
    (t / "w").write_text("1")
    assert not final.exists()                                                           # crash here: no final/
    finalize_dir(t, final)
    assert (final / "w").read_text() == "1" and not t.exists()


def test_model_lock_prevents_mixing_models(tmp_path):
    cfg = {"paths": {"checkpoints": str(tmp_path / "outputs" / "checkpoints"), "results": "results"},
           "model": {"base": "Qwen/Qwen3.5-4B"}}
    model_lock(cfg)
    model_lock(cfg)                                                                     # same model: fine
    cfg["model"]["base"] = "Qwen/Qwen3-4B"
    with pytest.raises(SystemExit, match="locked to Qwen/Qwen3.5-4B"):
        model_lock(cfg)


def test_hash_detects_changed_training_file(tmp_path):
    f = tmp_path / "train.jsonl"
    f.write_text("a")
    h = sha256_files([f])
    f.write_text("b")
    assert sha256_files([f]) != h


def test_every_output_path_is_inside_its_run_folder():
    for run in ("run_20261212_213000", "sample_20261212_211500_Qwen3.5-0.8B"):
        sets = [f"run_id={run}"]
        for cfg_file in ("eval.yaml", "grpo_arm3.yaml", "filter.yaml", "sft.yaml"):
            c = load_config(ROOT / "configs" / cfg_file, [ROOT / "configs/overlays/dry_run.yaml"], sets)
            for k in ("checkpoints", "results", "generated", "logs"):
                assert c["paths"][k].startswith(f"runs/{run}/"), (cfg_file, k, c["paths"][k])
            text = json.dumps(c)
            assert not any(t in text for t in ("{run}", "{base}", "{checkpoints}", "{results}", "{generated}"))
        assert c["run_id"] == run                                                       # stays text, never a number
    assert load_config(ROOT / "configs/grpo_arm3.yaml", [], ["run_id=run_20261212_213000"])["model"]["init"] == \
        "runs/run_20261212_213000/checkpoints/arm1_sft/merged"
    real = load_config(ROOT / "configs/grpo_arm3.yaml")
    assert real["grpo"]["save_steps"] == 10 and real["guard"]["keep_checkpoints"] == [50, 100, 150]
    assert all(k % real["grpo"]["save_steps"] == 0 for k in real["guard"]["keep_checkpoints"])


def _modeling_with_stubs(monkeypatch):
    """Import t2s.modeling without torch/transformers installed (callbacks only need a base class)."""
    if "torch" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
        monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(LoraConfig=None))
        tf = types.ModuleType("transformers")
        tf.AutoModelForCausalLM = tf.AutoTokenizer = None
        tf.TrainerCallback = object
        monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.delitem(sys.modules, "t2s.modeling", raising=False)
    import t2s.modeling as m
    return m


def test_kl_guard_stops_marks_and_does_not_save(tmp_path, monkeypatch):
    m = _modeling_with_stubs(monkeypatch)
    g = m.KLGuard(0.15, tmp_path)
    ctl, state = types.SimpleNamespace(should_save=True, should_training_stop=False), types.SimpleNamespace(global_step=33)
    g.on_log(None, state, ctl, logs={"kl": 0.2})
    assert not ctl.should_training_stop                                                 # one spike is tolerated
    g.on_log(None, state, ctl, logs={"kl": 0.05})
    g.on_log(None, state, ctl, logs={"kl": 0.2})
    assert not ctl.should_training_stop                                                 # not two in a row
    g.on_log(None, state, ctl, logs={"kl": 0.3})
    assert ctl.should_training_stop and ctl.should_save is False and g.triggered == 33
    assert "step 33" in (tmp_path / "KL_STOPPED").read_text()


def test_prune_callback_runs_on_save(tmp_path, monkeypatch):
    m = _modeling_with_stubs(monkeypatch)
    for s in (10, 20, 30, 40, 50):
        ckpt(tmp_path, s)
    m.PruneCheckpoints(tmp_path, [50], 2).on_save(None, None, None)
    assert names(tmp_path) == ["checkpoint-40", "checkpoint-50"]
