"""Bench harness logic, checked with fakes: no HuggingFace model is loaded."""
import math
import os
import random
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.engine.llm_engine import LLMEngine
from bench import correctness, validate_variants as vv
from bench.engines import (
    NaiveDynamicEngine,
    RequestResult,
    _SchedulerEngineBase,
    iter_teacher_forced_logits,
    kv_bytes_per_token,
    make_engine,
    ordered_outputs,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
VOCAB = 11


class FakeModel:
    """Next token = (last token + 1) % VOCAB, with a cache of the right size."""

    def __init__(self, fail_on=None):
        self.config = SimpleNamespace(
            num_hidden_layers=2, num_key_value_heads=1, num_attention_heads=2, hidden_size=8
        )
        self.fail_on = fail_on

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        if self.fail_on is not None and self.fail_on in input_ids[0].tolist():
            raise RuntimeError("boom")
        past = past_key_values[0][0].shape[2] if past_key_values else 0
        kv = torch.zeros(1, 1, past + input_ids.shape[1], 4)
        logits = torch.zeros(1, input_ids.shape[1], VOCAB)
        logits[0, -1, (int(input_ids[0, -1]) + 1) % VOCAB] = 1.0
        return SimpleNamespace(logits=logits, past_key_values=[(kv, kv, None)] * 2)


def rows(*lengths):
    return [
        {"id": f"r{i}", "prompt_token_ids": [i + 1], "prompt_len": 1, "output_len": n}
        for i, n in enumerate(lengths)
    ]


def run(engine):
    while engine.has_unfinished_requests():
        engine.step()


# --- 1: request identity -------------------------------------------------------


def test_drive_matches_outputs_by_request_not_by_finish_order():
    trace = rows(9, 2, 5)  # finish order is r1, r2, r0
    engine = NaiveDynamicEngine(FakeModel(), 64, budget_bytes=10**6)
    records = vv.drive(engine, trace)
    assert [r["request_id"] for r in records] == ["r0", "r1", "r2"]
    assert [len(r["output_tokens"]) for r in records] == [9, 2, 5]
    assert [r["output_tokens"][0] for r in records] == [2, 3, 4]


def test_scheduler_engines_key_results_by_seq_id_and_keep_failures():
    engine = _SchedulerEngineBase()
    done = SimpleNamespace(is_finished=lambda: True, output_token_ids=[7])
    stuck = SimpleNamespace(is_finished=lambda: False, output_token_ids=[8])
    engine._submitted = {2: done, 1: stuck}
    assert engine.get_results()[1].status == "unfinished"
    assert ordered_outputs(engine) == [[], [7]]


def test_drive_reports_submit_errors_stalls_and_extra_outputs():
    class Stalled:
        def add_request(self, prompt, max_tokens):
            if prompt == [2]:
                raise ValueError("too long")
            return SimpleNamespace(seq_id=prompt[0])

        def has_unfinished_requests(self):
            return True

        def step(self):
            pass

        def get_results(self):
            return {1: RequestResult(1, "unfinished", []), 99: RequestResult(99, "finished", [5])}

    records = vv.drive(Stalled(), rows(3, 3))
    assert [(r["request_id"], r["status"]) for r in records] == [
        ("r0", "unfinished"), ("r1", "error"), ("unknown_seq_99", "extra")]


# --- 3, 4: naive budget and errors ---------------------------------------------


def test_naive_budget_sums_live_caches_and_never_interrupts_admitted():
    model = FakeModel()
    per_token = kv_bytes_per_token(model)
    # Each request alone needs 14 of 20 tokens; together they do not fit.
    engine = NaiveDynamicEngine(model, 64, budget_bytes=20 * per_token)
    for _ in range(2):
        engine.add_request([1] * 10, 4)
    run(engine)
    results = engine.get_results()
    assert [r.status for r in results.values()] == ["finished", "rejected"]
    assert "KV budget" in results[2].error
    assert engine.rejected_count == 1
    # Finished caches are released, so a later request fits again.
    third = engine.add_request([1] * 10, 4).seq_id
    run(engine)
    assert engine.get_results()[third].status == "finished"


def test_naive_records_growth_past_the_budget():
    model = FakeModel()
    per_token = kv_bytes_per_token(model)
    engine = NaiveDynamicEngine(model, 64, budget_bytes=16 * per_token)
    for _ in range(2):  # 2 + 12 fit next to 2 live tokens, but both grow to 13
        engine.add_request([1, 1], 12)
    run(engine)
    assert [r.status for r in engine.get_results().values()] == ["finished"] * 2
    assert engine.peak_live_bytes > engine.budget_bytes
    assert engine.over_budget_steps > 0
    assert engine.peak_live_sequences == 2


def test_naive_error_is_not_a_success():
    engine = NaiveDynamicEngine(FakeModel(fail_on=2), 64, budget_bytes=10**6)
    engine.add_request([1], 3)  # generates token 2, then fails on it
    engine.add_request([5], 3)
    run(engine)
    results = engine.get_results()
    assert results[1].status == "error" and "boom" in results[1].error
    assert engine.get_outputs() == [[], [6, 7, 8]]


def test_drive_holds_requests_back_only_when_given_a_limit():
    engine = NaiveDynamicEngine(FakeModel(), 64, budget_bytes=10**6)
    records = vv.drive(engine, rows(4, 4, 4), max_tokens_in_flight=10)
    assert [r["status"] for r in records] == ["finished"] * 3
    assert engine.peak_live_sequences == 2


# --- 1, 2: gates ---------------------------------------------------------------


def good_records(trace, refs):
    return [
        {"request_id": r["id"], "output_tokens": list(refs[r["id"]]["tokens"]), "status": "finished", "error": None,
         "teacher_forcing": {"max_abs_diff": 1e-5, "steps_checked": 3, "steps_expected": 3, "argmax_mismatches": []}}
        for r in trace
    ]


@pytest.fixture
def case():
    trace = rows(40, 40)
    refs = {r["id"]: {"tokens": list(range(40)), "margins": [1.0] * 40} for r in trace}
    return trace, refs, {v: good_records(trace, refs) for v in vv.VARIANTS}


def test_gates_pass_on_equal_results(case):
    trace, refs, records = case
    assert vv.summarize_gates(records, trace, refs)["gate_all_pass"] is True


@pytest.mark.parametrize("change", [
    lambda recs: recs.pop(),
    lambda recs: recs.append(dict(recs[0])),
    lambda recs: recs.append(dict(recs[0], request_id="other")),
    lambda recs: recs[0].update(output_tokens=[]),
    lambda recs: recs[0].update(output_tokens=list(range(39))),
    lambda recs: recs[0].update(status="error: boom"),
    lambda recs: recs[0].update(status="rejected"),
    lambda recs: recs[0]["output_tokens"].__setitem__(3, 999),
    lambda recs: recs[0]["output_tokens"].__setitem__(35, 999),
    lambda recs: recs[0]["teacher_forcing"].update(max_abs_diff=2e-3),
    lambda recs: recs[0]["teacher_forcing"].update(max_abs_diff=math.nan),
    lambda recs: recs[0]["teacher_forcing"].update(argmax_mismatches=[{"step": 1, "hf_margin": 0.5}]),
], ids=["missing", "duplicate", "extra", "empty", "short", "error", "rejected",
        "early-token", "late-token", "logits", "nan-logits", "argmax"])
@pytest.mark.parametrize("variant", vv.VARIANTS)
def test_any_defect_in_any_variant_fails(case, variant, change):
    trace, refs, records = case
    change(records[variant])
    assert vv.summarize_gates(records, trace, refs)["gate_all_pass"] is False


def test_unmeasured_logits_are_not_a_pass(case):
    trace, refs, records = case
    del records["paged"][0]["teacher_forcing"]
    summary = vv.summarize_gates(records, trace, refs)
    assert summary["gate_teacher_forcing"] is None
    assert summary["gate_all_pass"] is False


def test_late_token_difference_is_allowed_only_on_a_near_tie(case):
    trace, refs, records = case
    records["paged"][0]["output_tokens"][35] = 999
    refs["r0"]["margins"][35] = 5e-5
    summary = vv.summarize_gates(records, trace, refs)
    assert summary["per_variant"]["paged"]["gate_tail_near_tie_only"] is True
    assert summary["gate_all_pass"] is True


def test_empty_trace_does_not_pass():
    assert vv.summarize_gates({v: [] for v in vv.VARIANTS}, [], {})["gate_all_pass"] is False


def test_teacher_forcing_uses_the_engine_path_and_sees_a_difference():
    model = FakeModel()
    ref_tokens = [2, 3, 9]
    logits = torch.stack(list(iter_teacher_forced_logits("naive", model, [1], ref_tokens, 64)))
    assert logits.argmax(-1).tolist() == [2, 3, 4]  # step 2 follows the forced 3
    ref = {"tokens": ref_tokens, "margins": [1.0] * 3, "logit_steps": [0, 2]}
    stored = logits[[0, 2]].numpy().copy()
    same = vv.measure_teacher_forcing(iter(logits), ref, stored)
    assert same["max_abs_diff"] == 0.0 and same["steps_checked"] == same["steps_expected"] == 2
    assert same["argmax_mismatches"] == [{"step": 2, "hf_margin": 1.0}]
    stored[1, 0] += 0.5
    assert vv.measure_teacher_forcing(iter(logits), ref, stored)["max_abs_diff"] == pytest.approx(0.5)
    broken = logits.clone()
    broken[0, 0] = math.nan
    assert vv.measure_teacher_forcing(iter(broken), ref, stored)["max_abs_diff"] == math.inf


def test_teacher_forced_steps_cover_the_whole_output():
    assert vv.teacher_forced_steps(64) == list(range(64))
    steps = vv.teacher_forced_steps(300)
    assert steps[:128] == list(range(128)) and steps[-1] == 299


def test_dead_worker_process_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(vv.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=-9, stderr="", stdout=""))
    result, error = vv.run_in_subprocess({"variant": "paged"}, tmp_path, 5)
    assert result is None and "-9" in error


# --- 6, 7: forced length and prompts -------------------------------------------


class FakeGenerateModel:
    def generate(self, inp, **kwargs):
        self.kwargs = kwargs
        n = kwargs["max_new_tokens"]
        return torch.cat([inp, torch.full((1, n), 2)], dim=1)  # emits only EOS (id 2)


def test_hf_reference_ignores_eos_without_masking_it():
    model = FakeGenerateModel()
    assert correctness.hf_generate_tokens(model, [2, 5], 4) == [2, 2, 2, 2]
    assert model.kwargs["eos_token_id"] is None
    assert not model.kwargs.get("min_new_tokens")
    assert model.kwargs["attention_mask"].tolist() == [[1, 1]]


def test_engine_add_request_does_not_stop_on_eos():
    scheduler = SimpleNamespace(add_sequence=lambda seq: None)
    seq = LLMEngine(kv_cache_manager=None, scheduler=scheduler).add_request([1], max_tokens=3)
    assert seq.eos_token_id is None
    for _ in range(3):
        assert not seq.is_finished()
        seq.append_token(2)
    assert seq.is_finished()


def test_prompts_do_not_depend_on_vocab_order():
    ids = list(range(50))
    prompts = []
    for seed in (1, 2):
        random.Random(seed).shuffle(ids)
        vocab = {f"t{i}": i for i in ids}
        tok = SimpleNamespace(get_vocab=lambda v=vocab: v, all_special_ids=[0, 1], vocab_size=50)
        prompts.append(correctness.make_prompts(tok, [5, 9], seed=42))
    assert prompts[0] == prompts[1]
    assert not {0, 1} & {t for p in prompts[0] for t in p["token_ids"]}


def test_compare_logits_treats_nan_as_a_difference():
    a = [{"logits": torch.zeros(3), "next_id": 0}]
    b = [{"logits": torch.tensor([0.0, math.nan, 0.0]), "next_id": 0}]
    assert correctness.compare_logits(a, b)["max_abs_diff"] == math.inf


# --- 5: run_all.sh control flow ------------------------------------------------


def run_all(tmp_path, **env):
    """Run run_all.sh with a stub interpreter that logs calls."""
    stub, log = tmp_path / "python", tmp_path / "calls.log"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{log}"\n'
        'case "$1" in\n'
        "  -) echo stub ;;\n"
        '  bench/correctness.py) exit "${STUB_CORRECTNESS:-0}" ;;\n'
        '  bench/validate_variants.py) exit "${STUB_VALIDATE:-0}" ;;\n'
        "esac\n"
    )
    stub.chmod(0o755)
    base = {k: v for k, v in os.environ.items() if k not in ("BENCH_QUICK", "CORRECTNESS_QUICK")}
    proc = subprocess.run(
        ["bash", str(ROOT / "bench/run_all.sh"), str(tmp_path / "out")],
        env={**base, "PYTHON": str(stub), "SKIP_TRACES": "1", **env}, capture_output=True, text=True,
    )
    calls = log.read_text().splitlines()
    return proc, next((c for c in calls if "correctness.py" in c), ""), next((c for c in calls if "validate_variants.py" in c), "")


def test_run_all_stops_on_validation_failure_by_default(tmp_path):
    proc, _, _ = run_all(tmp_path, STUB_VALIDATE="1")
    assert proc.returncode == 1
    assert "VALIDATION FAILED (exit code 1)" in proc.stdout and "done" not in proc.stdout


def test_run_all_can_continue_after_validation_failure(tmp_path):
    proc, _, _ = run_all(tmp_path, STUB_VALIDATE="1", FAIL_ON_VALIDATION="0")
    assert proc.returncode == 0
    assert "VALIDATION FAILED" in proc.stdout and "done" in proc.stdout
    assert "Validation PASSED" not in proc.stdout


@pytest.mark.parametrize("env, correctness_quick, validation_quick", [
    ({}, False, False),
    ({"CORRECTNESS_QUICK": "1"}, True, False),
    ({"BENCH_QUICK": "1"}, True, True),
])
def test_run_all_quick_flags(tmp_path, env, correctness_quick, validation_quick):
    proc, corr, val = run_all(tmp_path, **env)
    assert proc.returncode == 0, proc.stderr
    assert ("--quick" in corr, "--quick" in val) == (correctness_quick, validation_quick)


def test_run_all_stops_when_correctness_fails(tmp_path):
    proc, _, val = run_all(tmp_path, STUB_CORRECTNESS="2")
    assert proc.returncode == 2 and not val


def test_make_engine_rejects_unknown_variant():
    with pytest.raises(ValueError):
        make_engine("nope", FakeModel(), 64, 1)
