#!/usr/bin/env python3
"""Cross-variant correctness validation (Step 3).

Validates that all three engine variants produce equivalent outputs on a control trace:
- First 32 tokens: bitwise identical (variant vs HF and variant vs variant)
- Beyond 32: teacher-forcing max |Δlogit| ≤ 1e-3 + top1–top2 margin threshold.
  The logits come from each variant's own forward path, never from a second HF run.
- Naive-dynamic vs HF model.generate(do_sample=False) on original unmodified instance

Results are matched by request id; a missing, extra, short or failed output fails
the gate, and logits that could not be obtained count as "not measured", not as a pass.

Uses subprocess isolation per variant (register_paged_attention mutates model globally).
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from bench.correctness import (
    TEACHER_FORCE_LOGIT_THRESHOLD,
    NEAR_TIE_MARGIN_THRESHOLD,
    compare_sequences,
    hf_generate_tokens,
    load_model_and_tokenizer,
    top2_margin,
)
from bench.common import load_jsonl, set_determinism, write_json
from bench.engines import max_steps_for

# Extended control trace: 8 from const + 4 from lognormal (longest) + 4 from zipf (longest)
CONST_TRACE = str(ROOT / "bench/traces/const.jsonl")
LOGNORMAL_TRACE = str(ROOT / "bench/traces/lognormal.jsonl")
ZIPF_TRACE = str(ROOT / "bench/traces/zipf.jsonl")
NUM_CONST_REQUESTS = 8
NUM_LOGNORMAL_REQUESTS = 4
NUM_ZIPF_REQUESTS = 4
MODEL_NAME = "HuggingFaceTB/SmolLM-135M-Instruct"
DTYPE = torch.float32
MAX_MODEL_LEN = 2048
BUDGET_MIB = 512
BLOCK_SIZE = 16
SEED = 42
VARIANTS = ["paged", "contiguous-reserved", "naive"]
BITWISE_TOKENS = 32
TF_DENSE_STEPS = 128
TF_SPARSE_STRIDE = 32


def build_extended_control_trace(num_const: int = NUM_CONST_REQUESTS,
                                  num_lognormal: int = NUM_LOGNORMAL_REQUESTS,
                                  num_zipf: int = NUM_ZIPF_REQUESTS) -> List[Dict[str, Any]]:
    """Build extended control trace: const + longest lognormal + longest zipf."""
    const_rows = load_jsonl(Path(CONST_TRACE))[:num_const]

    lognormal_rows = load_jsonl(Path(LOGNORMAL_TRACE))
    lognormal_sorted = sorted(lognormal_rows, key=lambda x: x["prompt_len"] + x["output_len"], reverse=True)
    lognormal_top = lognormal_sorted[:num_lognormal]

    zipf_rows = load_jsonl(Path(ZIPF_TRACE))
    zipf_sorted = sorted(zipf_rows, key=lambda x: x["prompt_len"] + x["output_len"], reverse=True)
    zipf_top = zipf_sorted[:num_zipf]

    extended = const_rows + lognormal_top + zipf_top
    print(f"[validate] Extended trace: {len(const_rows)} const + {len(lognormal_top)} lognormal + {len(zipf_top)} zipf = {len(extended)} total")
    for r in lognormal_top:
        print(f"  lognormal: {r['id']} prompt={r['prompt_len']} output={r['output_len']} total={r['prompt_len']+r['output_len']}")
    for r in zipf_top:
        print(f"  zipf: {r['id']} prompt={r['prompt_len']} output={r['output_len']} total={r['prompt_len']+r['output_len']}")
    return extended


def build_trace_from_file(trace_path: str, num_requests: Optional[int]) -> List[Dict[str, Any]]:
    """Build trace from a specific trace file."""
    rows = load_jsonl(Path(trace_path))[:num_requests]
    print(f"[validate] Trace from {trace_path}: {len(rows)} requests")
    return rows


def teacher_forced_steps(output_len: int) -> List[int]:
    """Steps whose full logits are compared: the first TF_DENSE_STEPS, then a sample.

    Every step is replayed; only the comparison is sampled for long outputs,
    because one step of reference logits takes ~200 kB.
    """
    dense = list(range(min(output_len, TF_DENSE_STEPS)))
    sparse = list(range(TF_DENSE_STEPS, output_len, TF_SPARSE_STRIDE))
    last = [output_len - 1] if output_len > 0 else []
    return sorted(set(dense + sparse + last))


def drive(engine, trace_rows: List[Dict[str, Any]], max_tokens_in_flight: Optional[int] = None) -> List[Dict[str, Any]]:
    """Run the trace; return one record per trace row, matched by engine seq_id.

    max_tokens_in_flight holds requests back so that their worst-case size fits.
    It is used only for naive, which has no queue of its own: this run checks
    tokens, not how many requests the budget admits.
    """
    seq_ids: Dict[str, int] = {}
    submit_errors: Dict[str, str] = {}
    pending = list(trace_rows)
    in_flight: Dict[int, int] = {}
    max_steps = max_steps_for(row["output_len"] for row in trace_rows)
    steps = 0
    while pending or engine.has_unfinished_requests():
        if in_flight:
            results = engine.get_results()
            in_flight = {sid: n for sid, n in in_flight.items() if results[sid].status == "unfinished"}
        while pending:
            row = pending[0]
            size = len(row["prompt_token_ids"]) + row["output_len"]
            if max_tokens_in_flight is not None and in_flight and sum(in_flight.values()) + size > max_tokens_in_flight:
                break
            pending.pop(0)
            try:
                seq_id = engine.add_request(row["prompt_token_ids"], row["output_len"]).seq_id
            except Exception as e:
                submit_errors[row["id"]] = f"{type(e).__name__}: {e}"
                continue
            seq_ids[row["id"]] = seq_id
            in_flight[seq_id] = size
        if steps >= max_steps:
            break
        engine.step()
        steps += 1

    results = engine.get_results()
    records = []
    for row in trace_rows:
        record = {"request_id": row["id"], "output_tokens": [], "status": "missing", "error": None}
        if row["id"] in submit_errors:
            record.update(status="error", error=submit_errors[row["id"]])
        elif row["id"] in seq_ids and seq_ids[row["id"]] in results:
            r = results.pop(seq_ids[row["id"]])
            record.update(output_tokens=list(r.output_token_ids), status=r.status, error=r.error)
        records.append(record)
    for seq_id, r in results.items():  # outputs that belong to no trace row
        records.append({"request_id": f"unknown_seq_{seq_id}", "output_tokens": list(r.output_token_ids),
                        "status": "extra", "error": None})
    return records


def measure_teacher_forcing(logits_iter: Iterable[torch.Tensor], ref: Dict[str, Any], ref_logits) -> Dict[str, Any]:
    """Compare a variant's own logits with the stored HF logits.

    ref_logits[i] holds the HF logits of step ref["logit_steps"][i].
    """
    row_of = {step: i for i, step in enumerate(ref["logit_steps"])}
    max_diff, checked, argmax_mismatches = 0.0, 0, []
    for step, logits in enumerate(logits_iter):
        next_id = int(torch.argmax(logits))
        if next_id != ref["tokens"][step]:
            argmax_mismatches.append({"step": step, "hf_margin": ref["margins"][step]})
        if step in row_of:
            diff = float((logits - torch.from_numpy(np.array(ref_logits[row_of[step]]))).abs().max())
            max_diff = max(max_diff, diff if math.isfinite(diff) else math.inf)
            checked += 1
    return {"max_abs_diff": max_diff, "steps_checked": checked,
            "steps_expected": len(row_of), "argmax_mismatches": argmax_mismatches}


def _reference_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """HF generate on an unmodified model: tokens, margins, sampled logits on disk."""
    model, _ = load_model_and_tokenizer(MODEL_NAME, DTYPE)
    refs = {}
    for i, row in enumerate(job["trace_rows"]):
        steps = teacher_forced_steps(row["output_len"])
        row_of = {step: k for k, step in enumerate(steps)}
        path = str(Path(job["work_dir"]) / f"hf_logits_{i}.npy")
        store = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float32, shape=(len(steps), model.config.vocab_size))
        margins: List[float] = []

        def on_logits(step, logits):
            margins.append(top2_margin(logits))
            if step in row_of:
                store[row_of[step]] = logits.numpy()

        tokens = hf_generate_tokens(model, row["prompt_token_ids"], row["output_len"], on_logits)
        store.flush()
        del store
        refs[row["id"]] = {"tokens": tokens, "margins": margins, "logit_steps": steps, "logits_path": path}
    return refs


def _variant_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    from bench.engines import iter_teacher_forced_logits, kv_bytes_per_token, make_engine

    variant, rows = job["variant"], job["trace_rows"]
    model, _ = load_model_and_tokenizer(MODEL_NAME, DTYPE)
    engine = make_engine(variant=variant, model=model, max_model_len=MAX_MODEL_LEN,
                         budget_mib=BUDGET_MIB, block_size=BLOCK_SIZE)
    limit = BUDGET_MIB * 1024 * 1024 // kv_bytes_per_token(model) if variant == "naive" else None
    records = drive(engine, rows, max_tokens_in_flight=limit)
    if variant == "naive":
        stats = {k: getattr(engine, k) for k in
                 ("rejected_count", "peak_live_bytes", "peak_live_sequences", "over_budget_steps")}
    else:
        stats = {"preemptions": engine.scheduler.preemption_count}
    del engine  # release its KV pool before the teacher-forced replay
    gc.collect()

    refs = json.loads(Path(job["refs_path"]).read_text())
    by_id = {r["request_id"]: r for r in records}
    for row in rows:
        ref = refs[row["id"]]
        try:
            by_id[row["id"]]["teacher_forcing"] = measure_teacher_forcing(
                iter_teacher_forced_logits(variant, model, row["prompt_token_ids"], ref["tokens"],
                                           MAX_MODEL_LEN, BLOCK_SIZE),
                ref, np.load(ref["logits_path"], mmap_mode="r"))
        except Exception:
            by_id[row["id"]]["teacher_forcing_error"] = traceback.format_exc()
    return {"records": records, "stats": stats}


def worker_main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    set_determinism(SEED)
    result = _reference_worker(job) if job["variant"] == "hf" else _variant_worker(job)
    Path(job["result_path"]).write_text(json.dumps(result))


def run_in_subprocess(job: Dict[str, Any], work_dir: Path, timeout: int) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Run one worker in its own process: (result, None) or (None, reason).

    One process at a time keeps a single model in memory, and
    register_paged_attention cannot leak into another variant.
    """
    name = job["variant"]
    result_path = work_dir / f"{name}_result.json"
    result_path.unlink(missing_ok=True)
    job_path = work_dir / f"{name}_job.json"
    job_path.write_text(json.dumps({**job, "work_dir": str(work_dir), "result_path": str(result_path)}))
    code = f"import sys; sys.path.insert(0, {str(ROOT)!r}); from bench.validate_variants import worker_main; worker_main({str(job_path)!r})"
    try:
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return None, f"timeout after {timeout} s"
    if proc.returncode != 0:
        print(f"[{name}] Subprocess failed:\n{proc.stderr}", file=sys.stderr)
        # A negative code is a signal; -9 usually means the OOM killer.
        return None, f"process exited with code {proc.returncode}: {proc.stderr.strip()[-500:]}"
    if not result_path.exists():
        return None, "process wrote no result"
    return json.loads(result_path.read_text()), None


def check_variant(records: List[Dict[str, Any]], trace_rows: List[Dict[str, Any]], refs: Dict[str, Any]) -> Dict[str, Any]:
    """Gate one variant against HF.

    Each gate is True, False, or None for "not measured"; None is never a pass.
    """
    problems: List[str] = []
    complete = length_ok = first_ok = tail_ok = tf_ok = full_match = True
    tf_measured = 0
    max_diff = None
    expected = {row["id"] for row in trace_rows}
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault(r["request_id"], []).append(r)
    for req_id in grouped.keys() - expected:
        complete = False
        problems.append(f"{req_id}: output for a request that is not in the trace")

    for row in trace_rows:
        req_id, out_len = row["id"], row["output_len"]
        got = grouped.get(req_id, [])
        if len(got) != 1 or got[0]["status"] != "finished":
            complete = length_ok = first_ok = tail_ok = full_match = False
            why = f"{len(got)} results" if len(got) != 1 else f"status={got[0]['status']} {got[0].get('error') or ''}"
            problems.append(f"{req_id}: no usable output ({why.strip()})")
        else:
            tokens = got[0]["output_tokens"]
            if len(tokens) != out_len:
                length_ok = False
                problems.append(f"{req_id}: generated {len(tokens)} tokens, expected {out_len}")
            ref = refs[req_id]
            cmp = compare_sequences(ref["tokens"], tokens)
            if not cmp["match"]:
                full_match = False
                idx = cmp["first_diff_index"]
                margin = ref["margins"][idx] if idx < len(ref["margins"]) else None
                note = f"{req_id}: differs from HF at token {idx}, HF top1-top2 margin {margin}"
                if idx < BITWISE_TOKENS:
                    first_ok = False
                    problems.append(note)
                elif margin is None or not margin <= NEAR_TIE_MARGIN_THRESHOLD:
                    tail_ok = False
                    problems.append(note)
                else:
                    problems.append(note + " (allowed near tie)")

        tf = got[0].get("teacher_forcing") if len(got) == 1 else None
        if tf is None or tf["steps_checked"] == 0 or tf["steps_checked"] != tf["steps_expected"]:
            problems.append(f"{req_id}: teacher-forced logits not measured")
            continue
        tf_measured += 1
        max_diff = max(max_diff or 0.0, tf["max_abs_diff"])
        if not tf["max_abs_diff"] <= TEACHER_FORCE_LOGIT_THRESHOLD:
            tf_ok = False
            problems.append(f"{req_id}: logit diff {tf['max_abs_diff']:.6g} > {TEACHER_FORCE_LOGIT_THRESHOLD}")
        for m in tf["argmax_mismatches"]:
            if not m["hf_margin"] <= NEAR_TIE_MARGIN_THRESHOLD:
                tf_ok = False
                problems.append(f"{req_id}: teacher-forced argmax differs at step {m['step']}, HF margin {m['hf_margin']:.6g}")

    # A measured failure stays a failure even if other requests were not measured.
    tf_gate = False if not tf_ok else (True if trace_rows and tf_measured == len(trace_rows) else None)
    return {
        "gate_results_complete": complete and bool(trace_rows),
        "gate_output_length": length_ok,
        "gate_bitwise_first_32": first_ok,
        "gate_tail_near_tie_only": tail_ok,
        "gate_teacher_forcing": tf_gate,
        "tokens_identical_to_hf": full_match,
        "teacher_forcing_max_abs_diff": max_diff,
        "teacher_forcing_requests_measured": tf_measured,
        "problems": problems,
    }


def compare_variant_pairs(variant_records: Dict[str, List[Dict[str, Any]]], trace_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """First 32 tokens of every pair of variants, matched by request id."""
    tokens = {
        v: {r["request_id"]: r["output_tokens"] for r in records if r["status"] == "finished"}
        for v, records in variant_records.items()
    }
    comparison = {}
    for v1, v2 in itertools.combinations(variant_records, 2):
        mismatches = []
        for row in trace_rows:
            a, b = tokens[v1].get(row["id"]), tokens[v2].get(row["id"])
            n = min(BITWISE_TOKENS, row["output_len"])
            if not a or not b:
                mismatches.append(f"{row['id']}: no output to compare")
            elif len(a) < n or len(b) < n or a[:n] != b[:n]:
                mismatches.append(f"{row['id']}: first {n} tokens differ")
        comparison[f"{v1}_vs_{v2}"] = {"bitwise_first_32": not mismatches and bool(trace_rows), "mismatches": mismatches}
    return comparison


def all_of(values: Iterable[Optional[bool]]) -> Optional[bool]:
    """False if anything failed, None if something was not measured, else True."""
    values = list(values)
    if any(v is False for v in values):
        return False
    return True if values and all(v is True for v in values) else None


def summarize_gates(variant_records: Dict[str, List[Dict[str, Any]]], trace_rows: List[Dict[str, Any]], refs: Dict[str, Any]) -> Dict[str, Any]:
    per_variant = {v: check_variant(records, trace_rows, refs) for v, records in variant_records.items()}
    pairs = compare_variant_pairs(variant_records, trace_rows)
    gates = {
        name: all_of(c[name] for c in per_variant.values())
        for name in ("gate_results_complete", "gate_output_length", "gate_bitwise_first_32",
                     "gate_tail_near_tie_only", "gate_teacher_forcing")
    }
    gates["gate_bitwise_first_32"] = all_of(
        [gates["gate_bitwise_first_32"], *(p["bitwise_first_32"] for p in pairs.values())])
    gates["gate_naive_vs_hf_generate"] = (
        per_variant["naive"]["tokens_identical_to_hf"] if "naive" in per_variant else None)
    return {**gates, "gate_all_pass": all(g is True for g in gates.values()),
            "per_variant": per_variant, "comparisons": pairs}


def validate_variants(
    output_dir: Optional[Path] = None,
    trace_path: Optional[str] = None,
    num_requests: Optional[int] = None,
    quick: bool = False,
    timeout: int = 7200,
) -> Dict[str, Any]:
    """Run validation across all three variants on the control trace."""
    if quick:
        # Quick mode: only 4 const requests for a smoke test
        trace_rows = build_extended_control_trace(num_const=4, num_lognormal=0, num_zipf=0)
        trace_composition = {"const": 4, "lognormal": 0, "zipf": 0}
    elif trace_path:
        # Custom trace from run_all.sh
        trace_rows = build_trace_from_file(trace_path, num_requests)
        trace_composition = {"custom": len(trace_rows)}
    else:
        # Full extended trace: 8 const + 4 lognormal + 4 zipf
        trace_rows = build_extended_control_trace()
        trace_composition = {"const": NUM_CONST_REQUESTS, "lognormal": NUM_LOGNORMAL_REQUESTS, "zipf": NUM_ZIPF_REQUESTS}
    if len({row["id"] for row in trace_rows}) != len(trace_rows):
        raise ValueError("trace request ids are not unique")

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
    variant_records: Dict[str, List[Dict[str, Any]]] = {}
    variant_stats: Dict[str, Any] = {}
    # Reference logits can take hundreds of MB: keep them next to the results, not in RAM.
    with tempfile.TemporaryDirectory(prefix="validate_", dir=output_dir) as tmp:
        work_dir = Path(tmp)
        print("[validate] Computing HF reference (tokens + logits)...", flush=True)
        refs, error = run_in_subprocess({"variant": "hf", "trace_rows": trace_rows}, work_dir, timeout)
        if refs is None:
            raise RuntimeError(f"HF reference failed: {error}")
        refs_path = work_dir / "refs.json"
        refs_path.write_text(json.dumps(refs))

        for variant in VARIANTS:
            print(f"[validate] Running {variant}...", flush=True)
            started = time.perf_counter()
            result, error = run_in_subprocess(
                {"variant": variant, "trace_rows": trace_rows, "refs_path": str(refs_path)}, work_dir, timeout)
            if result is None:
                # A dead process is a result too: every request of the variant fails.
                result = {"stats": {"process_error": error}, "records": [
                    {"request_id": row["id"], "output_tokens": [], "status": "error", "error": error}
                    for row in trace_rows]}
            print(f"[validate]   {time.perf_counter() - started:.0f} s, {result['stats']}", flush=True)
            variant_records[variant] = result["records"]
            variant_stats[variant] = result["stats"]
            if output_dir:
                artifact_path = output_dir / f"validation_{variant}.jsonl"
                with artifact_path.open("w") as f:
                    for r in result["records"]:
                        f.write(json.dumps({"variant": variant, **r}, ensure_ascii=False) + "\n")
                print(f"[validate] Wrote {artifact_path}")

    summary = {
        **summarize_gates(variant_records, trace_rows, refs),
        "variants_tested": VARIANTS,
        "variant_stats": variant_stats,
        "num_requests": len(trace_rows),
        "trace_composition": trace_composition,
    }
    print(json.dumps(summary, indent=2))
    return {
        "summary": summary,
        "hf_reference": {k: {"tokens": r["tokens"], "margins": r["margins"]} for k, r in refs.items()},
        "variant_results": variant_records,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-variant correctness validation")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--trace", default=None, help="Trace file to use (overrides extended trace)")
    ap.add_argument("--num-requests", type=int, default=None, help="Number of requests from trace file")
    ap.add_argument("--quick", action="store_true", help="Quick mode: fewer requests (4 const)")
    ap.add_argument("--resume", action="store_true", help="Not implemented; everything is rerun")
    ap.add_argument("--timeout", type=int, default=7200, help="Seconds allowed per variant process")
    args = ap.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else None

    if args.resume:
        print("[validate] --resume is not implemented: rerunning everything")

    result = validate_variants(
        output_dir=output_dir,
        trace_path=args.trace,
        num_requests=args.num_requests,
        quick=args.quick,
        timeout=args.timeout,
    )

    if output_dir:
        write_json(output_dir / "validation_summary.json", result)

    if not result["summary"]["gate_all_pass"]:
        bad = [k for k, v in result["summary"].items() if k.startswith("gate_") and v is not True]
        print(f"[validate] FAILED: gates failed or not measured: {', '.join(bad)}")
        return 1
    print("[validate] PASSED: all gates passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())