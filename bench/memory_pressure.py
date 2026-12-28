#!/usr/bin/env python3
"""Real engine under a fixed KV budget (ENGINE MEASUREMENT, guide steps 6-8).

The same requests go through paged, contiguous-reserved and naive, one process
per run. Lengths from the trace are divided by --scale; divide --max-model-len
and --budget-mib by the same factor to keep the ratios of the full-size setup.

naive has no queue: a request that does not fit the budget is rejected, so its
speed covers less work than the others. Compare served tokens as well as time.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.common import load_jsonl, percentile, write_json

VARIANTS = ("paged", "contiguous-reserved", "naive")
MIB = 1024 * 1024


def scaled_rows(
    rows: list[dict[str, Any]], scale: int, rate: float, shared_prefix: int = 0
) -> list[dict[str, Any]]:
    """Shorten requests by `scale`; rate 0 means that all arrive at once.

    shared_prefix adds that many identical tokens in front of every prompt, like a system prompt.
    """
    out, now = [], 0.0
    prefix = [100 + i for i in range(shared_prefix)]
    for row in rows:
        now += row["arrival_gap"] / rate if rate > 0 else 0.0
        prompt_len = math.ceil(row["prompt_len"] / scale)
        # Round the total, not both parts, or a full-length request outgrows the model limit.
        total_len = math.ceil((row["prompt_len"] + row["output_len"]) / scale)
        out.append({
            "id": row["id"],
            "prompt": prefix + row["prompt_token_ids"][:prompt_len],
            "output_len": max(1, total_len - prompt_len),
            "arrival": now,
        })
    return out


class PoolProbe:
    """Reads the state of a Scheduler-backed engine and counts recomputed tokens."""

    def __init__(self, engine) -> None:
        self.scheduler = engine.scheduler
        self.allocator = self.scheduler.allocator
        self.block_size = self.scheduler.block_size
        self.recomputed_tokens = 0
        self.last = (0, 0, 0)
        schedule = self.scheduler.schedule

        def counted():
            outputs = schedule()
            # A prefill of a sequence that already produced tokens is a restart.
            self.recomputed_tokens += sum(
                s.num_scheduled for s in outputs.scheduled_prefills if s.output_token_ids
            )
            # Taken here because step() frees finished sequences before it returns.
            self.last = self._measure()
            return outputs

        self.scheduler.schedule = counted

    def sample(self) -> tuple[int, int, int]:
        return self.last

    def _measure(self) -> tuple[int, int, int]:
        """(sequences holding KV, tokens stored, tokens reserved)."""
        held = [s for s in self.scheduler.running if s.block_table is not None]
        used_blocks = self.allocator.get_total_blocks() - self.allocator.get_num_free_blocks()
        return len(held), sum(s.block_table.get_tokens_count() for s in held), used_blocks * self.block_size


def drive(engine, rows: list[dict[str, Any]], sample, clock=time.perf_counter, sleep=time.sleep) -> dict[str, Any]:
    """Submit each request at its arrival time and step until all have ended."""
    pending = list(rows)
    seqs: dict[int, dict[str, Any]] = {}
    steps: list[tuple[float, int, int, int]] = []
    start = clock()
    while pending or engine.has_unfinished_requests():
        now = clock() - start
        while pending and pending[0]["arrival"] <= now:
            row = pending.pop(0)
            seq = engine.add_request(row["prompt"], row["output_len"])
            seqs[seq.seq_id] = {"id": row["id"], "arrival": row["arrival"], "times": []}
        if not engine.has_unfinished_requests():
            sleep(max(0.0, pending[0]["arrival"] - (clock() - start)))
            continue
        out = engine.step()
        now = clock() - start
        for seq in out["finished"] + out["running"]:
            info = seqs[seq.seq_id]
            if len(seq.output_token_ids) > len(info["times"]):
                info["times"].append(now)
        steps.append((now, *sample()))
    wall = clock() - start

    results = engine.get_results()
    requests = [
        {**info, "status": results[seq_id].status, "tokens": results[seq_id].output_token_ids}
        for seq_id, info in seqs.items()
    ]
    return {"wall_s": wall, "steps": steps, "requests": requests}


def summarize(run: dict[str, Any]) -> dict[str, Any]:
    steps, requests, wall = run["steps"], run["requests"], run["wall_s"]
    done = [r for r in requests if r["status"] == "finished"]
    # Weight each sample by the duration of its step: steps differ a lot in length.
    durations = [t - prev for (t, *_), prev in zip(steps, [0.0] + [s[0] for s in steps])]
    active = sum(durations)

    def mean_over_time(index: int) -> float:
        return sum(d * s[index] for d, s in zip(durations, steps)) / active

    ttft = [r["times"][0] - r["arrival"] for r in done]
    latency = [r["times"][-1] - r["arrival"] for r in done]
    gaps = [b - a for r in done for a, b in zip(r["times"], r["times"][1:])]
    served = sum(len(r["tokens"]) for r in done)
    stored, reserved = mean_over_time(2), mean_over_time(3)
    return {
        "wall_s": wall,
        "finished": len(done),
        "rejected": sum(r["status"] == "rejected" for r in requests),
        "failed": sum(r["status"] not in ("finished", "rejected") for r in requests),
        "output_tokens": served,
        "tokens_per_s": served / wall,
        "steps": len(steps),
        "peak_sequences": max(s[1] for s in steps),
        "mean_sequences": mean_over_time(1),
        "peak_stored_tokens": max(s[2] for s in steps),
        "reserved_but_empty": 1 - stored / reserved if reserved else 0.0,
        "ttft_p50_s": percentile(ttft, 50), "ttft_p95_s": percentile(ttft, 95),
        "latency_p50_s": percentile(latency, 50), "latency_p95_s": percentile(latency, 95),
        "token_gap_p50_ms": 1000 * percentile(gaps, 50), "token_gap_p99_ms": 1000 * percentile(gaps, 99),
    }


class RssSampler:
    def __init__(self) -> None:
        import psutil

        self._process = psutil.Process()
        self._stop = threading.Event()
        self.start_bytes = self.peak_bytes = self._process.memory_info().rss
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(0.1):
            self.peak_bytes = max(self.peak_bytes, self._process.memory_info().rss)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


def worker(job: dict[str, Any]) -> dict[str, Any]:
    import torch
    from bench.common import set_determinism
    from bench.engines import kv_bytes_per_token, load_model_and_tokenizer, make_engine

    set_determinism(42, job["threads"])
    model, _ = load_model_and_tokenizer(job["model"], torch.float32, torch.device("cpu"))
    bytes_per_token = kv_bytes_per_token(model)
    rss = RssSampler()
    engine = make_engine(job["variant"], model, job["max_model_len"], job["budget_mib"],
                         block_size=job["block_size"], prefill_chunk_size=job["prefill_chunk"],
                         enable_prefix_cache=job["prefix_cache"])

    # Warm up on the same engine, then forget the warm-up request.
    engine.add_request([1] * 8, 3)
    while engine.has_unfinished_requests():
        engine.step()

    if job["variant"] == "naive":
        engine.rejected_count = engine.over_budget_steps = engine.peak_live_sequences = 0

        def sample():
            live = [s for s in engine.live_sequences.values() if s.dynamic_cache is not None]
            tokens = engine.live_bytes() // bytes_per_token
            return len(live), tokens, tokens
        probe = None
    else:
        probe = PoolProbe(engine)
        sample = probe.sample

    run = drive(engine, job["rows"], sample)
    rss.stop()
    summary = summarize(run)
    if probe is None:  # sampled after the step, so ask the engine for the true peak
        summary["peak_sequences"] = engine.peak_live_sequences
    summary.update(
        budget_tokens=job["budget_mib"] * MIB // bytes_per_token,
        preemptions=probe.scheduler.preemption_count if probe else 0,
        recomputed_tokens=probe.recomputed_tokens if probe else 0,
        over_budget_steps=0 if probe else engine.over_budget_steps,
        prefix_hit_tokens=engine.kv_cache_manager.prefix_hit_tokens if probe else 0,
        rss_peak_mib=rss.peak_bytes / MIB,
        rss_growth_mib=(rss.peak_bytes - rss.start_bytes) / MIB,
    )
    return {"variant": job["variant"], "repeat": job["repeat"], "summary": summary, **run}


def run_worker(job: dict[str, Any], timeout: int) -> dict[str, Any]:
    """One process per run: attention registration and memory must not leak."""
    with tempfile.TemporaryDirectory() as tmp:
        job_path, out_path = Path(tmp) / "job.json", Path(tmp) / "out.json"
        job_path.write_text(json.dumps(job))
        proc = subprocess.run(
            [sys.executable, __file__, "--worker", str(job_path), str(out_path)],
            capture_output=True, text=True, timeout=timeout, cwd=ROOT,
        )
        if proc.returncode != 0:  # a negative code is a signal; -9 usually means the OOM killer
            raise RuntimeError(f"{job['variant']} exited with {proc.returncode}: {proc.stderr[-1500:]}")
        return json.loads(out_path.read_text())


def token_agreement(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare every finished request with the first run that finished it."""
    reference: dict[str, list[int]] = {}
    compared = same = same_32 = 0
    for run in runs:
        for r in run["requests"]:
            if r["status"] != "finished":
                continue
            if r["id"] not in reference:
                reference[r["id"]] = r["tokens"]
                continue
            compared += 1
            same += r["tokens"] == reference[r["id"]]
            same_32 += r["tokens"][:32] == reference[r["id"]][:32]
    return {"compared": compared, "identical": same, "first_32_identical": same_32}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    ap.add_argument("--trace", default=str(ROOT / "bench/traces/lognormal.jsonl"))
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--rate", type=float, default=0.0, help="requests per second; 0 = all at once")
    ap.add_argument("--budget-mib", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=512)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--prefill-chunk", type=int, help="paged only: prompt tokens per step while decoding")
    ap.add_argument("--prefix-cache", action="store_true", help="paged only: reuse KV of equal prefixes")
    ap.add_argument("--shared-prefix", type=int, default=0, help="identical tokens in front of every prompt")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM-135M-Instruct")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--output")
    args = ap.parse_args()
    if args.worker:
        job_path, out_path = map(Path, args.worker)
        out_path.write_text(json.dumps(worker(json.loads(job_path.read_text()))))
        return
    if not args.output:
        ap.error("--output is required")

    from bench.env_info import collect

    rows = scaled_rows(load_jsonl(Path(args.trace))[: args.requests], args.scale, args.rate, args.shared_prefix)
    runs: list[dict[str, Any]] = []
    for repeat in range(args.repeats):
        # Rotate the order so that slow drift does not always hit the same variant.
        shift = repeat % len(args.variants)
        for variant in args.variants[shift:] + args.variants[:shift]:
            job = {**vars(args), "variant": variant, "repeat": repeat, "rows": rows}
            run = run_worker(job, args.timeout)
            runs.append(run)
            s = run["summary"]
            print(
                f"[{repeat}] {variant:20} {s['wall_s']:7.1f}s {s['tokens_per_s']:6.1f} tok/s  "
                f"done {s['finished']}/{len(rows)} rej {s['rejected']}  seqs mean {s['mean_sequences']:.1f} "
                f"peak {s['peak_sequences']}  empty {s['reserved_but_empty']:.0%}  preempt {s['preemptions']} "
                f"recomputed {s['recomputed_tokens']}  rss +{s['rss_growth_mib']:.0f} MiB", flush=True,
            )
            write_json(Path(args.output), {
                "kind": "ENGINE MEASUREMENT", "args": vars(args), "env": collect(),
                "agreement": token_agreement(runs), "runs": runs,
            })

    for variant in args.variants:
        speed = [r["summary"]["tokens_per_s"] for r in runs if r["variant"] == variant]
        print(f"{variant:20} median {statistics.median(speed):.1f} tok/s ({min(speed):.1f}-{max(speed):.1f})")
    print("tokens:", token_agreement(runs))


if __name__ == "__main__":
    main()
