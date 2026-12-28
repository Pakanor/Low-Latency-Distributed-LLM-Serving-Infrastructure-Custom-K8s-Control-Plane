#!/usr/bin/env python3
"""Three engine variants sharing a common protocol.

PagedEngine         - wraps existing LLMEngine + Scheduler unchanged
ContiguousReservedEngine - same LLMEngine + Scheduler with block_size=max_model_len
NaiveDynamicEngine  - from scratch: owns step loop, no Scheduler, no allocator
"""
from __future__ import annotations

import gc
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Protocol
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import RuntimeConfig, calculate_kv_blocks, configure_runtime
from app.memory.strategies import resolve_device, resolve_dtype
from app.engine.llm_engine import LLMEngine
from app.memory.manager import PagedKVCacheManager
from app.scheduler.scheduler import Scheduler
from app.scheduler.sequence import Sequence, SequenceStatus
from app.model.paged_attention import register_paged_attention
from bench.common import set_determinism, write_json, load_jsonl, save_jsonl


class EngineProtocol(Protocol):
    """Common interface for all engine variants."""

    def add_request(self, prompt_ids: list[int], max_tokens: int) -> Sequence:
        ...

    def step(self) -> Dict[str, List[Sequence]]:
        ...

    def has_unfinished_requests(self) -> bool:
        ...

    def get_results(self) -> Dict[int, "RequestResult"]:
        ...

    def get_outputs(self) -> list[list[int]]:
        ...


@dataclass
class RequestResult:
    """Outcome of one submitted request, whatever happened to it.

    status: "finished", "unfinished", "rejected" (over the KV budget) or "error".
    """
    seq_id: int
    status: str
    output_token_ids: list[int]
    error: Optional[str] = None


@dataclass
class NaiveSeq:
    """Internal sequence state for NaiveDynamicEngine."""
    seq_id: int
    prompt_token_ids: list[int]
    max_tokens: int
    output_token_ids: list[int] = field(default_factory=list)
    dynamic_cache: Any = None
    arrival_time: float = 0.0
    status: str = "waiting"
    finished: bool = False
    error: Optional[str] = None


def kv_bytes_per_token(model) -> int:
    config = model.config
    num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = config.hidden_size // config.num_attention_heads
    itemsize = next(model.parameters()).dtype.itemsize
    return 2 * config.num_hidden_layers * num_kv_heads * head_dim * itemsize


def cache_nbytes(cache) -> int:
    """Bytes held by the key/value tensors of a DynamicCache."""
    if cache is None:
        return 0
    return sum(layer[0].nbytes + layer[1].nbytes for layer in cache if layer[0] is not None)


class NaiveDynamicEngine:
    """Naive engine: no Scheduler, no allocator, per-sequence DynamicCache.

    - Batch=1, sequence-by-sequence (each sequence gets its own DynamicCache)
    - Concurrency = count of live sequences (admitted, not finished)
    - Memory budget (guide, step 6): logical limit on the sum of DynamicCache bytes
      over live sequences. A request that would exceed it when it starts is
      rejected and counted; admitted sequences are never interrupted.
    - Admitted caches keep growing, so the total may still pass the budget later.
      That is measured (peak_live_bytes, over_budget_steps), not hidden.
    - No queue / preemption by design
    """

    def __init__(
        self,
        model,
        max_model_len: int,
        budget_bytes: int,
        max_batch_size: int = 64,
    ):
        self.model = model
        self.max_model_len = max_model_len
        self.budget_bytes = budget_bytes
        self.max_batch_size = max_batch_size
        self.live_sequences: Dict[int, NaiveSeq] = {}
        self.seq_counter = 0
        self._seq_counter_lock = threading.Lock()
        self.rejected_count = 0
        self.peak_live_bytes = 0
        self.peak_live_sequences = 0
        self.over_budget_steps = 0

    def live_bytes(self) -> int:
        """KV bytes actually held by all live sequences together."""
        return sum(cache_nbytes(s.dynamic_cache) for s in self.live_sequences.values() if not s.finished)

    def _finish(self, seq: NaiveSeq, status: str, error: Optional[str] = None) -> None:
        seq.finished = True
        seq.status = status
        seq.error = error
        seq.dynamic_cache = None  # a finished sequence no longer occupies memory

    def _forward(self, input_ids: list[int], cache) -> tuple[torch.Tensor, Any]:
        """One forward of a single sequence: (last-token logits, grown cache)."""
        with torch.inference_mode():
            outputs = self.model(
                torch.tensor([input_ids], dtype=torch.long),
                past_key_values=cache,
                use_cache=True,
            )
        return outputs.logits[0, -1, :].clone(), outputs.past_key_values

    def add_request(self, prompt_ids: list[int], max_tokens: int) -> Sequence:
        """Add a new request. Returns a Sequence-like object."""
        with self._seq_counter_lock:
            self.seq_counter += 1
            seq_id = self.seq_counter

        seq = NaiveSeq(
            seq_id=seq_id,
            prompt_token_ids=prompt_ids,
            max_tokens=max_tokens,
            arrival_time=time.time(),
        )
        public_seq = self._as_sequence(seq)  # validates the prompt before registering
        self.live_sequences[seq_id] = seq
        return public_seq

    @staticmethod
    def _as_sequence(seq: NaiveSeq) -> Sequence:
        out = Sequence(
            seq_id=seq.seq_id,
            prompt_token_ids=seq.prompt_token_ids,
            max_tokens=seq.max_tokens,
        )
        out.output_token_ids = list(seq.output_token_ids)
        return out

    def step(self) -> Dict[str, List[Sequence]]:
        """Execute one step for all live sequences."""
        finished_seqs = []
        running_seqs = []

        # Collect sequences that need processing (not finished, not rejected)
        active = [s for s in self.live_sequences.values() if not s.finished]
        bytes_per_token = kv_bytes_per_token(self.model)

        for seq in active:
            try:
                if seq.status == "waiting":
                    # Prefill; the budget is checked here because this is when the
                    # sequence starts to occupy memory.
                    live = self.live_bytes()
                    needed = (len(seq.prompt_token_ids) + seq.max_tokens) * bytes_per_token
                    if live + needed > self.budget_bytes:
                        self.rejected_count += 1
                        self._finish(seq, "rejected", (
                            f"KV budget: {live} live + {needed} requested > {self.budget_bytes} bytes"
                        ))
                        finished_seqs.append(self._as_sequence(seq))
                        continue
                    input_ids = seq.prompt_token_ids
                    seq.status = "running"
                else:
                    # Decode
                    input_ids = [seq.output_token_ids[-1]]

                logits, seq.dynamic_cache = self._forward(input_ids, seq.dynamic_cache)
                seq.output_token_ids.append(int(torch.argmax(logits)))
                self.peak_live_bytes = max(self.peak_live_bytes, self.live_bytes())

                if len(seq.output_token_ids) >= seq.max_tokens:
                    self._finish(seq, "finished")
                    finished_seqs.append(self._as_sequence(seq))
                else:
                    running_seqs.append(self._as_sequence(seq))

            except Exception as e:
                self._finish(seq, "error", f"{type(e).__name__}: {e}")
                finished_seqs.append(self._as_sequence(seq))

        completed = sum(1 for s in active if s.status == "finished")
        self.peak_live_sequences = max(self.peak_live_sequences, len(running_seqs) + completed)
        if self.live_bytes() > self.budget_bytes:
            self.over_budget_steps += 1
        return {"finished": finished_seqs, "running": running_seqs}

    def has_unfinished_requests(self) -> bool:
        return any(not s.finished for s in self.live_sequences.values())

    def get_results(self) -> Dict[int, RequestResult]:
        return {
            seq_id: RequestResult(
                seq_id=seq_id,
                status=seq.status if seq.finished else "unfinished",
                output_token_ids=list(seq.output_token_ids),
                error=seq.error,
            )
            for seq_id, seq in self.live_sequences.items()
        }

    def get_outputs(self) -> list[list[int]]:
        return ordered_outputs(self)


def ordered_outputs(engine: EngineProtocol) -> list[list[int]]:
    """One entry per submitted request, in submission order.

    Failed requests stay in the list as an empty entry, so index i is always
    request i. Use get_results() to see why a request has no tokens.
    """
    return [
        r.output_token_ids if r.status == "finished" else []
        for _, r in sorted(engine.get_results().items())
    ]


class _SchedulerEngineBase:
    """Request bookkeeping shared by the two LLMEngine-backed variants."""

    engine: LLMEngine

    def __init__(self) -> None:
        self._submitted: Dict[int, Sequence] = {}

    def add_request(self, prompt_ids: list[int], max_tokens: int) -> Sequence:
        seq = self.engine.add_request(prompt_ids, max_tokens)
        self._submitted[seq.seq_id] = seq
        return seq

    def step(self) -> Dict[str, List[Sequence]]:
        return self.engine.step()

    def has_unfinished_requests(self) -> bool:
        return self.engine.has_unfinished_requests()

    def get_results(self) -> Dict[int, RequestResult]:
        return {
            seq_id: RequestResult(
                seq_id=seq_id,
                status="finished" if seq.is_finished() else "unfinished",
                output_token_ids=list(seq.output_token_ids),
            )
            for seq_id, seq in self._submitted.items()
        }

    def get_outputs(self) -> list[list[int]]:
        return ordered_outputs(self)


class PagedEngine(_SchedulerEngineBase):
    """Wraps existing LLMEngine + Scheduler unchanged."""

    def __init__(
        self,
        model,
        max_model_len: int,
        budget_bytes: int,
        block_size: int = 16,
        max_batch_size: int = 64,
        max_num_batched_tokens: Optional[int] = None,
        prefill_chunk_size: Optional[int] = None,
        enable_prefix_cache: bool = False,
    ):
        super().__init__()
        if max_num_batched_tokens is None:
            max_num_batched_tokens = max_model_len

        # Calculate total blocks from budget
        total_blocks = calculate_kv_blocks(
            model.config,
            next(model.parameters()).dtype,
            budget_bytes // (1024 * 1024),  # Convert bytes to MiB
            block_size,
        )

        self.kv_cache_manager = PagedKVCacheManager.from_model_config(
            model.config,
            total_blocks=total_blocks,
            block_size=block_size,
            dtype=next(model.parameters()).dtype,
            device=next(model.parameters()).device,
            enable_prefix_cache=enable_prefix_cache,
        )
        self.scheduler = Scheduler(
            kv_cache_manager=self.kv_cache_manager,
            max_batch_size=max_batch_size,
            max_num_batched_tokens=max_num_batched_tokens,
            block_size=block_size,
            allocator=self.kv_cache_manager.get_allocator(),
            max_model_len=max_model_len,
            prefill_chunk_size=prefill_chunk_size,
        )
        self.engine = LLMEngine(
            kv_cache_manager=self.kv_cache_manager,
            scheduler=self.scheduler,
            model=model,
        )


class ContiguousReservedEngine(_SchedulerEngineBase):
    """Same LLMEngine + Scheduler but with block_size=max_model_len (reserved contiguous)."""

    def __init__(
        self,
        model,
        max_model_len: int,
        budget_bytes: int,
        max_batch_size: int = 64,
        max_num_batched_tokens: Optional[int] = None,
    ):
        super().__init__()
        if max_num_batched_tokens is None:
            max_num_batched_tokens = max_model_len

        block_size = max_model_len  # Single block = full sequence

        total_blocks = calculate_kv_blocks(
            model.config,
            next(model.parameters()).dtype,
            budget_bytes // (1024 * 1024),  # Convert bytes to MiB
            block_size,
        )

        self.kv_cache_manager = PagedKVCacheManager.from_model_config(
            model.config,
            total_blocks=total_blocks,
            block_size=block_size,
            dtype=next(model.parameters()).dtype,
            device=next(model.parameters()).device,
        )
        self.scheduler = Scheduler(
            kv_cache_manager=self.kv_cache_manager,
            max_batch_size=max_batch_size,
            max_num_batched_tokens=max_num_batched_tokens,
            block_size=block_size,
            allocator=self.kv_cache_manager.get_allocator(),
            max_model_len=max_model_len,
        )
        self.engine = LLMEngine(
            kv_cache_manager=self.kv_cache_manager,
            scheduler=self.scheduler,
            model=model,
        )


def make_engine(
    variant: str,
    model,
    max_model_len: int,
    budget_mib: int,
    block_size: int = 16,
    max_batch_size: int = 64,
    max_num_batched_tokens: Optional[int] = None,
    **paged_options,
) -> EngineProtocol:
    """Factory function to create engine variant; paged_options go to the paged one only."""
    budget_bytes = budget_mib * 1024 * 1024

    if variant == "paged":
        return PagedEngine(
            model=model,
            max_model_len=max_model_len,
            budget_bytes=budget_bytes,
            block_size=block_size,
            max_batch_size=max_batch_size,
            max_num_batched_tokens=max_num_batched_tokens,
            **paged_options,
        )
    elif variant == "contiguous-reserved":
        return ContiguousReservedEngine(
            model=model,
            max_model_len=max_model_len,
            budget_bytes=budget_bytes,
            max_batch_size=max_batch_size,
            max_num_batched_tokens=max_num_batched_tokens,
        )
    elif variant == "naive":
        return NaiveDynamicEngine(
            model=model,
            max_model_len=max_model_len,
            budget_bytes=budget_bytes,
            max_batch_size=max_batch_size,
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")


def iter_teacher_forced_logits(
    variant: str,
    model,
    prompt_ids: list[int],
    ref_tokens: list[int],
    max_model_len: int,
    block_size: int = 16,
) -> Iterator[torch.Tensor]:
    """Next-token logits of a variant's own forward path, fed the reference tokens.

    Step t sees prompt + ref_tokens[:t], so logits stay comparable with the
    reference even after a free-running token difference.
    """
    steps = len(ref_tokens)
    if variant == "naive":
        engine = NaiveDynamicEngine(model, max_model_len, budget_bytes=0)
        cache, input_ids = None, prompt_ids
        for token in ref_tokens:
            logits, cache = engine._forward(input_ids, cache)
            yield logits.float()
            input_ids = [token]
        return
    if variant == "contiguous-reserved":
        block_size = max_model_len
    elif variant != "paged":
        raise ValueError(f"Unknown variant: {variant}")
    from bench.correctness import blocks_needed, iter_paged_teacher_forced_logits

    total_blocks = blocks_needed(len(prompt_ids), steps, block_size, margin=0)
    for item in iter_paged_teacher_forced_logits(
        model, prompt_ids, ref_tokens, steps, block_size, total_blocks, max_model_len
    ):
        yield item["logits"]


def max_steps_for(output_lens: Iterable[int]) -> int:
    """Upper bound on engine steps; only a stalled engine should reach it."""
    return 4 * sum(output_lens) + 1000


def load_model_and_tokenizer(model_name: str, dtype: torch.dtype, device: torch.device):
    """Load model and tokenizer."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model = model.to(device)
    model.eval()
    return model, tok


def run_trace(
    engine: EngineProtocol,
    trace_path: Path,
    arrival_rates: List[float] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
    max_requests: Optional[int] = None,
) -> Dict[str, Any]:
    """Run engine on trace file and collect outputs and metrics."""
    rows = load_jsonl(trace_path)
    if max_requests:
        rows = rows[:max_requests]

    # Compute arrival times from gaps (normalized Exp(1))
    def arrival_times(rows, rate):
        if rate <= 0:
            return [0.0 for _ in rows]
        times = []
        t = 0.0
        for row in rows:
            t += float(row.get("arrival_gap", 0.0)) / rate
            times.append(t)
        return times

    # Run at first arrival rate (0.5 req/s) for deterministic results
    rate = arrival_rates[0]
    arrivals = arrival_times(rows, rate)

    # Track outputs and latencies
    outputs = []
    latencies = []
    rss_samples = []

    # Add all requests at once (deterministic, no real-time wait)
    for i, row in enumerate(rows):
        engine.add_request(row["prompt_token_ids"], row["output_len"])

    # Step until all finished
    step_count = 0
    max_steps = max_steps_for(row["output_len"] for row in rows)
    while engine.has_unfinished_requests() and step_count < max_steps:
        step_start = time.perf_counter()
        engine.step()
        step_count += 1

    # Collect outputs: outputs[i] belongs to rows[i]; failures stay visible in statuses
    outputs = engine.get_outputs()
    statuses: Dict[str, int] = {}
    for result in engine.get_results().values():
        statuses[result.status] = statuses.get(result.status, 0) + 1

    return {
        "variant": engine.__class__.__name__,
        "trace": trace_path.name,
        "num_requests": len(rows),
        "outputs": outputs,
        "statuses": statuses,
        "steps": step_count,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test engine variants")
    parser.add_argument("--variant", choices=["paged", "contiguous-reserved", "naive"], default="paged")
    parser.add_argument("--trace", default="bench/traces/const.jsonl")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM-135M-Instruct")
    parser.add_argument("--budget-mib", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()

    set_determinism(42)
    device = resolve_device("cpu")
    dtype = resolve_dtype("fp32")
    model, _ = load_model_and_tokenizer(args.model, dtype, device)

    engine = make_engine(
        variant=args.variant,
        model=model,
        max_model_len=args.max_model_len,
        budget_mib=args.budget_mib,
        block_size=args.block_size,
    )

    trace_path = Path(args.trace)
    result = run_trace(engine, trace_path)
    print(f"{result['num_requests']} requests {result['statuses']} in {result['steps']} steps")