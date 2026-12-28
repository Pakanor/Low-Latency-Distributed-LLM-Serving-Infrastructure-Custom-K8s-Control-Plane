import math
import time
from enum import Enum
from typing import Collection, List, Optional, Union
import llm_allocator_cpp
import torch


class SequenceStatus(Enum):
    WAITING = "WAITING"
    RUNNING = "RUNNING"
    FINISHED = "FINISHED"


class Sequence:
    def __init__(
        self,
        seq_id: int,
        prompt: str = "",
        prompt_token_ids: Optional[List[int]] = None,
        max_tokens: int = 128,
        eos_token_id: Optional[Union[int, Collection[int]]] = None,
        deadline: Optional[float] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        self.seq_id = seq_id
        self.prompt = prompt
        self.prompt_token_ids = list(prompt_token_ids or [])
        if not prompt_token_ids and not prompt:
            raise ValueError(f"Sequence {seq_id}: Prompt and prompt_token_ids cannot be both empty.")
        if not (math.isfinite(temperature) and temperature >= 0):
            raise ValueError(f"Sequence {seq_id}: temperature must be >= 0, got {temperature}")
        if not 0 < top_p <= 1:
            raise ValueError(f"Sequence {seq_id}: top_p must be in (0, 1], got {top_p}")

        self.output_token_ids: List[int] = []
        self.status = SequenceStatus.WAITING
        self.created_time = time.time()
        # time.monotonic() values for the latency metrics.
        self.created_at = time.monotonic()
        self.scheduled_at: Optional[float] = None
        self.last_token_at: Optional[float] = None
        self.max_tokens = max_tokens
        self.eos_token_id = eos_token_id
        if eos_token_id is None:
            eos_token_id = ()
        elif isinstance(eos_token_id, int):
            eos_token_id = (eos_token_id,)
        self._eos_token_ids = frozenset(eos_token_id)
        self.block_table: Optional[llm_allocator_cpp.SequenceBlockTable] = None
        # Tokens whose KV is in the blocks once the current step has run, and
        # how many of them that step computes.
        self.num_computed = 0
        self.num_scheduled = 0
        # Prefix digests of the full blocks, see PrefixCache.
        self.block_digests: List[bytes] = []
        self.num_cached_blocks = 0
        # Scheduler bookkeeping.
        self.arrival = 0
        self.times_bypassed = 0
        self.allocation_failures = 0
        # Compare only with time.monotonic(): this is not a wall-clock time.
        self.deadline = deadline
        self.temperature = temperature
        self.top_p = top_p
        # None draws from torch's global generator.
        self.generator: Optional[torch.Generator] = None
        if seed is not None:
            self.generator = torch.Generator().manual_seed(seed)
        self.abandon_requested: bool = False
        # Why the sequence ended: "stop", "length", "timeout", "abort" or "error".
        self.finish_reason: Optional[str] = None

    def get_len(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def total_len(self) -> int:
        return self.get_len()

    def get_token_ids(self) -> List[int]:
        return self.prompt_token_ids + self.output_token_ids

    def append_token(self, token_id: int) -> None:
        self.output_token_ids.append(token_id)
        if token_id in self._eos_token_ids:
            self.finish("stop")
        elif len(self.output_token_ids) >= self.max_tokens:
            self.finish("length")

    def finish(self, reason: str) -> None:
        """Mark the sequence finished; the first reason given is the one kept."""
        if self.finish_reason is None:
            self.finish_reason = reason
        self.status = SequenceStatus.FINISHED

    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED