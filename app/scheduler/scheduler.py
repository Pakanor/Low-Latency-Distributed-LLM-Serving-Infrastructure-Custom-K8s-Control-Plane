import bisect
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from app.config import DEFAULT_CONFIG
from app.scheduler.sequence import Sequence, SequenceStatus

logger = logging.getLogger(__name__)

MAX_ALLOCATION_FAILURES = 3


@dataclass
class SchedulerOutputs:
    scheduled_prefills: List[Sequence]
    scheduled_decodes: List[Sequence]
    ignored_sequences: List[Sequence]
    # Given up on; the caller must end them.
    failed_sequences: List[Sequence] = field(default_factory=list)


class Scheduler:
    def __init__(
        self,
        kv_cache_manager=None,
        max_batch_size: int = 8,
        max_num_batched_tokens: int = DEFAULT_CONFIG.max_model_len,
        page_allocator=None,
        block_size: Optional[int] = None,
        allocator=None,
        max_model_len: Optional[int] = DEFAULT_CONFIG.max_model_len,
        prefill_chunk_size: Optional[int] = None,
        max_bypasses: int = 8,
    ) -> None:
        self.kv_cache_manager = kv_cache_manager
        self.allocator = (
            allocator
            or page_allocator
            or (kv_cache_manager.get_allocator() if kv_cache_manager is not None else None)
        )
        if self.allocator is None:
            raise ValueError("Scheduler requires a PageAllocator or KV cache manager")
        self.block_size = block_size or getattr(kv_cache_manager, "block_size", None)
        if not self.block_size or self.block_size <= 0:
            raise ValueError("Scheduler requires a positive block_size")
        if max_model_len is None or max_model_len <= 0:
            raise ValueError("Scheduler requires max_model_len")
        if prefill_chunk_size is not None and prefill_chunk_size <= 0:
            raise ValueError("prefill_chunk_size must be greater than zero or None")
        self.max_batch_size = max_batch_size
        # Most prompt tokens computed in a step that also decodes. None: whole prompts only.
        self.prefill_chunk_size = prefill_chunk_size
        self.max_bypasses = max_bypasses
        self._arrivals = 0
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_model_len = max_model_len
        self.preemption_count = 0
        self.preemption_counts: dict[int, int] = {}

        self.waiting: List[Sequence] = []
        self.running: List[Sequence] = []

    def add_sequence(self, seq: Sequence) -> None:
        if self.max_model_len is not None and seq.total_len + seq.max_tokens > self.max_model_len:
            raise ValueError(
                f"Sequence {seq.seq_id} exceeds max_model_len: "
                f"prompt+max_tokens ({seq.total_len + seq.max_tokens}) > {self.max_model_len}"
            )
        if self.prefill_chunk_size is None and seq.total_len > self.max_num_batched_tokens:
            raise ValueError(
                f"Sequence {seq.seq_id} exceeds max_num_batched_tokens: "
                f"prompt ({seq.total_len}) > {self.max_num_batched_tokens}"
            )
        total_blocks = self.allocator.get_total_blocks()
        required_blocks = (
            seq.total_len + seq.max_tokens + self.block_size - 1
        ) // self.block_size
        if required_blocks > total_blocks:
            raise ValueError(
                f"Sequence {seq.seq_id} requires {required_blocks} blocks for "
                f"prompt+max_tokens ({seq.total_len + seq.max_tokens}) but the "
                f"KV cache pool has only {total_blocks} blocks"
            )
        self._arrivals += 1
        seq.arrival = self._arrivals
        self.waiting.append(seq)

    def has_unfinished_sequences(self) -> bool:
        return bool(self.waiting or self.running)

    def _allocate_prefix(self, seq: Sequence) -> None:
        if self.kv_cache_manager is not None:
            self.kv_cache_manager.allocate_prefix_blocks(seq)
            return

        raise RuntimeError("Scheduler requires kv_cache_manager for block allocation")

    def _free_blocks(self, seq: Sequence) -> None:
        if self.kv_cache_manager is not None:
            self.kv_cache_manager.free_sequence(seq)
            return

        raise RuntimeError("Scheduler requires kv_cache_manager for block freeing")

    def schedule(self) -> SchedulerOutputs:
        """Pick the work of one step and reserve its blocks.

        ``seq.num_scheduled`` tells how many tokens of each sequence to compute;
        they end at ``seq.num_computed``. The caller must run all of them.
        """
        for seq in [s for s in self.running if s.is_finished()]:
            self._free_blocks(seq)
            self.running.remove(seq)
        self.running.sort(key=lambda s: s.arrival)

        decodes = self._schedule_decodes()
        budget = self.max_num_batched_tokens - len(decodes)
        if decodes and self.prefill_chunk_size is not None:
            # Running sequences wait for the whole step, so keep it short.
            budget = min(budget, self.prefill_chunk_size)

        prefills: List[Sequence] = []
        for seq in self.running:
            if self._is_prefilling(seq) and budget > 0:
                budget -= self._schedule_prefill(seq, budget)
                prefills.append(seq)

        ignored, failed = self._admit_waiting(decodes, prefills, budget)
        return SchedulerOutputs(
            scheduled_prefills=prefills,
            scheduled_decodes=decodes,
            ignored_sequences=ignored,
            failed_sequences=failed,
        )

    @staticmethod
    def _is_prefilling(seq: Sequence) -> bool:
        return seq.block_table is not None and seq.num_computed < seq.block_table.get_tokens_count()

    @staticmethod
    def _schedule_prefill(seq: Sequence, budget: int) -> int:
        seq.num_scheduled = min(budget, seq.total_len - seq.num_computed)
        seq.num_computed += seq.num_scheduled
        return seq.num_scheduled

    def _schedule_decodes(self) -> List[Sequence]:
        decodes: List[Sequence] = []
        index = 0
        # Oldest first; _make_room may shorten the list, but only from the end.
        while index < len(self.running) and len(decodes) < self.max_batch_size:
            seq = self.running[index]
            if self._is_prefilling(seq):
                index += 1
                continue
            if seq.block_table is not None:
                tokens = seq.block_table.get_tokens_count()
                if tokens > 0 and tokens % self.block_size == 0 and not self._make_room(seq):
                    break
                self.kv_cache_manager.allocate_slot_for_next_token(seq)
                seq.num_scheduled = 1
                seq.num_computed = seq.block_table.get_tokens_count()
            decodes.append(seq)
            index += 1
        return decodes

    def _make_room(self, seq: Sequence) -> bool:
        """Free a block for ``seq`` by preempting the newest sequences.

        The oldest one is never preempted for a newer one, so it always finishes.
        False means that ``seq`` was itself the newest and had to go.
        """
        while not self.kv_cache_manager.has_available_block():
            victim = self.running.pop()
            self._preempt(victim)
            if victim is seq:
                return False
        return True

    def _preempt(self, seq: Sequence) -> None:
        seq.status = SequenceStatus.WAITING
        self._free_blocks(seq)
        self.preemption_count += 1
        self.preemption_counts[seq.seq_id] = self.preemption_counts.get(seq.seq_id, 0) + 1
        bisect.insort(self.waiting, seq, key=lambda s: s.arrival)

    def _admit_waiting(
        self, decodes: List[Sequence], prefills: List[Sequence], budget: int
    ) -> Tuple[List[Sequence], List[Sequence]]:
        """Admit in order of arrival, letting smaller requests pass one that does not fit.

        A request can be passed max_bypasses times. Then nothing behind it is
        admitted: the running sequences drain, so its turn always comes.
        """
        chunked = self.prefill_chunk_size is not None
        skipped: List[Sequence] = []
        failed: List[Sequence] = []
        i = 0
        while i < len(self.waiting) and len(self.running) < self.max_batch_size:
            seq = self.waiting[i]
            if chunked and budget <= 0:
                break
            # Without chunks a preempted sequence can outgrow the token budget.
            # It is recomputed alone, once everything else has drained.
            over_budget = not chunked and seq.total_len > self.max_num_batched_tokens
            if over_budget and (decodes or prefills):
                break

            cached = self.kv_cache_manager.cached_tokens_if_admissible(seq)
            fits_budget = chunked or over_budget or (
                cached is not None and seq.total_len - cached <= budget
            )
            if cached is None or not fits_budget:
                if seq.times_bypassed >= self.max_bypasses:
                    break
                skipped.append(seq)
                i += 1
                continue

            try:
                self._allocate_prefix(seq)
            except Exception:
                # This step's reserved slots must still be run. Try again later,
                # but not for ever.
                logger.exception("Prefix allocation failed for sequence %s", seq.seq_id)
                self._free_blocks(seq)
                seq.allocation_failures += 1
                if seq.allocation_failures >= MAX_ALLOCATION_FAILURES:
                    self.waiting.pop(i)
                    failed.append(seq)
                else:
                    skipped.append(seq)
                    i += 1
                continue

            self.waiting.pop(i)
            seq.status = SequenceStatus.RUNNING
            seq.allocation_failures = 0
            seq.times_bypassed = 0
            for other in skipped:
                other.times_bypassed += 1
            self.running.append(seq)
            prefills.append(seq)
            budget -= self._schedule_prefill(seq, seq.total_len if over_budget else budget)

        return skipped + self.waiting[i:], failed

    def free_sequence(self, seq: Sequence, reason: str = "abort") -> None:
        self._free_blocks(seq)
        seq.finish(reason)
        if seq in self.running:
            self.running.remove(seq)
        if seq in self.waiting:
            self.waiting.remove(seq)

    def is_full(self) -> bool:
        if self.kv_cache_manager is not None:
            return not self.kv_cache_manager.has_available_block()
        return self.allocator.get_num_free_blocks() < 1
