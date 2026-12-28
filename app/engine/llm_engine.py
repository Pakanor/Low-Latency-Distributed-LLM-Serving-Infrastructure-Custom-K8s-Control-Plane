import logging
import asyncio
import threading
import time
import torch
from typing import Collection, Dict, List, Optional, Tuple, Union
from app.scheduler.sequence import Sequence, SequenceStatus
from app.scheduler.scheduler import Scheduler
from app.memory.manager import PagedKVCacheManager
from app.model.client import K8sModelClient
from app.engine.metrics import EngineMetrics
from app.engine.sampling import sample_token
from app.model.paged_attention import (
    PagedStepContext,
    register_paged_attention,
    run_paged_forward,
)

logger = logging.getLogger(__name__)


class LLMEngine:
    def __init__(
        self,
        kv_cache_manager: PagedKVCacheManager,
        scheduler: Scheduler,
        model_client: Optional[K8sModelClient] = None,
        model=None,
    ) -> None:
        if model is None and model_client is not None and (
            kv_cache_manager.prefix_cache is not None or scheduler.prefill_chunk_size is not None
        ):
            raise ValueError("The remote model client needs whole prompts: no prefix cache, no prefill chunks")
        self.kv_cache_manager = kv_cache_manager
        self.scheduler = scheduler
        self.model_client = model_client
        self.model = model
        self.metrics = EngineMetrics()
        self.seq_counter = 0
        self._seq_counter_lock = threading.Lock()
        self._scheduler_lock = threading.Lock()
        self.update_event: Optional[asyncio.Event] = None
        self._paged_attention_registered = False

    @property
    def model_device(self) -> torch.device:
        if self.model is None:
            return torch.device("cpu")
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def add_request(
        self,
        prompt_token_ids: List[int],
        max_tokens: int = 128,
        deadline: Optional[float] = None,
        eos_token_id: Optional[Union[int, Collection[int]]] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: Optional[int] = None,
    ) -> Sequence:
        with self._seq_counter_lock:
            self.seq_counter += 1
            seq_id = self.seq_counter
        seq = Sequence(
            seq_id=seq_id,
            prompt_token_ids=prompt_token_ids,
            max_tokens=max_tokens,
            deadline=deadline,
            eos_token_id=eos_token_id,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        if temperature > 0 and (
            self.model is None or not callable(getattr(self.model, "forward", None))
        ):
            raise ValueError("temperature > 0 needs a local model: the remote model client only decodes greedily")
        with self._scheduler_lock:
            self.scheduler.add_sequence(seq)
        return seq

    def sweep_abandoned(self) -> List[Sequence]:
        with self._scheduler_lock:
            if self.scheduler is None:
                return []
            freed: List[Sequence] = []
            now = time.monotonic()
            for seq in list(self.scheduler.running) + list(self.scheduler.waiting):
                # Deadline first: a handler that times out also sets abandon_requested.
                if seq.deadline is not None and now >= seq.deadline:
                    self._free(seq, "timeout")
                    freed.append(seq)
                elif seq.abandon_requested:
                    self._free(seq)
                    freed.append(seq)
            return freed

    def has_unfinished_requests(self) -> bool:
        with self._scheduler_lock:
            return self.scheduler.has_unfinished_sequences()

    def _local_generate_step(
        self,
        seq_id: int,
        input_ids: List[int],
        is_prefill: bool = False,
        seq: Optional[Sequence] = None,
    ) -> Tuple[int, Optional[Tuple[torch.Tensor, ...]]]:
        past_kv = None
        if not is_prefill and seq is not None and self.kv_cache_manager is not None and seq.block_table is not None:
            read_len = seq.block_table.get_tokens_count() - 1
            past_kv = self.kv_cache_manager.gather_kv_cache(seq, read_len=read_len)

        if self.model is None or not callable(getattr(self.model, "forward", None)):
            assert self.model_client is not None
            result = self.model_client.generate_step_tensor(
                seq_id=seq_id,
                input_ids=input_ids,
                past_key_values=past_kv,
            )
            new_past_kv = result.get("past_key_values")
            if seq is not None and new_past_kv is not None and self.kv_cache_manager is not None:
                self._write_paged_kv_cache(seq, new_past_kv, is_prefill=is_prefill)
            return result["next_token_id"], new_past_kv

        with torch.no_grad():
            input_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
            outputs = self.model(input_tensor, past_key_values=past_kv, use_cache=True)
            next_token_id = self._pick_token(outputs.logits[0, -1, :], seq)
            self._write_paged_kv_cache(seq, outputs.past_key_values, is_prefill=is_prefill)
        return next_token_id, outputs.past_key_values

    @staticmethod
    def _pick_token(logits: torch.Tensor, seq: Optional[Sequence]) -> int:
        if seq is None:
            return sample_token(logits)
        return sample_token(logits, seq.temperature, seq.top_p, seq.generator)

    def _write_paged_kv_cache(
        self,
        seq: Sequence,
        past_key_values: Tuple[torch.Tensor, ...],
        is_prefill: bool = False,
    ) -> None:
        """Write model's KV cache to PagedKVCacheManager's contiguous tensors."""
        if self.kv_cache_manager is None or seq.block_table is None:
            return

        num_layers = len(past_key_values)
        keys_list = []
        values_list = []

        for layer_idx in range(num_layers):
            key = past_key_values[layer_idx][0]
            value = past_key_values[layer_idx][1]
            key = key.squeeze(0).transpose(0, 1)
            value = value.squeeze(0).transpose(0, 1)
            keys_list.append(key)
            values_list.append(value)

        keys = torch.stack(keys_list)
        values = torch.stack(values_list)

        if is_prefill:
            self.kv_cache_manager.write_prefix_kv(seq, keys, values)
        else:
            last_keys = keys[:, -1]
            last_values = values[:, -1]
            self.kv_cache_manager.write_single_token_kv(seq, last_keys, last_values)

    @staticmethod
    def _group_inputs(sequences: List[Sequence]) -> Tuple[List[List[int]], List[int]]:
        """Tokens each sequence contributes to this step, and where they land."""
        start_positions = [seq.num_computed - seq.num_scheduled for seq in sequences]
        token_lists = [
            seq.get_token_ids()[start:seq.num_computed]
            for seq, start in zip(sequences, start_positions)
        ]
        return token_lists, start_positions

    def _ensure_paged_attention(self) -> None:
        if self._paged_attention_registered:
            return
        register_paged_attention(self.model)
        self._paged_attention_registered = True

    def _paged_forward(self, sequences: List[Sequence]) -> torch.Tensor:
        """Logits after the last scheduled token of every sequence, one row each."""
        self._ensure_paged_attention()

        token_lists, start_positions = self._group_inputs(sequences)
        flat_input = torch.tensor(
            [token for tokens in token_lists for token in tokens],
            dtype=torch.long,
            device=self.model_device,
        ).unsqueeze(0)

        context = PagedStepContext(
            self.kv_cache_manager,
            sequences,
            start_positions,
            [len(tokens) for tokens in token_lists],
        )
        with torch.inference_mode():
            return run_paged_forward(self.model, context, flat_input, last_only=True)[0]

    def _run_group(self, sequences: List[Sequence], is_prefill: bool) -> List[Sequence]:
        """Run the scheduled tokens and append the new ones. Returns the failed sequences."""
        if self.model is None or not callable(getattr(self.model, "forward", None)):
            return self._run_remote(sequences, is_prefill)
        try:
            logits = self._paged_forward(sequences)
        except Exception:
            if len(sequences) > 1:
                # One bad request must not end the others. Writing KV again is harmless.
                logger.exception("Forward pass failed, running its sequences one by one")
                return [f for seq in sequences for f in self._run_group([seq], is_prefill)]
            return self._log_failed(sequences[0])

        failed: List[Sequence] = []
        for row, seq in zip(logits, sequences):
            try:
                self.kv_cache_manager.cache_computed_blocks(seq)
                if seq.num_computed == seq.total_len:  # otherwise more of the prompt is left
                    self._append_token(seq, self._pick_token(row, seq))
            except Exception:
                failed.extend(self._log_failed(seq))
        return failed

    def _run_remote(self, sequences: List[Sequence], is_prefill: bool) -> List[Sequence]:
        failed: List[Sequence] = []
        for seq, tokens in zip(sequences, self._group_inputs(sequences)[0]):
            try:
                token, _ = self._local_generate_step(seq.seq_id, tokens, is_prefill=is_prefill, seq=seq)
                self._append_token(seq, token)
            except Exception:
                failed.extend(self._log_failed(seq))
        return failed

    def _append_token(self, seq: Sequence, token_id: int) -> None:
        seq.append_token(token_id)
        self.metrics.on_token(seq)

    def _free(self, seq: Sequence, reason: str = "abort") -> None:
        self.scheduler.free_sequence(seq, reason)
        self.metrics.on_finished(seq)

    @staticmethod
    def _log_failed(seq: Sequence) -> List[Sequence]:
        # Its slots are reserved but the KV may be unwritten: not resumable.
        logger.exception("Forward pass failed, ending sequence %s", seq.seq_id)
        return [seq]

    def step(self) -> Dict[str, List[Sequence]]:
        with self._scheduler_lock:
            try:
                outputs = self.scheduler.schedule()
            except RuntimeError as e:
                logger.warning(f"Scheduler OOM, skipping step: {e}")
                return {"finished": [], "running": []}

            prefills = outputs.scheduled_prefills
            decodes = outputs.scheduled_decodes
            failed: List[Sequence] = list(outputs.failed_sequences)
            all_active_seqs = failed + prefills + decodes
            for seq in prefills:
                self.metrics.on_scheduled(seq)

            if not all_active_seqs:
                return {"finished": [], "running": []}

        for sequences, is_prefill in ((prefills, True), (decodes, False)):
            if sequences:
                failed.extend(self._run_group(sequences, is_prefill))

        with self._scheduler_lock:
            for seq in failed:
                seq.finish("error")  # freed below, with the other finished ones

            finished = [s for s in all_active_seqs if s.status == SequenceStatus.FINISHED]
            running = [s for s in all_active_seqs if s.status == SequenceStatus.RUNNING]

            for seq in finished:
                self._free(seq)

            if self.update_event is not None:
                self.update_event.set()

            return {"finished": finished, "running": running}
