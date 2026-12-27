"""Paged attention on top of the paged KV cache.

The model is driven in flat mode: all sequences of a step are concatenated into
the sequence dimension of a single ``batch_size=1`` tensor, so no padding is
ever materialised. Attention itself is served by a custom implementation
registered in ``ALL_ATTENTION_FUNCTIONS``; it receives the freshly projected
per-layer key/value states, scatters them into the paged blocks and reads the
whole history back out of the same blocks.
"""

from functools import cached_property
from typing import List, NamedTuple, Optional, Sequence as SequenceABC

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from app.memory.manager import GatherIndex, PagedKVCacheManager
from app.scheduler.sequence import Sequence

PAGED_ATTENTION_NAME = "paged"

# Query x context positions from which one attention call per sequence beats one
# call with a mask over the whole batch (measured on a 2-core CPU).
MIN_SPLIT_POSITIONS = 8192


class AttentionPart(NamedTuple):
    """Query tokens [start, end) and the context they attend to."""

    start: int
    end: int
    index: GatherIndex
    mask: Optional[torch.Tensor]
    is_causal: bool


class PagedStepContext:
    """Slot bookkeeping and attention mask for a single engine step."""

    def __init__(
        self,
        store: PagedKVCacheManager,
        sequences: List[Sequence],
        start_positions: List[int],
        new_token_counts: List[int],
    ) -> None:
        if not (len(sequences) == len(start_positions) == len(new_token_counts)):
            raise ValueError(
                f"sequences ({len(sequences)}), start_positions ({len(start_positions)}) "
                f"and new_token_counts ({len(new_token_counts)}) must have the same length"
            )

        self.store = store
        self.sequences = list(sequences)
        self.start_positions = list(start_positions)
        self.new_token_counts = list(new_token_counts)
        self.context_lens = [
            start + count for start, count in zip(start_positions, new_token_counts)
        ]

        self.cu_seqlens = _cumulative_offsets(new_token_counts)
        self.cu_context_offsets = _cumulative_offsets(self.context_lens)

        self.scatter_slots = store.build_slot_mapping(
            self.sequences, self.start_positions, self.new_token_counts
        )
        self._mask: Optional[torch.Tensor] = None

    @property
    def num_query_tokens(self) -> int:
        return int(self.cu_seqlens[-1])

    @property
    def num_context_tokens(self) -> int:
        return int(self.cu_context_offsets[-1])

    @property
    def last_token_indices(self) -> torch.Tensor:
        """Flat index of the last new token of every sequence."""
        return self.cu_seqlens[1:] - 1

    @cached_property
    def gather_index(self) -> GatherIndex:
        return self.store.build_gather_index(self.sequences, self.context_lens)

    @cached_property
    def attention_parts(self) -> List[AttentionPart]:
        positions = self.num_query_tokens * self.num_context_tokens
        if len(self.sequences) > 1 and positions < MIN_SPLIT_POSITIONS:
            mask = self.attention_mask(torch.device(self.store.device))
            return [AttentionPart(0, self.num_query_tokens, self.gather_index, mask, False)]

        parts = []
        offsets = self.cu_seqlens.tolist()
        for i, seq in enumerate(self.sequences):
            start, new, context = self.start_positions[i], self.new_token_counts[i], self.context_lens[i]
            # A whole prompt needs only SDPA's causal flag, which is faster than a
            # mask. A single new token attends to everything before it.
            mask = None
            if start > 0 and new > 1:
                mask = torch.ones(new, context, dtype=torch.bool, device=self.store.device).tril(start)
            parts.append(AttentionPart(
                offsets[i], offsets[i + 1], self.store.build_gather_index([seq], [context]),
                mask, start == 0 and new > 1,
            ))
        return parts

    def position_ids(self, device: torch.device) -> torch.Tensor:
        """Flat per-token positions, restarting at every sequence boundary."""
        positions = []
        for start, count in zip(self.start_positions, self.new_token_counts):
            positions.append(
                torch.arange(start, start + count, dtype=torch.long, device=device)
            )
        if not positions:
            return torch.empty((1, 0), dtype=torch.long, device=device)
        return torch.cat(positions).unsqueeze(0)

    def attention_mask(self, device: torch.device) -> torch.Tensor:
        """Block-diagonal causal mask over the concatenated batch.

        Returns a boolean ``(1, 1, num_query_tokens, num_context_tokens)`` mask
        where ``True`` marks an attended key position.
        """
        if self._mask is not None and self._mask.device == device:
            return self._mask

        query_index = _sequence_index(self.new_token_counts, device)
        context_index = _sequence_index(self.context_lens, device)

        cu_seqlens = self.cu_seqlens.to(device)
        cu_context_offsets = self.cu_context_offsets.to(device)
        starts = torch.tensor(self.start_positions, dtype=torch.long, device=device)

        query_position = torch.arange(self.num_query_tokens, device=device)
        query_position = query_position - cu_seqlens[query_index] + starts[query_index]

        context_position = torch.arange(self.num_context_tokens, device=device)
        context_position = context_position - cu_context_offsets[context_index]

        same_sequence = context_index.unsqueeze(0) == query_index.unsqueeze(1)
        within_causal_window = context_position.unsqueeze(0) <= query_position.unsqueeze(1)

        self._mask = (same_sequence & within_causal_window).unsqueeze(0).unsqueeze(0)
        return self._mask


def _cumulative_offsets(counts: List[int]) -> torch.Tensor:
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    return torch.tensor(offsets, dtype=torch.long)


def _sequence_index(counts: List[int], device: torch.device) -> torch.Tensor:
    """Map every concatenated token back to the index of its own sequence."""
    if not counts:
        return torch.empty((0,), dtype=torch.long, device=device)
    return torch.repeat_interleave(
        torch.arange(len(counts), dtype=torch.long, device=device),
        torch.tensor(counts, dtype=torch.long, device=device),
    )


def paged_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    context: PagedStepContext = module.paged_context
    store: PagedKVCacheManager = context.store
    layer_idx = module.layer_idx

    new_keys = key.squeeze(0).transpose(0, 1)
    new_values = value.squeeze(0).transpose(0, 1)
    store.scatter_layer_kv(layer_idx, new_keys, new_values, context.scatter_slots)

    scale = scaling if scaling is not None else module.scaling
    outputs = []
    for part in context.attention_parts:
        part_keys = store.gather_layer_keys(layer_idx, part.index).unsqueeze(0).transpose(1, 2)
        part_values = store.gather_layer_values(layer_idx, part.index).unsqueeze(0).transpose(1, 2)
        outputs.append(F.scaled_dot_product_attention(
            query[:, :, part.start:part.end],
            part_keys,
            part_values,
            attn_mask=part.mask,
            dropout_p=dropout,
            is_causal=part.is_causal,
            scale=scale,
            enable_gqa=part_keys.shape[1] != query.shape[1],
        ))
    attn_output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)

    return attn_output.transpose(1, 2).contiguous(), None


def register_paged_attention(model) -> None:
    """Route every decoder layer of ``model`` through the paged attention."""
    ALL_ATTENTION_FUNCTIONS.register(PAGED_ATTENTION_NAME, paged_attention_forward)
    for layer in _decoder_layers(model):
        layer.self_attn.paged_context = None
    model.config._attn_implementation = PAGED_ATTENTION_NAME


def run_paged_forward(
    model,
    context: PagedStepContext,
    input_ids: torch.Tensor,
    last_only: bool = False,
) -> torch.Tensor:
    """Run one flat forward pass whose KV lands in the paged blocks.

    With ``last_only`` the logits hold one row per sequence, for its last token.
    """
    decoder = _decoder(model)
    for layer in decoder.layers:
        layer.self_attn.paged_context = context

    position_ids = context.position_ids(input_ids.device)
    outputs = model(
        input_ids,
        position_ids=position_ids,
        use_cache=False,
        logits_to_keep=context.last_token_indices.to(input_ids.device) if last_only else 0,
    )
    return outputs.logits


def _decoder(model) -> torch.nn.Module:
    for attribute in ("model", "transformer", "base_model"):
        candidate = getattr(model, attribute, None)
        if candidate is not None and hasattr(candidate, "layers"):
            return candidate
    return model


def _decoder_layers(model) -> SequenceABC[torch.nn.Module]:
    return _decoder(model).layers
