import torch
import llm_allocator_cpp
from typing import List, NamedTuple, Tuple, Optional, Union
from app.memory.prefix_cache import PrefixCache, extend_block_digests
from app.scheduler.sequence import Sequence
from app.memory.strategies import (
    KVCacheMemoryStrategy,
    detect_strategy,
    strategy_from_device,
)


class BlockIndex(NamedTuple):
    """Whole blocks to copy, then trimmed to the tokens in use."""

    blocks: torch.Tensor
    num_tokens: int


# How to read a step's KV back: a slice is a view of the pool, the others copy.
GatherIndex = Union[slice, BlockIndex, torch.Tensor]


class PagedKVCacheManager:
    @classmethod
    def from_model_config(
        cls,
        config,
        total_blocks: int,
        block_size: int,
        dtype: torch.dtype = torch.float32,
        device: Optional[Union[str, torch.device]] = None,
        strategy: Optional[KVCacheMemoryStrategy] = None,
        enable_prefix_cache: bool = False,
    ) -> "PagedKVCacheManager":
        num_attention_heads = config.num_attention_heads
        num_kv_heads = getattr(config, "num_key_value_heads", num_attention_heads)
        head_dim = getattr(config, "head_dim", None)
        if head_dim is None:
            head_dim = config.hidden_size // num_attention_heads
        return cls(
            total_blocks=total_blocks,
            block_size=block_size,
            num_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            num_layers=config.num_hidden_layers,
            device=device,
            strategy=strategy,
            enable_prefix_cache=enable_prefix_cache,
        )

    def __init__(
        self,
        total_blocks: int,
        block_size: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        num_layers: int = 1,
        device: Optional[Union[str, torch.device]] = None,
        strategy: Optional[KVCacheMemoryStrategy] = None,
        enable_prefix_cache: bool = False,
    ) -> None:
        self.block_size = block_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.dtype = dtype

        if strategy is not None:
            self.strategy = strategy
        elif device is not None:
            self.strategy = strategy_from_device(device)
        else:
            self.strategy = detect_strategy()

        bytes_per_token = num_layers * num_heads * head_dim * dtype.itemsize * 2
        self.allocator = llm_allocator_cpp.PageAllocator(
            total_blocks, block_size, bytes_per_token
        )

        self.prefix_cache = PrefixCache(self.allocator) if enable_prefix_cache else None
        # Prompt tokens looked up in the prefix cache and found there.
        self.prefix_query_tokens = 0
        self.prefix_hit_tokens = 0

        self.key_cache, self.value_cache = self.strategy.allocate_cache(
            total_blocks, block_size, num_layers, num_heads, head_dim, dtype
        )

    @property
    def device(self) -> str:
        return str(self.strategy.device)

    def get_allocator(self) -> llm_allocator_cpp.PageAllocator:
        return self.allocator

    def init_sequence_table(self, seq: Sequence) -> None:
        if seq.block_table is None:
            seq.block_table = llm_allocator_cpp.SequenceBlockTable(self.allocator)

    def allocate_prefix_blocks(self, seq: Sequence) -> None:
        self.init_sequence_table(seq)
        assert seq.block_table is not None

        if self.prefix_cache is not None and seq.block_table.get_tokens_count() == 0:
            cached = self._cached_prefix(seq)
            for block in cached:
                seq.block_table.append_shared_block(block)
            self.prefix_cache.touch(seq.block_digests[:len(cached)])
            seq.num_computed = len(cached) * self.block_size
            self.prefix_query_tokens += seq.total_len
            self.prefix_hit_tokens += seq.num_computed

        self._reclaim(self._blocks_for(seq.total_len) - len(seq.block_table.get_physical_blocks()))
        tokens_count = seq.block_table.get_tokens_count()
        needed_tokens = seq.total_len - tokens_count
        for _ in range(needed_tokens):
            seq.block_table.append_token()

    def allocate_slot_for_next_token(self, seq: Sequence) -> None:
        assert seq.block_table is not None
        if seq.block_table.get_tokens_count() % self.block_size == 0:
            self._reclaim(1)
        seq.block_table.append_token()

    def num_available_blocks(self) -> int:
        """Free blocks plus the cached ones that no sequence uses."""
        evictable = self.prefix_cache.num_evictable() if self.prefix_cache is not None else 0
        return self.allocator.get_num_free_blocks() + evictable

    def has_available_block(self) -> bool:
        return self.allocator.get_num_free_blocks() > 0 or self.num_available_blocks() > 0

    def cached_tokens_if_admissible(self, seq: Sequence) -> Optional[int]:
        """Tokens of ``seq`` the prefix cache holds, or None if the rest does not fit."""
        cached = self._cached_prefix(seq)
        missing = self._blocks_for(seq.total_len) - len(cached)
        missing -= self.allocator.get_num_free_blocks()
        if missing > 0 and (
            self.prefix_cache is None or missing > self.prefix_cache.num_evictable(keep=cached)
        ):
            return None
        return len(cached) * self.block_size

    def cache_computed_blocks(self, seq: Sequence) -> None:
        """Offer the full blocks of ``seq`` to later requests. Call once their KV is written."""
        if self.prefix_cache is None or seq.block_table is None:
            return
        full_blocks = seq.num_computed // self.block_size
        if full_blocks <= seq.num_cached_blocks:
            return
        digests = extend_block_digests(seq.block_digests, seq.get_token_ids(), self.block_size)
        blocks = seq.block_table.get_physical_blocks()
        for index in range(seq.num_cached_blocks, full_blocks):
            self.prefix_cache.insert(digests[index], blocks[index])
        self.prefix_cache.touch(digests[:full_blocks])
        seq.num_cached_blocks = full_blocks

    def _cached_prefix(self, seq: Sequence) -> List[int]:
        if self.prefix_cache is None:
            return []
        digests = extend_block_digests(seq.block_digests, seq.get_token_ids(), self.block_size)
        # The last token is always computed: its logits give the next one.
        return self.prefix_cache.match(digests[:(seq.total_len - 1) // self.block_size])

    def _blocks_for(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def _reclaim(self, needed_blocks: int) -> None:
        """Evict cached blocks until ``needed_blocks`` are free, if possible."""
        missing = needed_blocks - self.allocator.get_num_free_blocks()
        if self.prefix_cache is not None and missing > 0:
            self.prefix_cache.evict(missing)

    def free_sequence(self, seq: Sequence) -> None:
        if seq.block_table is not None:
            seq.block_table.release()
            seq.block_table = None
        seq.num_computed = 0
        seq.num_scheduled = 0
        seq.num_cached_blocks = 0

    def build_slot_mapping(
        self,
        sequences: List[Sequence],
        start_tokens: List[int],
        token_counts: List[int],
    ) -> torch.Tensor:
        if not (len(sequences) == len(start_tokens) == len(token_counts)):
            raise ValueError(
                f"sequences ({len(sequences)}), start_tokens ({len(start_tokens)}) "
                f"and token_counts ({len(token_counts)}) must have the same length"
            )

        if not sequences:
            return torch.empty((0,), dtype=torch.long, device=self.device)

        chunks = []
        for seq, start, count in zip(sequences, start_tokens, token_counts):
            if seq.block_table is None:
                raise ValueError(f"Sequence {seq.seq_id} has no block table")
            chunk = self._sequence_slots(seq, start, count)
            if chunk.numel() > 0:
                chunks.append(chunk)
        if not chunks:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        return torch.cat(chunks)

    def build_gather_index(self, sequences: List[Sequence], token_counts: List[int]) -> GatherIndex:
        """Cheapest way to read the first ``token_counts`` tokens of every sequence.

        One sequence needs no copy if its blocks are consecutive, and a copy of
        whole blocks otherwise. Several sequences are packed token by token: a
        block copy per sequence is slower for short ones.
        """
        if len(sequences) != 1 or token_counts[0] == 0:
            return self.build_slot_mapping(sequences, [0] * len(sequences), token_counts)

        seq, num_tokens = sequences[0], token_counts[0]
        if seq.block_table is None:
            raise ValueError(f"Sequence {seq.seq_id} has no block table")
        if num_tokens > seq.block_table.get_tokens_count():
            raise ValueError(f"Sequence {seq.seq_id}: {num_tokens} tokens exceed the allocated ones")

        num_blocks = (num_tokens + self.block_size - 1) // self.block_size
        blocks = seq.block_table.get_physical_blocks()[:num_blocks]
        first = blocks[0]
        if blocks == list(range(first, first + num_blocks)):
            start = first * self.block_size
            return slice(start, start + num_tokens)
        return BlockIndex(torch.tensor(blocks, dtype=torch.long, device=self.device), num_tokens)

    def scatter_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        self._validate_token_tensors(
            keys,
            values,
            (slot_mapping.numel(), self.num_layers, self.num_heads, self.head_dim),
        )

        for layer_idx in range(self.num_layers):
            self.scatter_layer_kv(
                layer_idx,
                keys[:, layer_idx],
                values[:, layer_idx],
                slot_mapping,
            )

    def scatter_layer_kv(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        self._validate_layer_idx(layer_idx)
        self._validate_token_tensors(
            keys,
            values,
            (slot_mapping.numel(), self.num_heads, self.head_dim),
        )

        if slot_mapping.numel() == 0:
            return

        self.key_cache[layer_idx].view(-1, self.num_heads, self.head_dim)[slot_mapping] = keys
        self.value_cache[layer_idx].view(-1, self.num_heads, self.head_dim)[slot_mapping] = values

    def gather_layer_keys(self, layer_idx: int, index: GatherIndex) -> torch.Tensor:
        return self._gather_layer(self.key_cache, layer_idx, index)

    def gather_layer_values(self, layer_idx: int, index: GatherIndex) -> torch.Tensor:
        return self._gather_layer(self.value_cache, layer_idx, index)

    def write_prefix_kv(
        self,
        seq: Sequence,
        keys: torch.Tensor,
        values: torch.Tensor
    ) -> torch.Tensor:
        if keys.shape != values.shape:
            raise ValueError(f"Keys shape {keys.shape} != Values shape {values.shape}")

        seq_len = keys.shape[1]
        if seq_len == 0 or seq.block_table is None:
            return torch.empty((0,), dtype=torch.long, device=self.device)

        slot_mapping = self.build_slot_mapping([seq], [0], [seq_len])
        self.scatter_kv(keys.transpose(0, 1), values.transpose(0, 1), slot_mapping)

        return slot_mapping

    def write_single_token_kv(
        self,
        seq: Sequence,
        key_token: torch.Tensor,
        value_token: torch.Tensor
    ) -> None:
        if seq.block_table is None:
            raise ValueError(f"Sequence {seq.seq_id} has no block table")
        token_index = seq.block_table.get_tokens_count() - 1

        slot_mapping = self.build_slot_mapping([seq], [token_index], [1])
        self.scatter_kv(key_token.unsqueeze(0), value_token.unsqueeze(0), slot_mapping)

    def gather_kv_cache(
        self,
        seq: Sequence,
        read_len: Optional[int] = None,
    ) -> Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]:
        if seq.block_table is None:
            return None

        physical_blocks = seq.block_table.get_physical_blocks()
        tokens_count = seq.block_table.get_tokens_count()

        if read_len is None:
            read_len = tokens_count

        if read_len <= 0:
            return None

        result = []
        for layer_idx in range(self.num_layers):
            key = self.key_cache[layer_idx]
            value = self.value_cache[layer_idx]
            block_data = torch.stack([key[bid] for bid in physical_blocks])
            block_data_v = torch.stack([value[bid] for bid in physical_blocks])
            flat_k = block_data.view(-1, self.num_heads, self.head_dim)[:read_len]
            flat_v = block_data_v.view(-1, self.num_heads, self.head_dim)[:read_len]
            result.append((flat_k.unsqueeze(0).transpose(1, 2), flat_v.unsqueeze(0).transpose(1, 2)))

        return tuple(result)

    def build_block_tables(
        self,
        sequences: List[Sequence]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = len(sequences)
        if batch_size == 0:
            return (
                torch.empty((0, 0), dtype=torch.int32, device=self.device),
                torch.empty((0,), dtype=torch.int32, device=self.device)
            )

        raw_block_tables = [
            seq.block_table.get_physical_blocks() if seq.block_table else []
            for seq in sequences
        ]
        context_lens_list = [
            seq.block_table.get_tokens_count() if seq.block_table else 0
            for seq in sequences
        ]

        max_blocks = max(len(b) for b in raw_block_tables) if raw_block_tables else 0
        block_tables_cpu = torch.full(
            (batch_size, max_blocks),
            fill_value=-1,
            dtype=torch.int32
        )

        for i, blocks in enumerate(raw_block_tables):
            if blocks:
                block_tables_cpu[i, :len(blocks)] = torch.tensor(blocks, dtype=torch.int32)

        context_lens_cpu = torch.tensor(context_lens_list, dtype=torch.int32)
        return (
            block_tables_cpu.to(self.device, non_blocking=True),
            context_lens_cpu.to(self.device, non_blocking=True)
        )

    def _validate_layer_idx(self, layer_idx: int) -> None:
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise ValueError(
                f"Layer index {layer_idx} out of range (num_layers={self.num_layers})"
            )

    def _validate_token_tensors(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        expected_shape: Tuple[int, ...],
    ) -> None:
        if keys.shape != values.shape:
            raise ValueError(f"Keys shape {keys.shape} != Values shape {values.shape}")
        if tuple(keys.shape) != expected_shape:
            raise ValueError(f"Expected keys shape {expected_shape}, got {tuple(keys.shape)}")

    def _gather_layer(
        self,
        cache: torch.Tensor,
        layer_idx: int,
        index: GatherIndex,
    ) -> torch.Tensor:
        self._validate_layer_idx(layer_idx)
        layer = cache[layer_idx]
        if isinstance(index, BlockIndex):
            copied = layer.index_select(0, index.blocks)
            return copied.view(-1, self.num_heads, self.head_dim)[:index.num_tokens]
        flat = layer.view(-1, self.num_heads, self.head_dim)
        if isinstance(index, slice):
            return flat[index]
        return flat.index_select(0, index)

    def _sequence_slots(self, seq: Sequence, start_token: int, token_count: int) -> torch.Tensor:
        if seq.block_table is None:
            raise ValueError(f"Sequence {seq.seq_id} has no block table")
        if start_token < 0 or token_count < 0:
            raise ValueError(
                f"Sequence {seq.seq_id}: start_token ({start_token}) and "
                f"token_count ({token_count}) must be non-negative"
            )

        tokens_count = seq.block_table.get_tokens_count()
        if start_token + token_count > tokens_count:
            raise ValueError(
                f"Sequence {seq.seq_id}: tokens [{start_token}, {start_token + token_count}) "
                f"exceed allocated tokens ({tokens_count})"
            )

        if token_count == 0:
            return torch.empty((0,), dtype=torch.long, device=self.device)

        first_block = start_token // self.block_size
        last_block = (start_token + token_count - 1) // self.block_size
        physical_blocks = seq.block_table.get_physical_blocks()[first_block:last_block + 1]

        block_offsets = torch.tensor(
            physical_blocks, dtype=torch.long, device=self.device
        ) * self.block_size
        slot_offsets = torch.arange(
            self.block_size, dtype=torch.long, device=self.device
        )
        all_slots = (block_offsets.unsqueeze(1) + slot_offsets.unsqueeze(0)).flatten()

        offset = start_token - (first_block * self.block_size)
        return all_slots[offset:offset + token_count]
