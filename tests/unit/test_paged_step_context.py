import pytest
import torch

from app.memory.manager import PagedKVCacheManager
from app.model.paged_attention import PagedStepContext
from app.scheduler.sequence import Sequence

NUM_LAYERS = 4
NUM_KV_HEADS = 2
HEAD_DIM = 8
BLOCK_SIZE = 4


@pytest.fixture
def store():
    return PagedKVCacheManager(
        total_blocks=8,
        block_size=BLOCK_SIZE,
        num_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        num_layers=NUM_LAYERS,
        device="cpu",
    )


def _context(store, prompt_lens):
    sequences = []
    for index, prompt_len in enumerate(prompt_lens):
        seq = Sequence(seq_id=index + 1, prompt_token_ids=list(range(prompt_len)))
        store.allocate_prefix_blocks(seq)
        sequences.append(seq)
    return sequences, PagedStepContext(store, sequences, [0] * len(sequences), list(prompt_lens))


def test_cu_seqlens_and_context_offsets_for_ragged_batch(store):
    sequences, context = _context(store, [4, 2, 3])
    assert context.cu_seqlens.tolist() == [0, 4, 6, 9]
    assert context.cu_context_offsets.tolist() == [0, 4, 6, 9]
    assert context.context_lens == [4, 2, 3]
    assert context.num_query_tokens == 9
    assert context.num_context_tokens == 9


def test_position_ids_for_prefill_preserves_positions_across_boundaries(store):
    sequences, context = _context(store, [4, 2])
    pos_ids = context.position_ids(torch.device("cpu"))
    assert pos_ids.shape == (1, 6)
    assert pos_ids.tolist() == [[0, 1, 2, 3, 0, 1]]


def test_position_ids_for_decode_step(store):
    sequences = []
    for index, prompt_len in enumerate([4, 2]):
        seq = Sequence(seq_id=index + 1, prompt_token_ids=list(range(prompt_len)))
        store.allocate_prefix_blocks(seq)
        store.allocate_slot_for_next_token(seq)
        sequences.append(seq)

    start_positions = [seq.block_table.get_tokens_count() - 1 for seq in sequences]
    new_token_counts = [1, 1]
    context = PagedStepContext(store, sequences, start_positions, new_token_counts)

    pos_ids = context.position_ids(torch.device("cpu"))
    assert pos_ids.shape == (1, 2)
    assert pos_ids.tolist() == [[4, 2]]


def test_attention_mask_is_block_diagonal_causal(store):
    sequences, context = _context(store, [4, 2])
    mask = context.attention_mask(torch.device("cpu"))
    assert mask.shape == (1, 1, 6, 6)

    expected = torch.tensor(
        [
            [1, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask[0, 0], expected)


def test_scatter_then_gather_round_trips_kv(store):
    sequences, context = _context(store, [4, 2])
    context_tokens = context.num_context_tokens

    torch.manual_seed(123)
    original_kv = torch.randn(context_tokens, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM)

    store.scatter_kv(original_kv, original_kv, context.scatter_slots)

    for layer_idx in range(NUM_LAYERS):
        gathered_keys = store.gather_layer_keys(layer_idx, context.gather_index)
        assert torch.allclose(gathered_keys, original_kv[:, layer_idx])

        gathered_values = store.gather_layer_values(layer_idx, context.gather_index)
        assert torch.allclose(gathered_values, original_kv[:, layer_idx])


def _filled_sequence(store, seq_id, length):
    seq = Sequence(seq_id=seq_id, prompt_token_ids=list(range(length)))
    store.allocate_prefix_blocks(seq)
    kv = torch.randn(length, NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM)
    store.scatter_kv(kv, -kv, store.build_slot_mapping([seq], [0], [length]))
    return seq, kv


def _assert_gathers(store, index, kv):
    for layer_idx in range(NUM_LAYERS):
        assert torch.equal(store.gather_layer_keys(layer_idx, index), kv[:, layer_idx])
        assert torch.equal(store.gather_layer_values(layer_idx, index), -kv[:, layer_idx])


@pytest.mark.parametrize("length", [1, 4, 6, 8])
def test_single_sequence_with_consecutive_blocks_is_read_without_a_copy(store, length):
    _filled_sequence(store, 1, 5)  # so that the blocks do not start at 0
    seq, kv = _filled_sequence(store, 2, length)

    index = store.build_gather_index([seq], [length])

    _assert_gathers(store, index, kv)
    gathered = store.gather_layer_keys(0, index)
    assert gathered.untyped_storage().data_ptr() == store.key_cache.untyped_storage().data_ptr()


@pytest.mark.parametrize("length", [5, 8, 11])
def test_single_sequence_with_scattered_blocks(store, length):
    allocator = store.get_allocator()
    held = allocator.allocate_blocks(8)
    for block in (6, 1, 3):
        allocator.free_block(held[block])
    seq, kv = _filled_sequence(store, 1, length)
    assert seq.block_table.get_physical_blocks() == [6, 1, 3][: -(-length // BLOCK_SIZE)]

    _assert_gathers(store, store.build_gather_index([seq], [length]), kv)


def test_several_sequences_are_packed_in_order(store):
    first, first_kv = _filled_sequence(store, 1, 5)
    second, second_kv = _filled_sequence(store, 2, 3)

    index = store.build_gather_index([first, second], [5, 3])

    _assert_gathers(store, index, torch.cat([first_kv, second_kv]))


def test_gather_index_rejects_more_tokens_than_allocated(store):
    seq, _ = _filled_sequence(store, 1, 5)
    with pytest.raises(ValueError, match="exceed"):
        store.build_gather_index([seq], [6])
