import llm_allocator_cpp
import pytest

from app.memory.prefix_cache import PrefixCache, extend_block_digests


@pytest.fixture
def allocator():
    return llm_allocator_cpp.PageAllocator(8, 4, 1)


def _cached(allocator, tokens):
    cache = PrefixCache(allocator)
    digests = extend_block_digests([], tokens, 4)
    blocks = allocator.allocate_blocks(len(digests))
    for digest, block in zip(digests, blocks):
        cache.insert(digest, block)
        allocator.free_block(block)  # the sequence is done with it
    cache.touch(digests)
    return cache, digests, blocks


def test_digest_depends_on_everything_before_the_block():
    first = extend_block_digests([], [1, 2, 3, 4, 5, 6, 7, 8, 9], 4)
    other = extend_block_digests([], [0, 2, 3, 4, 5, 6, 7, 8], 4)
    assert len(first) == 2  # the ninth token does not fill a block
    assert first[1] != other[1]
    assert extend_block_digests(first[:1], [1, 2, 3, 4, 5, 6, 7, 8], 4) == first


def test_match_stops_at_the_first_missing_block(allocator):
    cache, digests, blocks = _cached(allocator, list(range(12)))
    assert cache.match(digests) == blocks
    assert cache.match([digests[0], b"unknown", digests[2]]) == blocks[:1]


def test_eviction_takes_the_end_of_a_prefix_first(allocator):
    cache, digests, blocks = _cached(allocator, list(range(12)))
    assert cache.evict(1) == 1
    assert cache.match(digests) == blocks[:2]


def test_block_in_use_is_not_evicted(allocator):
    cache, _, blocks = _cached(allocator, list(range(12)))
    allocator.share_block(blocks[2])
    assert cache.num_evictable() == 2
    assert cache.num_evictable(keep=blocks[:1]) == 1
    assert cache.evict(3) == 2
    assert allocator.get_ref_count(blocks[2]) == 2
    assert allocator.get_num_free_blocks() == 7


def test_shared_block_must_follow_full_blocks(allocator):
    table = llm_allocator_cpp.SequenceBlockTable(allocator)
    block = allocator.allocate_block()
    table.append_shared_block(block)
    assert table.get_tokens_count() == 4
    assert allocator.get_ref_count(block) == 2
    table.append_token()
    assert table.get_physical_blocks()[1] != block
    with pytest.raises(Exception, match="full blocks"):
        table.append_shared_block(block)
    table.release()
    assert allocator.get_ref_count(block) == 1
