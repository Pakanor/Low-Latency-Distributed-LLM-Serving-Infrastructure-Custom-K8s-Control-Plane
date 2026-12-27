import hashlib
from array import array
from collections import OrderedDict
from typing import Iterable, List

import llm_allocator_cpp


def extend_block_digests(digests: List[bytes], tokens: List[int], block_size: int) -> List[bytes]:
    """Append the digests of the full blocks of ``tokens`` that are still missing.

    Each digest covers its block and everything before it, so equal digests mean
    equal prefixes. SHA-256 because a collision would serve someone else's KV.
    """
    for index in range(len(digests), len(tokens) // block_size):
        parent = digests[index - 1] if index else b""
        block = array("q", tokens[index * block_size:(index + 1) * block_size])
        digests.append(hashlib.sha256(parent + block.tobytes()).digest())
    return digests


class PrefixCache:
    """Full KV blocks that outlive their sequence, found by the prefix they hold.

    The cache owns one reference to each block. A block nobody else refers to
    can be evicted, least recently used first.
    """

    def __init__(self, allocator: llm_allocator_cpp.PageAllocator) -> None:
        self._allocator = allocator
        self._blocks: "OrderedDict[bytes, int]" = OrderedDict()  # oldest first

    def __len__(self) -> int:
        return len(self._blocks)

    def match(self, digests: Iterable[bytes]) -> List[int]:
        """Blocks of the longest cached prefix."""
        blocks = []
        for digest in digests:
            block = self._blocks.get(digest)
            if block is None:
                break
            blocks.append(block)
        return blocks

    def touch(self, digests: List[bytes]) -> None:
        # Last block first: a prefix must outlive the blocks that continue it.
        for digest in reversed(digests):
            if digest in self._blocks:
                self._blocks.move_to_end(digest)

    def insert(self, digest: bytes, block: int) -> None:
        if digest not in self._blocks:
            self._allocator.share_block(block)
            self._blocks[digest] = block

    def num_evictable(self, keep: Iterable[int] = ()) -> int:
        kept = set(keep)
        # A copy: /metrics gets here while the engine thread adds blocks.
        return sum(
            block not in kept and self._allocator.get_ref_count(block) == 1
            for block in list(self._blocks.values())
        )

    def evict(self, count: int) -> int:
        """Free up to ``count`` unused blocks and return how many were freed."""
        victims = []
        for digest, block in self._blocks.items():
            if len(victims) == count:
                break
            if self._allocator.get_ref_count(block) == 1:
                victims.append((block, digest))
        # In id order, so that the next sequence is more likely to get consecutive blocks.
        for block, digest in sorted(victims):
            del self._blocks[digest]
            self._allocator.free_block(block)
        return len(victims)
