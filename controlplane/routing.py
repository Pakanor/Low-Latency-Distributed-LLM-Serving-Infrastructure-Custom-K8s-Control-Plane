"""Choose a replica for a prompt. No I/O here.

score = free KV ratio - load / capacity + AFFINITY_WEIGHT * cached share of prompt

load is the larger of what the engine reported (active + waiting) and what this
router has in flight there, so requests sent since the last poll count. An
overloaded replica (full batch, waiting requests or low free KV) gets no affinity
bonus and is used only when every replica is overloaded.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterable, Optional

from controlplane.metrics import EngineMetrics

# About 16 tokens of English text, the engine's prefix cache block.
CHUNK_CHARS = 64
# Bounds the work and the memory one huge prompt can take.
MAX_CHUNKS = 128
AFFINITY_WEIGHT = 0.5
LOW_FREE_KV = 0.1


@dataclass(eq=False)
class Replica:
    url: str
    ready: bool = True
    metrics: Optional[EngineMetrics] = None
    metrics_time: float = 0.0
    in_flight: int = 0
    requests: int = 0

    def load(self) -> float:
        reported = 0.0
        if self.metrics is not None:
            reported = (self.metrics.active or 0) + (self.metrics.waiting or 0)
        return max(reported, self.in_flight)

    def overloaded(self, capacity: int) -> bool:
        if self.load() >= capacity:
            return True
        if self.metrics is None:
            return False
        low_kv = self.metrics.free_ratio is not None and self.metrics.free_ratio < LOW_FREE_KV
        return low_kv or bool(self.metrics.waiting)


def score(replica: Replica, cached_share: float, capacity: int) -> float:
    free = (replica.metrics.free_ratio if replica.metrics else None) or 0.0
    bonus = 0.0 if replica.overloaded(capacity) else AFFINITY_WEIGHT * cached_share
    return free - replica.load() / capacity + bonus


def chunk_chain(prompt: str) -> list[int]:
    """One hash per full chunk; each covers the prompt from its start."""
    chain, previous = [], 0
    for start in range(0, min(len(prompt), MAX_CHUNKS * CHUNK_CHARS), CHUNK_CHARS):
        chunk = prompt[start:start + CHUNK_CHARS]
        if len(chunk) < CHUNK_CHARS:
            break
        previous = hash((previous, chunk))
        chain.append(previous)
    return chain


@dataclass
class AffinityIndex:
    """Which replica has seen which prompt prefix, least recently used out first."""

    max_entries: int = 20_000
    _seen: OrderedDict = field(default_factory=OrderedDict)

    def cached_share(self, url: str, chain: list[int]) -> float:
        matched = 0
        for key in chain:
            if (url, key) not in self._seen:
                break
            matched += 1
        return matched / len(chain) if chain else 0.0

    def record(self, url: str, chain: list[int]) -> None:
        # Last chunk first: a prefix must outlive the chunks that depend on it.
        for key in reversed(chain):
            self._seen[(url, key)] = None
            self._seen.move_to_end((url, key))
        while len(self._seen) > self.max_entries:
            self._seen.popitem(last=False)

    def forget(self, url: str) -> None:
        for entry in [entry for entry in self._seen if entry[0] == url]:
            del self._seen[entry]


def choose(
    replicas: Iterable[Replica], affinity: AffinityIndex, chain: list[int], capacity: int
) -> Optional[Replica]:
    """The best replica. One without fresh metrics is used only as a last resort."""

    def rank(replica: Replica):
        value = score(replica, affinity.cached_share(replica.url, chain), capacity)
        fits = not replica.overloaded(capacity)
        return replica.metrics is not None, fits, value, -replica.requests

    return max(replicas, key=rank, default=None)
