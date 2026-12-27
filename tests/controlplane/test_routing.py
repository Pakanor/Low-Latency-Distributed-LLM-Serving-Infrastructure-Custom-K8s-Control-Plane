from controlplane.metrics import EngineMetrics
from controlplane.routing import CHUNK_CHARS, MAX_CHUNKS, AffinityIndex, Replica, choose, chunk_chain

CAPACITY = 8
PREFIX = "s" * CHUNK_CHARS * 4


def replica(url, free=1.0, active=0, waiting=0, **kwargs):
    return Replica(url, metrics=EngineMetrics(free, active, waiting), **kwargs)


def seen_by(url, prompt=PREFIX):
    affinity = AffinityIndex()
    affinity.record(url, chunk_chain(prompt))
    return affinity


def pick(replicas, affinity=None, prompt=PREFIX):
    chosen = choose(replicas, affinity or AffinityIndex(), chunk_chain(prompt), CAPACITY)
    return chosen and chosen.url


def test_no_replicas():
    assert pick([]) is None


def test_prefers_free_kv_and_low_load():
    assert pick([replica("a", free=0.3), replica("b", free=0.9)]) == "b"
    assert pick([replica("a", active=5), replica("b", active=1)]) == "b"


def test_own_in_flight_requests_count_before_the_metrics_show_them():
    assert pick([replica("a", in_flight=3), replica("b", active=1)]) == "b"


def test_equal_replicas_take_turns():
    assert pick([replica("a", requests=1), replica("b", requests=0)]) == "b"


def test_affinity_wins_over_a_small_load_difference():
    assert pick([replica("a", active=2, free=0.8), replica("b")], seen_by("a")) == "a"


def test_affinity_loses_to_a_large_load_difference():
    assert pick([replica("a", active=6, free=0.6), replica("b")], seen_by("a")) == "b"


def test_affinity_never_wins_for_an_overloaded_replica():
    other = replica("b", free=0.3, active=2)
    assert pick([replica("a", free=0.3, active=2), other], seen_by("a")) == "a"
    assert pick([replica("a", free=0.3, active=2, waiting=1), other], seen_by("a")) == "b"
    assert pick([replica("a", free=0.09), replica("b", free=0.2)], seen_by("a")) == "b"
    assert pick([replica("a", free=1.0, in_flight=8), replica("b", free=0.2, active=2)], seen_by("a")) == "b"


def test_no_bonus_when_all_are_overloaded():
    assert pick([replica("a", active=10), replica("b", active=9)], seen_by("a")) == "b"


def test_replica_without_metrics_is_the_last_resort():
    unknown = Replica("a")
    assert pick([unknown, replica("b", free=0.0, active=8)]) == "b"
    assert pick([unknown]) == "a"


def test_chain_depends_on_everything_before_a_chunk():
    a, b = "a" * CHUNK_CHARS, "b" * CHUNK_CHARS
    assert chunk_chain(a + b)[0] == chunk_chain(a + a)[0]
    assert chunk_chain(a + b)[1] != chunk_chain(b + b)[1]
    assert chunk_chain(a[:-1]) == []
    assert len(chunk_chain(a + "tail")) == 1
    assert len(chunk_chain(a * (MAX_CHUNKS + 5))) == MAX_CHUNKS


def test_cached_share_is_the_leading_part():
    affinity = seen_by("a", PREFIX)
    longer = chunk_chain(PREFIX + "x" * CHUNK_CHARS * 4)
    assert affinity.cached_share("a", longer) == 0.5
    assert affinity.cached_share("b", longer) == 0.0
    affinity.forget("a")
    assert affinity.cached_share("a", longer) == 0.0


def test_index_is_bounded_and_drops_the_oldest_chain_from_its_end():
    affinity = AffinityIndex(max_entries=6)
    old, new = chunk_chain(PREFIX), chunk_chain("n" * CHUNK_CHARS * 4)
    affinity.record("a", old)
    affinity.record("a", new)
    assert len(affinity._seen) == 6
    assert affinity.cached_share("a", new) == 1.0
    assert affinity.cached_share("a", old) == 0.5
