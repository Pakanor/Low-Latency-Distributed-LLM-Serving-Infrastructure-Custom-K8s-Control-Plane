"""Prefix sharing, chunked prefill and preemption must not change any output.

A tiny random Llama in fp64 stands in for a real model, so the reference from
Hugging Face is exact and nothing is downloaded.
"""

import random

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from app.engine.llm_engine import LLMEngine
from app.memory.manager import PagedKVCacheManager
from app.model import paged_attention
from app.model.client import MockModelClient
from app.scheduler.scheduler import MAX_ALLOCATION_FAILURES, Scheduler

pytestmark = pytest.mark.engine

BLOCK_SIZE = 4
VOCAB = 97


def _make_model():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    )
    return LlamaForCausalLM(config).double().eval()


@pytest.fixture(scope="module")
def model():
    return _make_model()


@pytest.fixture(scope="module")
def reference():
    # Its own copy: the engine replaces the attention of the model it runs.
    hf_model, known = _make_model(), {}

    def generate(prompt, max_tokens):
        key = (tuple(prompt), max_tokens)
        if key not in known:
            out = hf_model.generate(
                torch.tensor([prompt]), attention_mask=torch.ones(1, len(prompt), dtype=torch.long),
                max_new_tokens=max_tokens, do_sample=False,
                eos_token_id=None, pad_token_id=0,
            )
            known[key] = out[0, len(prompt):].tolist()
        return known[key]

    return generate


def _engine(model, blocks=64, prefix=True, chunk=None, batch=4, budget=128, **kwargs):
    manager = PagedKVCacheManager.from_model_config(
        model.config, total_blocks=blocks, block_size=BLOCK_SIZE, dtype=torch.float64,
        device="cpu", enable_prefix_cache=prefix,
    )
    scheduler = Scheduler(
        kv_cache_manager=manager, max_batch_size=batch, max_num_batched_tokens=budget,
        max_model_len=200, prefill_chunk_size=chunk, **kwargs,
    )
    return LLMEngine(manager, scheduler, model=model)


def _run(engine, max_steps=2000):
    for _ in range(max_steps):
        if not engine.has_unfinished_requests():
            return
        engine.step()
    pytest.fail("engine still has unfinished requests")


def _assert_nothing_leaked(engine):
    manager = engine.kv_cache_manager
    assert manager.num_available_blocks() == manager.get_allocator().get_total_blocks()


def _tokens(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(VOCAB) for _ in range(n)]


def test_second_request_reuses_the_shared_prefix(model, reference):
    engine = _engine(model)
    prefix = _tokens(18, 1)
    for tail in (_tokens(3, 2), _tokens(5, 3)):
        seq = engine.add_request(prefix + tail, max_tokens=6)
        _run(engine)
        assert seq.output_token_ids == reference(prefix + tail, 6)
    # 18 tokens hold four full blocks.
    assert engine.kv_cache_manager.prefix_hit_tokens == 16
    assert engine.kv_cache_manager.prefix_query_tokens == 21 + 23
    _assert_nothing_leaked(engine)


def test_running_sequences_share_blocks(model, reference):
    engine = _engine(model)
    prefix = _tokens(16, 4)
    first = engine.add_request(prefix + [1], max_tokens=8)
    engine.step()
    second = engine.add_request(prefix + [2], max_tokens=8)
    engine.step()
    assert first.block_table.get_physical_blocks()[:4] == second.block_table.get_physical_blocks()[:4]
    _run(engine)
    assert first.output_token_ids == reference(prefix + [1], 8)
    assert second.output_token_ids == reference(prefix + [2], 8)


@pytest.mark.parametrize("length", [1, 4, 8, 9])
def test_repeated_prompt_still_computes_its_last_token(model, reference, length):
    engine = _engine(model)
    prompt = _tokens(length, 5)
    for _ in range(2):
        seq = engine.add_request(prompt, max_tokens=3)
        _run(engine)
        assert seq.output_token_ids == reference(prompt, 3)


def test_cached_blocks_give_way_to_new_requests(model, reference):
    engine = _engine(model, blocks=8)
    for seed in range(6):
        prompt = _tokens(20, seed)
        seq = engine.add_request(prompt, max_tokens=8)
        _run(engine)
        assert seq.output_token_ids == reference(prompt, 8)
    assert engine.scheduler.preemption_count == 0
    _assert_nothing_leaked(engine)


@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("chunk", [1, 3, 4, 7, 50])
def test_chunked_prefill_matches_reference(model, reference, chunk, prefix):
    engine = _engine(model, chunk=chunk, prefix=prefix)
    decoding = engine.add_request(_tokens(5, 6), max_tokens=30)
    engine.step()
    long = [engine.add_request(_tokens(n, n), max_tokens=4) for n in (33, 26)]
    while engine.has_unfinished_requests():
        produced = len(decoding.output_token_ids)
        engine.step()
        if decoding in engine.scheduler.running:
            assert len(decoding.output_token_ids) == produced + 1
            assert sum(s.num_scheduled for s in engine.scheduler.running if s in long
                       and not s.output_token_ids) <= chunk
    for seq in [decoding, *long]:
        assert seq.output_token_ids == reference(seq.prompt_token_ids, seq.max_tokens)


def test_prompt_longer_than_the_token_budget_is_split(model, reference):
    engine = _engine(model, chunk=8, budget=16)
    prompt = _tokens(50, 7)
    seq = engine.add_request(prompt, max_tokens=3)
    engine.step()
    assert seq.num_computed == 16 and seq.output_token_ids == []
    _run(engine)
    assert seq.output_token_ids == reference(prompt, 3)


@pytest.mark.parametrize("split_from", [0, 10**9], ids=["split", "flat"])
@pytest.mark.parametrize("seed", range(12))
def test_random_load_matches_reference(model, reference, monkeypatch, seed, split_from):
    """Few blocks, shared prefixes, late arrivals and aborts, all at once."""
    monkeypatch.setattr(paged_attention, "MIN_SPLIT_POSITIONS", split_from)
    rng = random.Random(seed)
    engine = _engine(
        model, blocks=rng.choice([14, 20, 30]), prefix=rng.random() < 0.8,
        chunk=rng.choice([None, 1, 5, 16]), batch=rng.choice([2, 4, 6]), budget=rng.choice([48, 128]),
    )
    prefixes = [_tokens(n, n) for n in (0, 9, 16, 21)]
    pending = [
        (rng.choice(prefixes) + _tokens(rng.randint(1, 12), rng.random()), rng.randint(1, 20))
        for _ in range(14)
    ]
    seqs, aborted = [], set()
    while pending or engine.has_unfinished_requests():
        if pending and rng.random() < 0.5:
            seqs.append(engine.add_request(*pending.pop()))
        if seqs and rng.random() < 0.03 and not seqs[-1].is_finished():
            seqs[-1].abandon_requested = True
            aborted.add(seqs[-1].seq_id)
            engine.sweep_abandoned()
        engine.step()
    for seq in seqs:
        if seq.seq_id not in aborted:
            assert seq.output_token_ids == reference(seq.prompt_token_ids, seq.max_tokens)
    _assert_nothing_leaked(engine)


def test_large_request_is_not_starved_by_small_ones(model):
    engine = _engine(model, blocks=12, prefix=False, max_bypasses=3)
    engine.add_request(_tokens(8, 0), max_tokens=8)
    engine.step()
    large = engine.add_request(_tokens(40, 1), max_tokens=4)
    for i in range(100):
        if large.is_finished():
            break
        engine.add_request(_tokens(4, i), max_tokens=8)
        engine.step()
    assert large.finish_reason == "length"


def test_oldest_sequence_is_never_preempted(model):
    engine = _engine(model, blocks=8, prefix=False)
    seqs = [engine.add_request(_tokens(6, i), max_tokens=24) for i in range(4)]
    _run(engine)
    counts = engine.scheduler.preemption_counts
    assert counts and seqs[0].seq_id not in counts


def test_permanent_allocation_failure_ends_the_request(model, monkeypatch):
    engine = _engine(model)

    def broken(seq):
        raise RuntimeError("allocation failed")

    monkeypatch.setattr(engine.kv_cache_manager, "allocate_prefix_blocks", broken)
    seq = engine.add_request([1, 2, 3], max_tokens=2)
    for _ in range(MAX_ALLOCATION_FAILURES - 1):
        assert engine.step() == {"finished": [], "running": []}
    assert engine.step() == {"finished": [seq], "running": []}
    assert seq.finish_reason == "error"
    assert not engine.has_unfinished_requests()


def test_bad_request_does_not_end_the_others_in_its_group(model, reference):
    engine = _engine(model)
    good = [engine.add_request(_tokens(6, i), max_tokens=5) for i in range(2)]
    bad = engine.add_request([1, VOCAB + 5, 2], max_tokens=5)
    _run(engine)
    assert bad.finish_reason == "error"
    for seq in good:
        assert seq.output_token_ids == reference(seq.prompt_token_ids, 5)
    # Nothing of the failed request may be served to a later one.
    _assert_nothing_leaked(engine)


def test_remote_client_rejects_partial_prompts():
    manager = PagedKVCacheManager(
        total_blocks=8, block_size=4, num_heads=2, head_dim=8, enable_prefix_cache=True, device="cpu"
    )
    with pytest.raises(ValueError, match="whole prompts"):
        LLMEngine(manager, Scheduler(manager), model_client=MockModelClient())
