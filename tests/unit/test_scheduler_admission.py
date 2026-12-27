import pytest

from app.engine.llm_engine import LLMEngine
from app.memory.manager import PagedKVCacheManager
from app.model.client import MockModelClient
from app.scheduler.scheduler import Scheduler


def _make_engine(total_blocks=64, max_batch_size=4, max_num_batched_tokens=64):
    manager = PagedKVCacheManager(
        total_blocks=total_blocks,
        block_size=4,
        num_heads=2,
        head_dim=8,
        device="cpu",
        num_layers=1,
    )
    scheduler = Scheduler(
        kv_cache_manager=manager,
        max_batch_size=max_batch_size,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=128,
    )
    return LLMEngine(manager, scheduler, model_client=MockModelClient(num_layers=1))


def _tokens_when_alone(prompt, max_tokens):
    engine = _make_engine()
    seq = engine.add_request(prompt, max_tokens=max_tokens)
    while not seq.is_finished():
        engine.step()
    return seq.output_token_ids


def _record_schedules(engine):
    """Keep (sequence, prefilled length) pairs and decodes of every step."""
    steps = []
    schedule = engine.scheduler.schedule

    def recording():
        out = schedule()
        steps.append(
            ([(s, s.total_len) for s in out.scheduled_prefills], out.scheduled_decodes)
        )
        return out

    engine.scheduler.schedule = recording
    return steps


def test_prompt_over_token_budget_is_rejected():
    engine = _make_engine(max_num_batched_tokens=8)
    with pytest.raises(ValueError, match="max_num_batched_tokens"):
        engine.add_request([1] * 9, max_tokens=2)
    assert not engine.has_unfinished_requests()


def test_prompt_equal_to_token_budget_is_served():
    engine = _make_engine(max_num_batched_tokens=8)
    seq = engine.add_request([1] * 8, max_tokens=2)
    engine.step()
    engine.step()
    assert seq.is_finished()


def test_one_step_admits_at_most_max_batch_size():
    engine = _make_engine(max_batch_size=2)
    seqs = [engine.add_request([i], max_tokens=4) for i in range(1, 6)]
    out = engine.scheduler.schedule()
    assert out.scheduled_prefills == seqs[:2]
    assert out.ignored_sequences == seqs[2:]
    assert engine.scheduler.waiting == seqs[2:]


def test_batch_size_holds_while_requests_arrive_and_finish():
    engine = _make_engine(max_batch_size=2)
    steps = _record_schedules(engine)
    seqs = []
    for i in range(1, 7):
        seqs.append(engine.add_request([i], max_tokens=4 + i % 3))
        engine.step()
        assert len(engine.scheduler.running) <= 2
    for _ in range(50):
        if not engine.has_unfinished_requests():
            break
        engine.step()
        assert len(engine.scheduler.running) <= 2
    assert all(seq.is_finished() for seq in seqs)
    assert max(len(prefills) + len(decodes) for prefills, decodes in steps) == 2
    # First come, first served.
    assert [s for prefills, _ in steps for s, _ in prefills] == seqs


def test_preempted_sequence_over_budget_is_recomputed_alone():
    # Both fit in the pool alone but not together, and a sequence is preempted
    # at 9 tokens at the earliest, which is over the budget of 8.
    engine = _make_engine(total_blocks=4, max_num_batched_tokens=8)
    steps = _record_schedules(engine)
    prompts = [[1, 2, 3, 4, 5, 6], [11, 12, 13, 14, 15, 16]]
    seqs = [engine.add_request(p, max_tokens=8) for p in prompts]
    for _ in range(100):
        if not engine.has_unfinished_requests():
            break
        engine.step()

    assert engine.scheduler.preemption_count > 0
    assert [s.finish_reason for s in seqs] == ["length", "length"]
    for seq, prompt in zip(seqs, prompts):
        assert seq.output_token_ids == _tokens_when_alone(prompt, 8)
    over_budget = [
        (prefills, decodes)
        for prefills, decodes in steps
        if any(length > 8 for _, length in prefills)
    ]
    assert over_budget
    assert all(len(p) == 1 and not d for p, d in over_budget)
    assert engine.kv_cache_manager.get_allocator().get_num_free_blocks() == 4


def test_over_budget_recompute_is_not_starved_by_new_requests():
    engine = _make_engine(total_blocks=4, max_num_batched_tokens=8)
    seqs = [
        engine.add_request([1, 2, 3, 4, 5, 6], max_tokens=8),
        engine.add_request([11, 12, 13, 14, 15, 16], max_tokens=8),
    ]
    for i in range(200):
        if all(seq.is_finished() for seq in seqs):
            break
        # Always leave a short request ready to take any free place.
        engine.add_request([i + 1], max_tokens=3)
        engine.step()
    assert engine.scheduler.preemption_count > 0
    assert all(seq.is_finished() for seq in seqs)
