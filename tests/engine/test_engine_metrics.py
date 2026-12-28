"""Latency histograms and request counters, as Prometheus sees them."""
import pytest
from fastapi.testclient import TestClient

import app.api.server as server_module
import app.engine.metrics as metrics_module
from app.api.server import app, set_engine
from app.engine.llm_engine import LLMEngine
from app.memory.manager import PagedKVCacheManager
from app.model.client import MockModelClient
from app.scheduler.scheduler import Scheduler

pytestmark = pytest.mark.engine


class Clock:
    now = 100.0

    def monotonic(self):
        return self.now


class _Tokenizer:
    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, token_ids, skip_special_tokens=True):
        return ""


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(metrics_module, "time", clock)
    return clock


def build(total_blocks=64, max_batch_size=8):
    manager = PagedKVCacheManager(
        total_blocks=total_blocks, block_size=4, num_heads=2, head_dim=8, device="cpu", num_layers=2
    )
    scheduler = Scheduler(kv_cache_manager=manager, max_batch_size=max_batch_size)
    return LLMEngine(kv_cache_manager=manager, scheduler=scheduler, model_client=MockModelClient(num_layers=2))


def add(engine, clock, tokens=3, **kwargs):
    seq = engine.add_request([1] * tokens, **kwargs)
    seq.created_at = clock.now
    return seq


def value(engine, name, **labels):
    return engine.metrics.registry.get_sample_value(name, labels)


def test_times_of_one_request(clock):
    engine = build()
    add(engine, clock, max_tokens=3)
    for step_ends in (2.0, 0.5, 0.25):
        clock.now += step_ends
        engine.step()

    assert value(engine, "llm_queue_seconds_sum") == 2.0
    assert value(engine, "llm_time_to_first_token_seconds_sum") == 2.0
    assert value(engine, "llm_time_to_first_token_seconds_count") == 1
    assert value(engine, "llm_inter_token_seconds_sum") == 0.75
    assert value(engine, "llm_inter_token_seconds_count") == 2
    assert value(engine, "llm_request_duration_seconds_sum") == 2.75
    assert value(engine, "llm_requests_finished_total", reason="length") == 1
    assert value(engine, "llm_prompt_tokens_total") == 3
    assert value(engine, "llm_generated_tokens_total") == 3


def test_a_waiting_request_is_timed_from_its_arrival(clock):
    engine = build(max_batch_size=1)
    add(engine, clock, max_tokens=1)
    add(engine, clock, max_tokens=1)
    engine.step()
    clock.now += 7
    engine.step()
    assert value(engine, "llm_queue_seconds_sum") == 7
    assert value(engine, "llm_queue_seconds_count") == 2


def test_preemption_counts_as_a_gap_and_not_as_a_new_request(clock):
    engine = build(total_blocks=4)
    for _ in range(2):
        add(engine, clock, tokens=6, max_tokens=8)
    while engine.has_unfinished_requests():
        clock.now += 1
        engine.step()

    assert engine.scheduler.preemption_count > 0
    assert value(engine, "llm_queue_seconds_count") == 2
    assert value(engine, "llm_time_to_first_token_seconds_count") == 2
    assert value(engine, "llm_inter_token_seconds_count") == 14
    assert value(engine, "llm_prompt_tokens_total") == 12
    # The preempted one waited longer than a step.
    assert value(engine, "llm_inter_token_seconds_sum") > 14


def test_every_end_is_counted_once_with_its_reason(clock, monkeypatch):
    engine = build()
    add(engine, clock, max_tokens=5, deadline=0.0)
    add(engine, clock, max_tokens=5).abandon_requested = True
    engine.sweep_abandoned()
    engine.sweep_abandoned()

    def broken(**kwargs):
        raise RuntimeError("model failed")

    monkeypatch.setattr(engine.model_client, "generate_step_tensor", broken)
    add(engine, clock, max_tokens=5)
    engine.step()

    ends = {r: value(engine, "llm_requests_finished_total", reason=r) for r in metrics_module.FINISH_REASONS}
    assert ends == {"timeout": 1, "abort": 1, "error": 1, "stop": 0, "length": 0}
    # Only completed requests have a meaningful duration.
    assert value(engine, "llm_request_duration_seconds_count") == 0


def test_endpoint_serves_histograms_and_rejections(monkeypatch):
    engine = build()
    monkeypatch.setattr(server_module, "tokenizer", _Tokenizer())
    monkeypatch.setattr(server_module, "model", object())
    monkeypatch.setattr(server_module, "engine", None)
    set_engine(engine)
    with TestClient(app) as client:
        assert client.post("/generate", json={"prompt": "Hi", "max_tokens": 3}).status_code == 200
        assert client.post("/generate", json={"prompt": "Hi", "max_tokens": 10**6}).status_code == 400
        monkeypatch.setattr(engine.scheduler, "is_full", lambda: True)
        assert client.post("/generate", json={"prompt": "Hi", "max_tokens": 3}).status_code == 503
        text = client.get("/metrics").text

    lines = text.splitlines()
    assert "# TYPE llm_time_to_first_token_seconds histogram" in lines
    assert 'llm_time_to_first_token_seconds_bucket{le="+Inf"} 1.0' in lines
    assert 'llm_requests_rejected_total{reason="full"} 1.0' in lines
    assert 'llm_requests_rejected_total{reason="invalid"} 1.0' in lines
    assert "_created" not in text
    names = [line.split()[2] for line in lines if line.startswith("# TYPE")]
    assert len(names) == len(set(names))
