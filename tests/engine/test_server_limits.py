"""The API follows the running engine's limits and state, not the defaults."""

import re

import pytest
from fastapi.testclient import TestClient

import app.api.server as server_module
from app.api.server import app, set_engine
from app.config import DEFAULT_CONFIG
from app.engine.llm_engine import LLMEngine
from app.memory.manager import PagedKVCacheManager
from app.model.client import MockModelClient
from app.scheduler.scheduler import Scheduler

pytestmark = pytest.mark.engine

ENDPOINTS = ["/generate", "/v1/completions"]
TOTAL_BLOCKS = 1024


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(chr(t) for t in token_ids if 0 <= t < 128)


@pytest.fixture
def build(monkeypatch):
    def _build(max_model_len):
        manager = PagedKVCacheManager(
            total_blocks=TOTAL_BLOCKS, block_size=4, num_heads=2, head_dim=8, device="cpu", num_layers=2
        )
        scheduler = Scheduler(
            kv_cache_manager=manager, max_num_batched_tokens=max_model_len, max_model_len=max_model_len
        )
        engine = LLMEngine(
            kv_cache_manager=manager, scheduler=scheduler, model_client=MockModelClient(num_layers=2)
        )
        monkeypatch.setattr(server_module, "tokenizer", _FakeTokenizer())
        monkeypatch.setattr(server_module, "model", object())
        monkeypatch.setattr(server_module, "engine", None)
        set_engine(engine)
        return engine

    return _build


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize(
    "prompt_len, max_tokens", [(33, 1), (2, 31), (1, DEFAULT_CONFIG.max_model_len + 1)]
)
def test_smaller_engine_limit_is_a_clear_400(build, endpoint, prompt_len, max_tokens):
    build(max_model_len=32)
    with TestClient(app) as client:
        response = client.post(endpoint, json={"prompt": "a" * prompt_len, "max_tokens": max_tokens})
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "max_model_len" in detail and "> 32" in detail
    assert server_module.sequence_events == {}


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_larger_engine_limit_admits_long_prompts(build, endpoint):
    default = DEFAULT_CONFIG.max_model_len
    build(max_model_len=2 * default)
    with TestClient(app) as client:
        response = client.post(endpoint, json={"prompt": "a" * (default + 1), "max_tokens": 1})
    assert response.status_code == 200


def test_max_tokens_above_the_default_is_admitted(build, monkeypatch):
    default = DEFAULT_CONFIG.max_model_len
    engine = build(max_model_len=2 * default)
    add_request = engine.add_request
    asked = []

    def short_request(max_tokens, **kwargs):
        asked.append(max_tokens)
        return add_request(max_tokens=1, **kwargs)

    monkeypatch.setattr(engine, "add_request", short_request)
    with TestClient(app) as client:
        response = client.post("/generate", json={"prompt": "Hi", "max_tokens": default + 1})
    assert response.status_code == 200
    assert asked == [default + 1]


def _metrics(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert response.text.endswith("\n")
    # The histograms have their own tests, in test_engine_metrics.py.
    lines = [line for line in response.text.splitlines() if "llm_" not in line]
    assert len(lines) % 3 == 0
    metrics = {}
    for help_line, type_line, sample in zip(lines[::3], lines[1::3], lines[2::3]):
        name, value = sample.split(" ")
        assert re.fullmatch(rf"# HELP {name} \S.*", help_line)
        assert type_line == f"# TYPE {name} {'counter' if name.endswith('_total') else 'gauge'}"
        metrics[name] = float(value)
    return metrics


def test_metrics_report_queue_pool_and_prefix_cache(build):
    engine = build(max_model_len=64)
    # The step loop is not woken for these, so they stay queued.
    for _ in range(2):
        engine.add_request([1, 2, 3], max_tokens=4)
    engine.scheduler.preemption_count = 3
    with TestClient(app) as client:
        before = _metrics(client)
        engine.kv_cache_manager.prefix_hit_tokens = 5
        engine.kv_cache_manager.prefix_query_tokens = 9
        engine.step()
        after = _metrics(client)

    assert before["kv_cache_free_pages_ratio"] == 1.0
    assert before["kv_cache_active_streams"] == 0
    assert before["kv_cache_preemptions_total"] == 3
    assert before["kv_cache_waiting_requests"] == 2
    assert before["kv_cache_total_blocks"] == TOTAL_BLOCKS
    assert before["kv_cache_free_blocks"] == TOTAL_BLOCKS

    assert after["kv_cache_active_streams"] == 2
    assert after["kv_cache_waiting_requests"] == 0
    assert after["kv_cache_free_blocks"] < TOTAL_BLOCKS
    assert after["kv_cache_free_pages_ratio"] == after["kv_cache_free_blocks"] / TOTAL_BLOCKS
    assert after["kv_cache_prefix_hit_tokens_total"] >= 5
    assert after["kv_cache_prefix_query_tokens_total"] >= 9


def test_evictable_cached_blocks_count_as_free(build, monkeypatch):
    engine = build(max_model_len=64)
    monkeypatch.setattr(engine.kv_cache_manager, "num_available_blocks", lambda: 256, raising=False)
    with TestClient(app) as client:
        metrics = _metrics(client)
    assert metrics["kv_cache_free_blocks"] == 256
    assert metrics["kv_cache_free_pages_ratio"] == 256 / TOTAL_BLOCKS


def test_metrics_without_an_engine(monkeypatch):
    monkeypatch.setattr(server_module, "engine", None)
    monkeypatch.setattr(server_module, "model", object())
    with TestClient(app) as client:
        metrics = _metrics(client)
    assert metrics["kv_cache_free_pages_ratio"] == 1.0
    assert metrics["kv_cache_total_blocks"] == 0


def test_ready_needs_an_engine_and_a_live_step_loop(build, monkeypatch):
    build(max_model_len=32)
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        with monkeypatch.context() as patch:
            patch.setattr(server_module, "engine", None)
            assert client.get("/ready").status_code == 503
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["engine_initialized"] is False
        with monkeypatch.context() as patch:
            patch.setattr(server_module, "_step_task", None)
            assert client.get("/ready").status_code == 503
