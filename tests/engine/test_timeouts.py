import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

import app.api.server as server_module
from app.api.server import app, set_engine
from app.engine.llm_engine import LLMEngine
from app.memory.manager import PagedKVCacheManager
from app.model.client import MockModelClient
from app.scheduler.scheduler import Scheduler

pytestmark = pytest.mark.engine

TOTAL_BLOCKS = 16
STALL_SECONDS = 4.0
ENDPOINTS = ["/generate", "/v1/completions"]


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(chr(t) for t in token_ids if 0 <= t < 128)


class _SlowClient(MockModelClient):
    """Sleeps before every step, or blocks until released when stalled."""

    def __init__(self, delay=0.0, stalled=False):
        super().__init__()
        self.delay = delay
        self.release = threading.Event()
        if not stalled:
            self.release.set()

    def generate_step_tensor(self, *args, **kwargs):
        self.release.wait(STALL_SECONDS)
        time.sleep(self.delay)
        return super().generate_step_tensor(*args, **kwargs)


@pytest.fixture
def build(monkeypatch):
    def _build(timeout=0.0, delay=0.0, stalled=False):
        manager = PagedKVCacheManager(
            total_blocks=TOTAL_BLOCKS,
            block_size=4,
            num_heads=2,
            head_dim=8,
            device="cpu",
            num_layers=16,
        )
        engine = LLMEngine(
            kv_cache_manager=manager,
            scheduler=Scheduler(kv_cache_manager=manager, max_batch_size=4),
            model_client=_SlowClient(delay, stalled),
        )
        engine.requests = []
        add_request = engine.add_request

        def recording_add_request(*args, **kwargs):
            seq = add_request(*args, **kwargs)
            engine.requests.append(seq)
            return seq

        engine.add_request = recording_add_request
        monkeypatch.setattr(server_module, "tokenizer", _FakeTokenizer())
        monkeypatch.setattr(server_module, "model", object())
        monkeypatch.setattr(server_module, "engine", None)
        monkeypatch.setattr(server_module, "REQUEST_TIMEOUT_SECONDS", timeout)
        set_engine(engine)
        return engine

    return _build


def _post(client, endpoint, max_tokens):
    return client.post(endpoint, json={"prompt": "Hi", "max_tokens": max_tokens})


def _frames(response):
    return [
        json.loads(line[len("data:"):])
        for line in response.text.splitlines()
        if line.startswith("data:")
    ]


def _assert_timed_out(endpoint, response):
    if endpoint == "/generate":
        assert response.status_code == 504
        return
    assert response.status_code == 200
    frames = _frames(response)
    assert frames[-1] == {"error": "timeout", "finished": True}
    assert not any(frame["finished"] for frame in frames[:-1])


def _assert_completed(endpoint, response, tokens):
    assert response.status_code == 200
    if endpoint == "/generate":
        assert response.json()["tokens_generated"] == tokens
        return
    frames = _frames(response)
    assert not any("error" in frame for frame in frames)
    assert len([frame for frame in frames if "token_id" in frame]) == tokens
    assert frames[-1]["finished"] is True


def _wait_until(condition, seconds=5.0):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    assert condition()


@pytest.mark.parametrize(
    "deadline_offset, abandoned, reason",
    [
        (-1.0, False, "timeout"),
        (-1.0, True, "timeout"),  # the handler timed out before the sweep ran
        (3600.0, True, "abort"),
        (None, True, "abort"),
    ],
)
def test_sweep_records_reason(build, deadline_offset, abandoned, reason):
    engine = build()
    deadline = None if deadline_offset is None else time.monotonic() + deadline_offset
    seq = engine.add_request([1, 2, 3], max_tokens=5, deadline=deadline)
    engine.step()
    seq.abandon_requested = abandoned

    assert engine.sweep_abandoned() == [seq]
    assert seq.finish_reason == reason
    assert engine.scheduler.allocator.get_num_free_blocks() == TOTAL_BLOCKS


def test_sweep_keeps_request_before_its_deadline(build):
    engine = build()
    engine.add_request([1, 2, 3], max_tokens=5, deadline=time.monotonic() + 3600)
    assert engine.sweep_abandoned() == []


@pytest.mark.parametrize("timeout", [0.0, 60.0])
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_request_within_timeout_completes(build, endpoint, timeout):
    engine = build(timeout=timeout, delay=0.05)
    with TestClient(app) as client:
        response = _post(client, endpoint, max_tokens=4)
    _assert_completed(endpoint, response, tokens=4)
    assert engine.requests[0].finish_reason == "length"


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_stalled_engine_times_out(build, endpoint):
    """The handler notices first: no step ever completes."""
    engine = build(timeout=0.3, stalled=True)
    with TestClient(app) as client:
        start = time.monotonic()
        response = _post(client, endpoint, max_tokens=5)
        elapsed = time.monotonic() - start
        engine.model_client.release.set()
        _assert_timed_out(endpoint, response)
        assert 0.3 <= elapsed < STALL_SECONDS - 1

        _wait_until(lambda: engine.requests[0].is_finished())
    assert engine.requests[0].finish_reason == "timeout"
    assert engine.scheduler.allocator.get_num_free_blocks() == TOTAL_BLOCKS


@pytest.mark.parametrize("tokens_before", [0, 2])
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_sweep_notices_deadline_first(build, endpoint, tokens_before):
    """The deadline passes just before a sweep: the first one, or mid-stream."""
    engine = build(timeout=60.0, delay=0.05)
    sweep = engine.sweep_abandoned
    abandoned_when_swept = []

    def expire_then_sweep():
        for seq in engine.requests:
            if len(seq.output_token_ids) == tokens_before:
                seq.deadline = time.monotonic() - 1
                abandoned_when_swept.append(seq.abandon_requested)
        return sweep()

    engine.sweep_abandoned = expire_then_sweep
    with TestClient(app) as client:
        response = _post(client, endpoint, max_tokens=5)
    assert engine.requests[0].finish_reason == "timeout"
    assert abandoned_when_swept[0] is False
    _assert_timed_out(endpoint, response)


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_completion_before_deadline_is_noticed_is_success(build, endpoint):
    engine = build(timeout=60.0, delay=0.05)
    step = engine.step

    def step_then_expire():
        result = step()
        for seq in result["finished"]:
            seq.deadline = time.monotonic() - 1
        return result

    engine.step = step_then_expire
    with TestClient(app) as client:
        response = _post(client, endpoint, max_tokens=2)
    _assert_completed(endpoint, response, tokens=2)
