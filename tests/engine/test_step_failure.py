"""A failed forward pass or prefix allocation must not corrupt or strand requests."""

import json
import logging

import pytest
from fastapi.testclient import TestClient

import app.api.server as server_module
from app.api.server import app, set_engine
from app.engine.llm_engine import LLMEngine
from app.memory.manager import PagedKVCacheManager
from app.model.client import MockModelClient
from app.scheduler.scheduler import Scheduler
from app.scheduler.sequence import SequenceStatus

pytestmark = pytest.mark.engine

TOTAL_BLOCKS = 16


class _FlakyClient(MockModelClient):
    """Raises on the prefill and/or decode calls while the flag is set."""

    def __init__(self, fail_prefill=False, fail_decode=False):
        super().__init__()
        self.fail_prefill = fail_prefill
        self.fail_decode = fail_decode

    def generate_step_tensor(self, seq_id, input_ids, past_key_values=None):
        is_prefill = past_key_values is None
        if self.fail_prefill if is_prefill else self.fail_decode:
            raise RuntimeError("forward failed")
        return super().generate_step_tensor(seq_id, input_ids, past_key_values)


def _make_engine(client):
    manager = PagedKVCacheManager(
        total_blocks=TOTAL_BLOCKS,
        block_size=4,
        num_heads=2,
        head_dim=8,
        device="cpu",
        num_layers=16,
    )
    scheduler = Scheduler(kv_cache_manager=manager, max_batch_size=4)
    engine = LLMEngine(
        kv_cache_manager=manager, scheduler=scheduler, model_client=client
    )
    return engine, manager.get_allocator()


def _run_to_completion(engine, max_steps=20):
    for _ in range(max_steps):
        if not engine.has_unfinished_requests():
            return
        engine.step()
    pytest.fail("engine still has unfinished requests")


def _assert_failed(seq):
    assert seq.status == SequenceStatus.FINISHED
    assert seq.finish_reason == "error"
    assert seq.block_table is None


def test_failed_prefill_ends_sequence_and_engine_recovers(caplog):
    client = _FlakyClient(fail_prefill=True)
    engine, allocator = _make_engine(client)
    seq = engine.add_request([1, 2, 3, 4, 5], max_tokens=4)

    with caplog.at_level(logging.ERROR):
        result = engine.step()

    assert result == {"finished": [seq], "running": []}
    _assert_failed(seq)
    assert seq.output_token_ids == []
    assert not engine.has_unfinished_requests()
    assert allocator.get_num_free_blocks() == TOTAL_BLOCKS
    assert any(record.exc_info for record in caplog.records)

    client.fail_prefill = False
    later = engine.add_request([1, 2, 3], max_tokens=3)
    _run_to_completion(engine)
    assert later.output_token_ids == [103, 104, 105]
    assert later.finish_reason == "length"
    assert allocator.get_num_free_blocks() == TOTAL_BLOCKS


def test_failed_decode_keeps_prefills_of_the_same_step():
    client = _FlakyClient()
    engine, allocator = _make_engine(client)
    decoding = engine.add_request([1, 2, 3], max_tokens=5)
    engine.step()

    client.fail_decode = True
    prefilling = engine.add_request([1, 2, 3, 4], max_tokens=3)
    result = engine.step()

    assert result == {"finished": [decoding], "running": [prefilling]}
    _assert_failed(decoding)
    assert decoding.output_token_ids == [103]

    client.fail_decode = False
    _run_to_completion(engine)
    assert prefilling.output_token_ids == [104, 105, 106]
    assert prefilling.finish_reason == "length"
    assert allocator.get_num_free_blocks() == TOTAL_BLOCKS


def test_failed_prefill_keeps_decodes_of_the_same_step():
    client = _FlakyClient()
    engine, allocator = _make_engine(client)
    decoding = engine.add_request([1, 2, 3], max_tokens=4)
    engine.step()

    client.fail_prefill = True
    prefilling = engine.add_request([1, 2, 3, 4], max_tokens=3)
    result = engine.step()

    assert result == {"finished": [prefilling], "running": [decoding]}
    _assert_failed(prefilling)
    assert decoding.block_table.get_tokens_count() == decoding.total_len - 1

    _run_to_completion(engine)
    assert decoding.output_token_ids == [103, 104, 105, 106]
    assert decoding.finish_reason == "length"
    assert allocator.get_num_free_blocks() == TOTAL_BLOCKS


@pytest.mark.parametrize("error", [RuntimeError, MemoryError])
def test_failed_prefix_allocation_keeps_sequence_waiting(monkeypatch, error):
    engine, allocator = _make_engine(MockModelClient())
    decoding = engine.add_request([1, 2, 3], max_tokens=4)
    engine.step()

    manager = engine.kv_cache_manager
    real_allocate = manager.allocate_prefix_blocks

    def partial_allocate(seq):
        manager.init_sequence_table(seq)
        for _ in range(5):
            seq.block_table.append_token()
        raise error("allocation failed")

    monkeypatch.setattr(manager, "allocate_prefix_blocks", partial_allocate)
    waiting = engine.add_request(list(range(1, 10)), max_tokens=2)
    result = engine.step()

    assert result == {"finished": [], "running": [decoding]}
    assert decoding.output_token_ids == [103, 104]
    assert engine.scheduler.waiting == [waiting]
    assert waiting.status == SequenceStatus.WAITING
    assert waiting.block_table is None
    assert allocator.get_num_free_blocks() == TOTAL_BLOCKS - 1

    monkeypatch.setattr(manager, "allocate_prefix_blocks", real_allocate)
    _run_to_completion(engine)
    assert decoding.output_token_ids == [103, 104, 105, 106]
    assert waiting.output_token_ids == [109, 110]
    assert allocator.get_num_free_blocks() == TOTAL_BLOCKS


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(chr(t) for t in token_ids if 0 <= t < 128)


@pytest.fixture
def failing_server(monkeypatch):
    monkeypatch.setattr(server_module, "tokenizer", _FakeTokenizer(), raising=False)
    monkeypatch.setattr(server_module, "model", object(), raising=False)
    previous_engine = server_module.engine
    client = _FlakyClient(fail_prefill=True)
    engine, _ = _make_engine(client)
    set_engine(engine)
    with TestClient(app) as test_client:
        yield test_client, client
    set_engine(previous_engine)


def test_generate_returns_500_when_forward_fails(failing_server):
    test_client, client = failing_server
    body = {"prompt": "Hi", "max_tokens": 3}

    assert test_client.post("/generate", json=body).status_code == 500

    client.fail_prefill = False
    response = test_client.post("/generate", json=body)
    assert response.status_code == 200
    assert response.json()["tokens_generated"] == 3


def test_completions_ends_with_error_event_when_forward_fails(failing_server):
    test_client, _ = failing_server
    response = test_client.post(
        "/v1/completions", json={"prompt": "Hi", "max_tokens": 3}
    )

    events = [
        json.loads(line[len("data: "):])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert events == [{"error": "generation_failed", "finished": True}]
