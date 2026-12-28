import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.api.server as server_module
from app.api.server import app, set_engine
from app.engine.llm_engine import LLMEngine
from app.memory.manager import PagedKVCacheManager
from app.model.client import MockModelClient
from app.scheduler.scheduler import Scheduler

pytestmark = pytest.mark.engine

PROMPT = "Hi"


class _TokenizerWithoutEos:
    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, token_ids, skip_special_tokens=True):
        eos = getattr(self, "eos_token_id", None)
        return "".join(chr(t) for t in token_ids if not (skip_special_tokens and t == eos))


class _Tokenizer(_TokenizerWithoutEos):
    def __init__(self, eos_token_id):
        self.eos_token_id = eos_token_id


def _make_engine():
    manager = PagedKVCacheManager(
        total_blocks=16, block_size=4, num_heads=2, head_dim=8, device="cpu", num_layers=16
    )
    scheduler = Scheduler(kv_cache_manager=manager, max_batch_size=4)
    return LLMEngine(kv_cache_manager=manager, scheduler=scheduler, model_client=MockModelClient())


def _run(engine, seq, max_steps=20):
    for _ in range(max_steps):
        if seq.is_finished():
            return
        engine.step()
    raise AssertionError("sequence did not finish")


def _free_blocks(engine):
    return engine.kv_cache_manager.get_allocator().get_num_free_blocks()


def _forced_tokens(prompt_len, count=6):
    """What the mock model emits when nothing stops it early."""
    engine = _make_engine()
    seq = engine.add_request(list(range(1, prompt_len + 1)), max_tokens=count)
    _run(engine, seq)
    assert seq.finish_reason == "length"
    assert len(seq.output_token_ids) == count
    return seq.output_token_ids


@pytest.mark.parametrize("position", [0, 1])
def test_engine_stops_on_eos_and_frees_blocks(position):
    tokens = _forced_tokens(3)
    eos = tokens[position]
    assert tokens.index(eos) == position

    engine = _make_engine()
    free_before = _free_blocks(engine)
    seq = engine.add_request([1, 2, 3], max_tokens=6, eos_token_id=eos)
    _run(engine, seq)

    assert seq.output_token_ids == tokens[: position + 1]
    assert seq.finish_reason == "stop"
    assert seq.block_table is None
    assert _free_blocks(engine) == free_before
    assert not engine.has_unfinished_requests()


@pytest.fixture
def serve(monkeypatch):
    """Start the API with a tokenizer; records the sequences it admits."""

    def start(tokenizer):
        engine = _make_engine()
        monkeypatch.setattr(server_module, "tokenizer", tokenizer)
        monkeypatch.setattr(server_module, "model", object())
        monkeypatch.setattr(server_module, "engine", None)
        set_engine(engine)
        admitted = []
        add_request = engine.add_request

        def recording_add_request(*args, **kwargs):
            admitted.append(add_request(*args, **kwargs))
            return admitted[-1]

        monkeypatch.setattr(engine, "add_request", recording_add_request)
        return engine, admitted

    return start


@pytest.mark.parametrize("position", [0, 1])
def test_generate_stops_on_eos(serve, position):
    tokens = _forced_tokens(len(PROMPT))
    engine, admitted = serve(_Tokenizer(tokens[position]))
    free_before = _free_blocks(engine)

    with TestClient(app) as client:
        response = client.post("/generate", json={"prompt": PROMPT, "max_tokens": 6})

    assert response.status_code == 200
    body = response.json()
    assert body["tokens_generated"] == position + 1
    assert body["response"] == "".join(chr(t) for t in tokens[:position])
    assert admitted[0].finish_reason == "stop"
    assert _free_blocks(engine) == free_before


@pytest.mark.parametrize("position", [0, 1])
def test_completions_stops_on_eos(serve, position):
    tokens = _forced_tokens(len(PROMPT))
    engine, admitted = serve(_Tokenizer(tokens[position]))
    free_before = _free_blocks(engine)

    with TestClient(app) as client:
        response = client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 6})

    assert response.status_code == 200
    events = [
        json.loads(line[len("data:"):])
        for line in response.text.splitlines()
        if line.startswith("data:")
    ]
    assert chr(tokens[position]) not in "".join(event["text"] for event in events)
    assert events[-1]["finished"] is True
    assert admitted[0].output_token_ids == tokens[: position + 1]
    assert admitted[0].finish_reason == "stop"
    assert _free_blocks(engine) == free_before


@pytest.mark.parametrize("tokenizer", [_Tokenizer(None), _TokenizerWithoutEos()])
def test_generate_without_eos_runs_to_max_tokens(serve, tokenizer):
    _, admitted = serve(tokenizer)

    with TestClient(app) as client:
        response = client.post("/generate", json={"prompt": PROMPT, "max_tokens": 6})

    assert response.status_code == 200
    assert response.json()["tokens_generated"] == 6
    assert admitted[0].finish_reason == "length"


@pytest.mark.parametrize("ids", [[250, "eos"], ("eos",), {"eos", 251}])
def test_engine_stops_on_any_listed_eos(ids):
    tokens = _forced_tokens(3)
    engine = _make_engine()
    eos = [tokens[1] if i == "eos" else i for i in ids]
    seq = engine.add_request([1, 2, 3], max_tokens=6, eos_token_id=eos)
    _run(engine, seq)
    assert seq.output_token_ids == tokens[:2]
    assert seq.finish_reason == "stop"


@pytest.mark.parametrize("from_model", [lambda eos: eos, lambda eos: [250, eos]])
def test_api_uses_the_generation_config_eos_too(serve, monkeypatch, from_model):
    """Chat models end a turn with an id the tokenizer does not call EOS."""
    tokens = _forced_tokens(len(PROMPT))
    _, admitted = serve(_Tokenizer(251))
    config = SimpleNamespace(eos_token_id=from_model(tokens[1]))
    monkeypatch.setattr(server_module, "model", SimpleNamespace(generation_config=config))

    with TestClient(app) as client:
        response = client.post("/generate", json={"prompt": PROMPT, "max_tokens": 6})

    assert response.json()["tokens_generated"] == 2
    assert admitted[0].finish_reason == "stop"
    assert 251 in admitted[0].eos_token_id
