import pytest
import torch
from fastapi.testclient import TestClient
from transformers import LlamaConfig, LlamaForCausalLM

import app.api.server as server_module
from app.api.server import app, set_engine
from app.engine.llm_engine import LLMEngine
from app.memory.manager import PagedKVCacheManager
from app.model.client import MockModelClient
from app.scheduler.scheduler import Scheduler

pytestmark = pytest.mark.engine

ENDPOINTS = ["/generate", "/v1/completions"]


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(str(t) for t in token_ids)


@pytest.fixture
def setup(monkeypatch):
    """Returns a function that installs an engine and records admitted sequences."""
    def install(local_model):
        torch.manual_seed(0)
        config = LlamaConfig(
            vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        )
        model = LlamaForCausalLM(config).eval() if local_model else object()
        manager = PagedKVCacheManager.from_model_config(
            config, total_blocks=64, block_size=4, dtype=torch.float32, device="cpu")
        engine = LLMEngine(
            kv_cache_manager=manager,
            scheduler=Scheduler(kv_cache_manager=manager, max_batch_size=4),
            model_client=MockModelClient(num_layers=2),
        )
        monkeypatch.setattr(server_module, "tokenizer", _FakeTokenizer())
        monkeypatch.setattr(server_module, "model", model)
        monkeypatch.setattr(server_module, "engine", None)
        set_engine(engine)

        admitted = []
        add_request = engine.add_request

        def recording(**kwargs):
            admitted.append(add_request(**kwargs))
            return admitted[-1]

        monkeypatch.setattr(engine, "add_request", recording)
        return admitted
    return install


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_parameters_reach_the_sequence(setup, endpoint):
    admitted = setup(local_model=True)
    body = {"prompt": "Hi", "max_tokens": 8}
    hot = {**body, "temperature": 1.5, "top_p": 0.9, "seed": 3}
    with TestClient(app) as client:
        for request in (body, hot, hot):
            assert client.post(endpoint, json=request).status_code == 200

    greedy, first, second = admitted
    assert (greedy.temperature, greedy.top_p, greedy.generator) == (0.0, 1.0, None)
    assert (first.temperature, first.top_p) == (1.5, 0.9)
    assert len(greedy.output_token_ids) == 8
    assert first.output_token_ids == second.output_token_ids != greedy.output_token_ids


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("params", [
    {"top_p": 0}, {"top_p": 1.1}, {"temperature": -1}, {"temperature": 2.1}])
def test_out_of_range_is_rejected(setup, endpoint, params):
    admitted = setup(local_model=False)
    with TestClient(app) as client:
        response = client.post(endpoint, json={"prompt": "Hi", "max_tokens": 1, **params})
    assert response.status_code == 422
    assert admitted == []


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_sampling_without_a_local_model_is_an_error(setup, endpoint):
    setup(local_model=False)
    with TestClient(app) as client:
        response = client.post(
            endpoint, json={"prompt": "Hi", "max_tokens": 1, "temperature": 0.7})
    assert response.status_code == 400
    assert "temperature" in response.json()["detail"]
