from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from app.engine.llm_engine import LLMEngine
from app.engine.sampling import sample_token
from app.memory.manager import PagedKVCacheManager
from app.model.client import MockModelClient
from app.scheduler.scheduler import Scheduler
from app.scheduler.sequence import Sequence

PROMPT = [5, 17, 42, 8]
PROBS = [0.05, 0.5, 0.15, 0.3]


def _draws(logits, n, seed=0, **params):
    generator = torch.Generator().manual_seed(seed)
    return [sample_token(logits, generator=generator, **params) for _ in range(n)]


def test_temperature_zero_is_exact_argmax():
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        for _ in range(50):
            logits = torch.randn(100, dtype=dtype)
            assert sample_token(logits, 0.0, 0.5) == int(logits.argmax())
    tied = torch.tensor([1.0, 3.0, 3.0, 2.0])
    assert sample_token(tied, 0.0, 1.0) == int(tied.argmax())


def test_top_p_cuts_the_tail():
    logits = torch.tensor(PROBS).log()
    assert set(_draws(logits, 500, temperature=1.0, top_p=0.4)) == {1}
    assert set(_draws(logits, 500, temperature=1.0, top_p=0.7)) == {1, 3}
    assert set(_draws(logits, 500, temperature=1.0, top_p=0.9)) == {1, 2, 3}
    assert set(_draws(logits, 500, temperature=1.0, top_p=1.0)) == {0, 1, 2, 3}


def test_tiny_top_p_keeps_the_top_token():
    logits = torch.zeros(1000)
    logits[7] = 0.1
    assert set(_draws(logits, 20, temperature=1.0, top_p=1e-9)) == {7}


@pytest.mark.parametrize("temperature", [1e-3, 1e-40, 5e-324])
def test_tiny_temperature_does_not_overflow(temperature):
    logits = torch.tensor([10.0, 30.0, 20.0])
    assert set(_draws(logits, 20, temperature=temperature, top_p=1.0)) == {1}


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_frequencies_follow_the_tempered_softmax(temperature):
    logits = torch.tensor(PROBS).log()
    n = 5000
    counts = torch.bincount(
        torch.tensor(_draws(logits, n, temperature=temperature, top_p=1.0)), minlength=4)
    expected = torch.softmax(logits / temperature, dim=-1)
    assert torch.allclose(counts / n, expected, atol=0.03)


def test_same_seed_gives_the_same_draws():
    logits = torch.zeros(1000)
    params = dict(temperature=1.0, top_p=0.9)
    assert _draws(logits, 20, seed=1, **params) == _draws(logits, 20, seed=1, **params)
    assert _draws(logits, 20, seed=1, **params) != _draws(logits, 20, seed=2, **params)


@pytest.mark.parametrize("params", [
    {"temperature": -0.1},
    {"temperature": float("nan")},
    {"temperature": float("inf")},
    {"top_p": 0.0},
    {"top_p": 1.1},
    {"top_p": float("nan")},
])
def test_sequence_rejects_out_of_range(params):
    with pytest.raises(ValueError, match=next(iter(params))):
        Sequence(seq_id=1, prompt_token_ids=[1], **params)


def test_sequence_defaults_are_greedy():
    seq = Sequence(seq_id=1, prompt_token_ids=[1])
    assert (seq.temperature, seq.top_p, seq.generator) == (0.0, 1.0, None)


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    )).eval()


def _engine(model, **kwargs):
    config = LlamaConfig(hidden_size=32, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2)
    manager = PagedKVCacheManager.from_model_config(
        config, total_blocks=64, block_size=4, dtype=torch.float32, device="cpu")
    scheduler = Scheduler(kv_cache_manager=manager, max_batch_size=4,
                          max_num_batched_tokens=256, block_size=4,
                          allocator=manager.get_allocator())
    return LLMEngine(kv_cache_manager=manager, scheduler=scheduler, model=model, **kwargs)


def _generate(model, *params, max_tokens=12):
    engine = _engine(model)
    seqs = [engine.add_request(PROMPT, max_tokens=max_tokens, **p) for p in params]
    for _ in range(max_tokens + 2):
        engine.step()
    assert all(seq.is_finished() for seq in seqs)
    return [seq.output_token_ids for seq in seqs]


def test_engine_samples_each_sequence_with_its_own_parameters(tiny_model):
    # Plain HF first: the engine permanently switches the attention implementation.
    ids = list(PROMPT)
    with torch.no_grad():
        for _ in range(12):
            ids.append(int(tiny_model(torch.tensor([ids])).logits[0, -1].argmax()))
    greedy = ids[len(PROMPT):]

    hot = {"temperature": 1.0, "seed": 3}
    mixed = _generate(tiny_model, {}, hot, {"temperature": 1.0, "top_p": 1e-9}, hot)
    assert mixed[0] == greedy
    assert mixed[1] != greedy
    assert mixed[2] == greedy
    # A seeded request does not depend on what it is batched with.
    assert mixed[3] == mixed[1] == _generate(tiny_model, hot)[0]


def test_local_generate_step_samples():
    logits = torch.zeros(1, 1, 1000)
    logits[0, 0, 7] = 0.1

    class Model:
        def forward(self, *_args, **_kwargs):
            return SimpleNamespace(logits=logits, past_key_values=())

        __call__ = forward

    engine = LLMEngine(kv_cache_manager=None, scheduler=None, model=Model())

    def tokens(**params):
        seq = Sequence(seq_id=1, prompt_token_ids=[1], **params)
        return {engine._local_generate_step(1, [1], is_prefill=True, seq=seq)[0]
                for _ in range(20)}

    assert tokens() == {7}
    assert engine._local_generate_step(1, [1], is_prefill=True)[0] == 7
    assert len(tokens(temperature=1.0, seed=0)) > 1


@pytest.mark.parametrize("model", [None, object()])
def test_remote_model_rejects_sampling(model):
    engine = _engine(model, model_client=MockModelClient())
    with pytest.raises(ValueError, match="temperature"):
        engine.add_request(PROMPT, temperature=0.7)
    assert not engine.has_unfinished_requests()
    engine.add_request(PROMPT)
