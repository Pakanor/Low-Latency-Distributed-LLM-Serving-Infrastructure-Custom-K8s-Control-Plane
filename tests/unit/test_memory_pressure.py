"""Memory-pressure bench logic, checked with fakes: no HuggingFace model."""
import pytest

from app.engine.llm_engine import LLMEngine
from app.memory.manager import PagedKVCacheManager
from app.model.client import MockModelClient
from app.scheduler.scheduler import Scheduler
from bench.engines import _SchedulerEngineBase
from bench.memory_pressure import PoolProbe, drive, scaled_rows, summarize, token_agreement

pytestmark = pytest.mark.unit


class Engine(_SchedulerEngineBase):
    def __init__(self, total_blocks):
        super().__init__()
        manager = PagedKVCacheManager(total_blocks, 4, num_heads=1, head_dim=2, num_layers=1, device="cpu")
        self.scheduler = Scheduler(kv_cache_manager=manager)
        self.engine = LLMEngine(manager, self.scheduler, model_client=MockModelClient(num_layers=1, num_heads=1, head_dim=2))


def requests(n, prompt=4, output=9):
    return [{"id": i, "prompt": [1] * prompt, "output_len": output, "arrival": 0.0} for i in range(n)]


def run(total_blocks, rows):
    engine = Engine(total_blocks)
    probe = PoolProbe(engine)
    return probe, summarize(drive(engine, rows, probe.sample))


def test_scaling_shortens_requests_and_spaces_arrivals():
    row = {"id": "a", "prompt_token_ids": [1] * 9, "prompt_len": 9, "output_len": 6, "arrival_gap": 2.0}
    (first, second) = scaled_rows([row, row], scale=4, rate=0.5)
    assert (len(first["prompt"]), first["output_len"]) == (3, 1)
    assert (first["arrival"], second["arrival"]) == (4.0, 8.0)
    assert [r["arrival"] for r in scaled_rows([row, row], 4, rate=0)] == [0.0, 0.0]


@pytest.mark.parametrize("prompt_len", [1, 2, 5, 1286, 2044])
def test_scaled_request_still_fits_the_scaled_limit(prompt_len):
    row = {"id": "a", "prompt_token_ids": [1] * prompt_len, "prompt_len": prompt_len,
           "output_len": 2048 - prompt_len, "arrival_gap": 0.0}
    (scaled,) = scaled_rows([row], scale=4, rate=0)
    assert len(scaled["prompt"]) + scaled["output_len"] <= 512


def test_enough_memory_means_no_recomputation():
    probe, summary = run(20, requests(3))
    assert (summary["finished"], summary["output_tokens"], summary["peak_sequences"]) == (3, 27, 3)
    assert (probe.scheduler.preemption_count, probe.recomputed_tokens) == (0, 0)


def test_pressure_counts_recomputed_tokens_and_loses_nothing():
    probe, summary = run(5, requests(3))
    assert (summary["finished"], summary["output_tokens"]) == (3, 27)
    assert probe.scheduler.preemption_count > 0
    assert probe.recomputed_tokens > 4 * probe.scheduler.preemption_count
    assert summary["peak_stored_tokens"] <= 20
    assert 0 <= summary["reserved_but_empty"] < 1


def test_agreement_counts_differences_and_skips_rejected():
    def one(tokens, status="finished"):
        return {"requests": [{"id": "a", "status": status, "tokens": tokens}]}

    late = [1] * 32 + [2]
    runs = [one([1] * 33), one(late), one([], "rejected"), one([1] * 33)]
    assert token_agreement(runs) == {"compared": 2, "identical": 1, "first_32_identical": 2}
