import asyncio
import json

import httpx
import pytest

from controlplane.autoscaler import ScalingConfig, State, decide, tick
from controlplane.kube import KubeApi
from controlplane.metrics import EngineMetrics

CONFIG = ScalingConfig(up_samples=3, down_samples=4, up_cooldown_seconds=10, down_cooldown_seconds=20)
IDLE = EngineMetrics(1.0, 0, 0)
BUSY = EngineMetrics(0.6, 3, 0)
WAITING = EngineMetrics(0.6, 8, 2)
LOW_KV = EngineMetrics(0.05, 4, 0)


def run(current, steps, state=State(), start=1000.0, config=CONFIG):
    """Feed one sample per second and return the replica count after each."""
    counts = []
    for offset, samples in enumerate(steps):
        current, state = decide(config, state, current, samples, start + offset)
        counts.append(current)
    return counts


@pytest.mark.parametrize("sample", [WAITING, LOW_KV])
def test_scales_up_after_consecutive_pressure(sample):
    assert run(1, [[sample]] * 3) == [1, 1, 2]


def test_pressure_must_be_consecutive():
    assert run(1, [[WAITING], [WAITING], [BUSY], [WAITING], [WAITING]]) == [1] * 5


def test_never_above_the_maximum():
    assert run(2, [[WAITING, WAITING]] * 10) == [2] * 10


def test_low_kv_is_averaged_and_ignored_when_idle():
    config = ScalingConfig(max_replicas=3, up_samples=1)
    assert run(2, [[LOW_KV, BUSY]], config=config) == [2]
    assert run(1, [[EngineMetrics(0.0, 0, 0)]], config=config) == [1]


def test_does_not_scale_up_again_while_a_pod_starts():
    config = ScalingConfig(max_replicas=3, up_samples=1, up_cooldown_seconds=0)
    assert run(2, [[WAITING]] * 5, config=config) == [2] * 5
    assert run(2, [[WAITING, IDLE]], config=config) == [3]


def test_cooldowns():
    state = State(last_change=1000.0)
    assert run(1, [[WAITING]] * 11, state) == [1] * 10 + [2]
    assert run(2, [[IDLE, IDLE]] * 21, state) == [2] * 20 + [1]


def test_scales_down_after_a_quiet_period_but_not_below_the_minimum():
    assert run(2, [[IDLE, IDLE]] * 4) == [2, 2, 2, 1]
    assert run(1, [[IDLE]] * 10) == [1] * 10


def test_one_active_stream_anywhere_prevents_scale_down():
    one_stream = EngineMetrics(0.99, 1, 0)
    assert run(2, [[IDLE, one_stream]] * 10) == [2] * 10
    assert run(2, [[IDLE, IDLE]] * 3 + [[IDLE, one_stream]] + [[IDLE, IDLE]] * 3) == [2] * 7


@pytest.mark.parametrize("samples", [
    [],
    [IDLE],
    [IDLE, None],
    [None, None],
    [IDLE, EngineMetrics(1.0, None, 0)],
    [IDLE, EngineMetrics(1.0, 0, None)],
])
def test_missing_metrics_never_scale_down(samples):
    assert run(2, [samples] * 20) == [2] * 20


def test_missing_metrics_do_not_hide_pressure():
    assert run(1, [[WAITING], [None], [WAITING], [WAITING]]) == [1, 1, 1, 2]


def test_zero_replicas_are_left_alone_and_the_minimum_is_restored():
    assert run(0, [[]] * 3) == [0] * 3
    assert run(1, [[IDLE]], config=ScalingConfig(min_replicas=2, max_replicas=3)) == [2]


def test_invalid_limits():
    with pytest.raises(ValueError):
        ScalingConfig(min_replicas=3, max_replicas=2)


def test_tick_patches_the_scale_only_on_a_change():
    patches = []

    def kube_handler(request):
        if request.method == "PATCH":
            patches.append(json.loads(request.content))
        if request.url.path.endswith("/scale"):
            return httpx.Response(200, json={"spec": {"replicas": 1}})
        return httpx.Response(200, json={"items": [
            {"ports": [{"port": 8000}], "endpoints": [{"addresses": ["10.0.0.1"]}]}
        ]})

    def engine_handler(request):
        assert str(request.url) == "http://10.0.0.1:8000/metrics"
        return httpx.Response(200, text="kv_cache_active_streams 8\nkv_cache_waiting_requests 3\n")

    async def scenario():
        kube = httpx.AsyncClient(transport=httpx.MockTransport(kube_handler), base_url="https://kube")
        engines = httpx.AsyncClient(transport=httpx.MockTransport(engine_handler))
        async with kube, engines:
            state = State()
            for now in range(3):
                assert patches == []
                state = await tick(CONFIG, state, KubeApi(kube, "ns"), engines, "svc", "engine", now)
            return state

    assert asyncio.run(scenario()) == State(last_change=2)
    assert patches == [{"spec": {"replicas": 2}}]
