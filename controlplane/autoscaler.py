"""Scale the engine Deployment on its KV cache pressure."""
import asyncio
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass, replace
from typing import Optional

import httpx

from controlplane import kube, metrics
from controlplane.metrics import EngineMetrics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScalingConfig:
    min_replicas: int = 1
    max_replicas: int = 2
    interval_seconds: float = 5.0
    low_free_kv: float = 0.15
    # Consecutive samples needed: 15 s of pressure, 5 min of quiet.
    up_samples: int = 3
    down_samples: int = 60
    # Time since the last change in either direction.
    up_cooldown_seconds: float = 60.0
    down_cooldown_seconds: float = 300.0

    def __post_init__(self) -> None:
        if not 1 <= self.min_replicas <= self.max_replicas:
            raise ValueError("need 1 <= MIN_REPLICAS <= MAX_REPLICAS")

    @classmethod
    def from_env(cls) -> "ScalingConfig":
        return cls(
            min_replicas=int(os.getenv("MIN_REPLICAS", cls.min_replicas)),
            max_replicas=int(os.getenv("MAX_REPLICAS", cls.max_replicas)),
            interval_seconds=float(os.getenv("INTERVAL_SECONDS", cls.interval_seconds)),
            low_free_kv=float(os.getenv("LOW_FREE_KV", cls.low_free_kv)),
            up_samples=int(os.getenv("UP_SAMPLES", cls.up_samples)),
            down_samples=int(os.getenv("DOWN_SAMPLES", cls.down_samples)),
            up_cooldown_seconds=float(os.getenv("UP_COOLDOWN_SECONDS", cls.up_cooldown_seconds)),
            down_cooldown_seconds=float(os.getenv("DOWN_COOLDOWN_SECONDS", cls.down_cooldown_seconds)),
        )


@dataclass(frozen=True)
class State:
    pressure: int = 0
    quiet: int = 0
    last_change: Optional[float] = None


def under_pressure(reports: list[EngineMetrics], low_free_kv: float) -> bool:
    if any(report.waiting for report in reports):
        return True
    # An idle engine may keep its KV full of cached prefixes; that is not pressure.
    ratios = [report.free_ratio for report in reports if report.free_ratio is not None]
    busy = any(report.active for report in reports)
    return busy and bool(ratios) and sum(ratios) / len(ratios) < low_free_kv


def decide(
    config: ScalingConfig,
    state: State,
    current: int,
    samples: list[Optional[EngineMetrics]],
    now: float,
) -> tuple[int, State]:
    """The wanted replica count and the next state.

    samples has one entry per ready pod, None where the metrics are missing.
    """
    if current == 0:
        return 0, State()  # Someone switched the engine off on purpose.
    if current < config.min_replicas:
        return config.min_replicas, State(last_change=now)

    reports = [sample for sample in samples if sample is not None]
    complete = len(samples) >= current and len(reports) == len(samples)
    if under_pressure(reports, config.low_free_kv):
        state = replace(state, pressure=state.pressure + 1, quiet=0)
    elif not complete:
        # Unknown is never quiet, but it does not disprove earlier pressure:
        # an overloaded engine may be too slow to report.
        state = replace(state, quiet=0)
    elif all(report.active == 0 and report.waiting == 0 for report in reports):
        state = replace(state, pressure=0, quiet=state.quiet + 1)
    else:
        state = replace(state, pressure=0, quiet=0)

    since_change = float("inf") if state.last_change is None else now - state.last_change
    # While a pod is still starting, more capacity is already on its way.
    starting = len(samples) < current
    if (
        state.pressure >= config.up_samples
        and current < config.max_replicas
        and not starting
        and since_change >= config.up_cooldown_seconds
    ):
        return current + 1, State(last_change=now)
    # Kubernetes picks which pod to remove, so no pod may have a stream. A request
    # that arrives between this sample and the pod's removal can still be hit; it
    # then has the pod's termination grace period to finish.
    if (
        state.quiet >= config.down_samples
        and current > config.min_replicas
        and since_change >= config.down_cooldown_seconds
    ):
        return current - 1, State(last_change=now)
    return current, state


async def tick(
    config: ScalingConfig,
    state: State,
    api: kube.KubeApi,
    engines: httpx.AsyncClient,
    service: str,
    deployment: str,
    now: float,
) -> State:
    current = await api.get_replicas(deployment)
    urls = await api.ready_urls(service)
    samples = await asyncio.gather(*(metrics.fetch(engines, url) for url in urls))
    desired, next_state = decide(config, state, current, list(samples), now)
    if desired != current:
        logger.info("scaling %s from %d to %d", deployment, current, desired)
        await api.set_replicas(deployment, desired)
    return next_state


async def run() -> None:
    config = ScalingConfig.from_env()
    service = os.getenv("ENGINE_SERVICE", "llm-engine-service")
    deployment = os.getenv("ENGINE_DEPLOYMENT", "llm-engine-primary")
    api = kube.from_cluster()
    state = State()
    async with httpx.AsyncClient(trust_env=False) as engines:
        while True:
            try:
                state = await tick(config, state, api, engines, service, deployment, time.monotonic())
            except Exception as exc:
                # Not a sample: a gap must not count towards a quiet period.
                state = replace(state, quiet=0)
                logger.warning("autoscaler tick failed: %r", exc)
            await asyncio.sleep(config.interval_seconds)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # Python as PID 1 ignores SIGTERM unless it has a handler.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    asyncio.run(run())
