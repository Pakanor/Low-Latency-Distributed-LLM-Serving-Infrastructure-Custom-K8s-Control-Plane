"""Read the engine's Prometheus text metrics."""
import math
import re
from dataclasses import dataclass
from typing import Optional

import httpx

_SAMPLE = re.compile(r"^([a-zA-Z_:][\w:]*)(?:\{.*\})?\s+(\S+)(?:\s+-?\d+)?$")


def parse(text: str) -> dict[str, float]:
    """Metric name -> value. Labels are ignored; unreadable lines are skipped."""
    values = {}
    for line in text.splitlines():
        match = _SAMPLE.match(line.strip())
        if match is None:
            continue
        try:
            value = float(match[2])
        except ValueError:
            continue
        if math.isfinite(value):
            values[match[1]] = value
    return values


@dataclass(frozen=True)
class EngineMetrics:
    """None means that the engine did not report the value."""

    free_ratio: Optional[float] = None
    active: Optional[float] = None
    waiting: Optional[float] = None

    @classmethod
    def from_text(cls, text: str) -> "EngineMetrics":
        values = parse(text)
        free_ratio = values.get("kv_cache_free_pages_ratio")
        total = values.get("kv_cache_total_blocks")
        free = values.get("kv_cache_free_blocks")
        if free_ratio is None and total and free is not None:
            free_ratio = free / total
        return cls(
            free_ratio,
            values.get("kv_cache_active_streams"),
            values.get("kv_cache_waiting_requests"),
        )


async def fetch(client: httpx.AsyncClient, url: str) -> Optional[EngineMetrics]:
    """The replica's metrics, or None if it did not answer."""
    try:
        response = await client.get(f"{url}/metrics", timeout=2.0)
        response.raise_for_status()
    except httpx.HTTPError:
        return None
    return EngineMetrics.from_text(response.text)
