"""Latency histograms and request counters of one engine."""
import time

from prometheus_client import CollectorRegistry, Counter, Histogram, disable_created_metrics, generate_latest

from app.scheduler.sequence import Sequence

disable_created_metrics()

# Wide, because one engine on a CPU goes from 0.1 s when idle to a minute when full.
WAIT_BUCKETS = (0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60, 120)
TOKEN_BUCKETS = (0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.4, 0.6, 1, 2, 5)
REQUEST_BUCKETS = (0.5, 1, 2, 5, 10, 20, 30, 60, 90, 120, 180, 300)

FINISH_REASONS = ("stop", "length", "timeout", "abort", "error")
REJECT_REASONS = ("full", "invalid")


class EngineMetrics:
    """Times are taken in the engine: network and slow clients are not included."""

    def __init__(self) -> None:
        # One registry per engine, so that several can live in one process.
        self.registry = CollectorRegistry()
        self.queue_time = Histogram(
            "llm_queue_seconds", "Time from arrival to the first scheduled step.",
            buckets=WAIT_BUCKETS, registry=self.registry)
        self.first_token = Histogram(
            "llm_time_to_first_token_seconds", "Time from arrival to the first token.",
            buckets=WAIT_BUCKETS, registry=self.registry)
        self.token_gap = Histogram(
            "llm_inter_token_seconds", "Time between two tokens of a request, preemptions included.",
            buckets=TOKEN_BUCKETS, registry=self.registry)
        self.duration = Histogram(
            "llm_request_duration_seconds", "Time from arrival to the end of a completed request.",
            buckets=REQUEST_BUCKETS, registry=self.registry)
        self.finished = Counter(
            "llm_requests_finished_total", "Requests that ended, by reason.",
            ["reason"], registry=self.registry)
        self.rejected = Counter(
            "llm_requests_rejected_total", "Requests refused on arrival, by reason.",
            ["reason"], registry=self.registry)
        self.prompt_tokens = Counter(
            "llm_prompt_tokens_total", "Prompt tokens of the admitted requests.", registry=self.registry)
        self.generated_tokens = Counter(
            "llm_generated_tokens_total", "Generated tokens.", registry=self.registry)
        # Report 0 from the start: a series that appears later hides its first events.
        for reason in FINISH_REASONS:
            self.finished.labels(reason)
        for reason in REJECT_REASONS:
            self.rejected.labels(reason)

    def on_scheduled(self, seq: Sequence) -> None:
        """Only the first call counts: a preempted sequence is scheduled again."""
        if seq.scheduled_at is None:
            seq.scheduled_at = time.monotonic()
            self.queue_time.observe(seq.scheduled_at - seq.created_at)
            self.prompt_tokens.inc(len(seq.prompt_token_ids))

    def on_token(self, seq: Sequence) -> None:
        now = time.monotonic()
        if seq.last_token_at is None:
            self.first_token.observe(now - seq.created_at)
        else:
            self.token_gap.observe(now - seq.last_token_at)
        seq.last_token_at = now
        self.generated_tokens.inc()

    def on_finished(self, seq: Sequence) -> None:
        self.finished.labels(seq.finish_reason).inc()
        if seq.finish_reason in ("stop", "length"):
            self.duration.observe(time.monotonic() - seq.created_at)

    def render(self) -> str:
        return generate_latest(self.registry).decode()
