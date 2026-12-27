"""SSE streaming must deliver every token, however slowly the client reads."""

import asyncio
import json
import time

import pytest

import app.api.server as server_module
from app.api.server import CompletionRequest, create_completion
from app.scheduler.sequence import Sequence

pytestmark = pytest.mark.engine

TOKENS = [ord(c) for c in "abcdef"]


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(chr(t) for t in token_ids)


class _FakeRequest:
    disconnected = False

    async def is_disconnected(self):
        return self.disconnected


class _FakeScheduler:
    def is_full(self):
        return False


class _FakeEngine:
    """Hands out one sequence; the test decides when each token is produced."""

    def __init__(self):
        self.scheduler = _FakeScheduler()
        self.sequence = None

    def add_request(self, prompt_token_ids, max_tokens, deadline=None, **kwargs):
        self.sequence = Sequence(
            seq_id=1,
            prompt_token_ids=prompt_token_ids,
            max_tokens=max_tokens,
            deadline=deadline,
        )
        return self.sequence

    def step(self, count=1):
        """Produce tokens and wake the stream, as _step_loop does."""
        for _ in range(count):
            self.sequence.append_token(TOKENS[len(self.sequence.output_token_ids)])
        event = server_module.sequence_events.get(self.sequence.seq_id)
        if event is not None:
            event.set()


@pytest.fixture
def engine(monkeypatch):
    fake = _FakeEngine()
    monkeypatch.setattr(server_module, "engine", fake)
    monkeypatch.setattr(server_module, "tokenizer", _FakeTokenizer())
    monkeypatch.setattr(server_module, "sequence_events", {})
    return fake


def _run(scenario, max_tokens):
    async def main():
        server_module.step_event = asyncio.Event()
        request = _FakeRequest()
        response = await create_completion(
            CompletionRequest(prompt="Hi", max_tokens=max_tokens), request
        )
        return await scenario(response.body_iterator, request)

    try:
        return asyncio.run(asyncio.wait_for(main(), timeout=10))
    finally:
        server_module.step_event = None


async def _read(stream):
    return json.loads(await anext(stream))


async def _drain(stream):
    return [json.loads(event) async for event in stream]


def _assert_complete(events, count):
    *tokens, final = events
    assert [event["token_id"] for event in tokens] == TOKENS[:count]
    assert [event["text"] for event in tokens] == [chr(t) for t in TOKENS[:count]]
    assert all(set(event) == {"text", "token_id", "finished"} for event in tokens)
    assert not any(event["finished"] for event in tokens[:-1])
    assert final == {"finished": True, "text": ""}
    assert server_module.sequence_events == {}


def test_finish_while_client_is_slow(engine):
    async def scenario(stream, request):
        engine.step()
        events = [await _read(stream)]
        engine.step(3)
        return events + await _drain(stream)

    _assert_complete(_run(scenario, max_tokens=4), 4)


def test_finish_while_client_is_inside_a_batch(engine):
    async def scenario(stream, request):
        engine.step(3)
        events = [await _read(stream)]
        engine.step(2)
        return events + await _drain(stream)

    _assert_complete(_run(scenario, max_tokens=5), 5)


def test_finish_before_stream_starts(engine):
    async def scenario(stream, request):
        engine.step(3)
        return await _drain(stream)

    _assert_complete(_run(scenario, max_tokens=3), 3)


def test_only_last_token_of_final_batch_is_marked_finished(engine):
    async def scenario(stream, request):
        reader = asyncio.create_task(_drain(stream))
        await asyncio.sleep(0.05)  # the stream is now waiting for tokens
        engine.step(3)
        return await reader

    events = _run(scenario, max_tokens=3)
    _assert_complete(events, 3)
    assert events[-2]["finished"] is True


def test_client_in_step_with_engine(engine):
    async def scenario(stream, request):
        events = []
        for _ in range(3):
            engine.step()
            events.append(await _read(stream))
        return events + await _drain(stream)

    _assert_complete(_run(scenario, max_tokens=3), 3)


@pytest.mark.parametrize("finish_before_read", [True, False])
def test_finish_racing_with_snapshot(engine, monkeypatch, finish_before_read):
    """The engine thread may append and finish between any two reads."""
    async def scenario(stream, request):
        engine.step(2)
        sequence = engine.sequence
        real_is_finished = sequence.is_finished
        calls = 0

        def is_finished():
            nonlocal calls
            calls += 1
            racing = calls == 2  # the read that goes with the token snapshot
            if racing and finish_before_read:
                engine.step(2)
            result = real_is_finished()
            if racing and not finish_before_read:
                engine.step(2)
            return result

        monkeypatch.setattr(sequence, "is_finished", is_finished)
        return await _drain(stream)

    _assert_complete(_run(scenario, max_tokens=4), 4)


def test_disconnect_stops_the_stream(engine):
    async def scenario(stream, request):
        engine.step()
        await _read(stream)
        request.disconnected = True
        return await _drain(stream)

    events = _run(scenario, max_tokens=4)
    assert events == [{"error": "client_disconnected", "finished": True}]
    assert engine.sequence.abandon_requested
    assert server_module.sequence_events == {}


def test_timeout_stops_the_stream(engine):
    async def scenario(stream, request):
        engine.step()
        await _read(stream)
        engine.sequence.deadline = time.monotonic() - 1
        engine.step()
        return await _drain(stream)

    events = _run(scenario, max_tokens=4)
    assert events == [{"error": "timeout", "finished": True}]
    assert engine.sequence.abandon_requested
    assert server_module.sequence_events == {}


def test_closing_the_stream_releases_the_sequence(engine):
    async def scenario(stream, request):
        engine.step()
        await _read(stream)
        await stream.aclose()

    _run(scenario, max_tokens=4)
    assert engine.sequence.abandon_requested
    assert server_module.sequence_events == {}



def test_closing_an_unread_stream_releases_the_sequence(engine):
    async def scenario(stream, request):
        assert list(server_module.sequence_events) == [engine.sequence.seq_id]
        server_module.step_event.clear()
        await stream.aclose()
        assert server_module.step_event.is_set()

    _run(scenario, max_tokens=4)
    assert engine.sequence.abandon_requested
    assert server_module.sequence_events == {}


@pytest.mark.parametrize("fails_on", ["http.response.start", "http.response.body"])
def test_client_gone_while_the_response_is_sent(engine, fails_on):
    """The body iterator may be dropped unread; the sequence must still be freed."""
    async def main():
        server_module.step_event = asyncio.Event()
        response = await create_completion(CompletionRequest(prompt="Hi", max_tokens=4), _FakeRequest())
        engine.step()

        async def receive():
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == fails_on:
                await asyncio.sleep(3600)

        await response({"type": "http", "asgi": {}}, receive, send)
        assert engine.sequence.abandon_requested
        assert server_module.sequence_events == {}

    try:
        asyncio.run(asyncio.wait_for(main(), timeout=10))
    finally:
        server_module.step_event = None
