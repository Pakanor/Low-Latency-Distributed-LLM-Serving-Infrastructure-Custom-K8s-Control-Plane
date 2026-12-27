"""Stream events that depend on several fixes working together."""

import asyncio
import json
from types import SimpleNamespace

import pytest

import app.api.server as server
from app.api.server import CompletionRequest, create_completion
from app.scheduler.sequence import Sequence

pytestmark = pytest.mark.engine


class ByteTokenizer:
    """One token per UTF-8 byte, like the byte fallback of a real BPE."""

    eos_token_id = None

    def encode(self, text, add_special_tokens=True):
        return list(text.encode())

    def decode(self, token_ids, skip_special_tokens=True):
        return bytes(token_ids).decode("utf-8", errors="replace")


class ConnectedRequest:
    async def is_disconnected(self):
        return False


def stream(monkeypatch, tokens, reason=None):
    """Stream a request whose engine produced `tokens` and then ended with `reason`."""

    def add_request(prompt_token_ids, max_tokens, **kwargs):
        seq = Sequence(seq_id=1, prompt_token_ids=prompt_token_ids, max_tokens=max_tokens)
        for token in tokens:
            seq.append_token(token)
        if reason is not None:
            seq.finish(reason)
        return seq

    engine = SimpleNamespace(add_request=add_request, scheduler=SimpleNamespace(is_full=lambda: False))
    monkeypatch.setattr(server, "engine", engine)
    monkeypatch.setattr(server, "tokenizer", ByteTokenizer())
    monkeypatch.setattr(server, "sequence_events", {})

    async def run():
        monkeypatch.setattr(server, "step_event", asyncio.Event())
        max_tokens = len(tokens) if reason is None else len(tokens) + 1
        response = await create_completion(
            CompletionRequest(prompt="x", max_tokens=max_tokens), ConnectedRequest()
        )
        return [json.loads(event) async for event in response.body_iterator]

    return asyncio.run(run())


@pytest.mark.parametrize("reason, error", [("error", "generation_failed"), ("timeout", "timeout")])
def test_no_token_is_marked_finished_before_a_failure(monkeypatch, reason, error):
    events = stream(monkeypatch, list(b"ab"), reason)
    assert [e.get("text") for e in events[:-1]] == ["a", "b"]
    assert not any(e["finished"] for e in events[:-1])
    assert events[-1] == {"error": error, "finished": True}


def test_last_token_is_marked_finished_on_success(monkeypatch):
    events = stream(monkeypatch, list(b"ab"))
    assert [e["finished"] for e in events] == [False, True, True]
    assert events[-1] == {"finished": True, "text": ""}


@pytest.mark.parametrize("text", ["zażółć gęślą jaźń", "ok 🙂 ok", "plain"])
def test_characters_split_across_tokens_stream_intact(monkeypatch, text):
    tokens = list(text.encode())
    events = stream(monkeypatch, tokens)
    assert "".join(e["text"] for e in events) == text
    assert [e["token_id"] for e in events[:-1]] == tokens
    assert not any("\ufffd" in e["text"] for e in events)


def test_incomplete_character_at_the_end_is_not_dropped(monkeypatch):
    events = stream(monkeypatch, list(b"a\xc5"))
    assert "".join(e["text"] for e in events) == "a\ufffd"
