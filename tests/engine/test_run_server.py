import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
import urllib.request
from pathlib import Path

import pytest

import run_server

pytestmark = pytest.mark.engine

ENV_NAMES = ["LLM_DEVICE", "LLM_KV_BUDGET_MIB", "LLM_MAX_MODEL_LEN", "LLM_NUM_THREADS", "LLM_SHUTDOWN_TIMEOUT"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _limits(argv):
    config = run_server.runtime_config(run_server.parse_args(argv))
    return config.budget_mib, config.max_model_len, config.num_threads


def test_limits_come_from_flags_then_env_then_defaults(monkeypatch):
    assert _limits([]) == (512, 2048, None)

    monkeypatch.setenv("LLM_KV_BUDGET_MIB", "64")
    monkeypatch.setenv("LLM_MAX_MODEL_LEN", "256")
    monkeypatch.setenv("LLM_NUM_THREADS", "1")
    assert _limits([]) == (64, 256, 1)
    assert _limits(["--budget-mib", "32", "--max-model-len", "128", "--num-threads", "2"]) == (32, 128, 2)


def test_invalid_env_limit_is_reported(monkeypatch, capsys):
    monkeypatch.setenv("LLM_KV_BUDGET_MIB", "lots")
    with pytest.raises(SystemExit):
        run_server.parse_args([])
    assert "--budget-mib" in capsys.readouterr().err


# A mock engine that takes 0.1 s per token, behind the real run_server.serve().
SLOW_SERVER = textwrap.dedent("""
    import sys, time
    import run_server
    from app.api import server
    from app.engine.llm_engine import LLMEngine
    from app.memory.manager import PagedKVCacheManager
    from app.model.client import MockModelClient
    from app.scheduler.scheduler import Scheduler

    class Tokenizer:
        def encode(self, text, add_special_tokens=True):
            return [ord(c) for c in text]
        def decode(self, token_ids, skip_special_tokens=True):
            return "x" * len(token_ids)

    class SlowClient(MockModelClient):
        def generate_step_tensor(self, *args, **kwargs):
            time.sleep(0.1)
            return super().generate_step_tensor(*args, **kwargs)

    manager = PagedKVCacheManager(
        total_blocks=64, block_size=4, num_heads=2, head_dim=8, device="cpu", num_layers=2)
    server.tokenizer = Tokenizer()
    server.model = object()
    server.set_engine(LLMEngine(
        kv_cache_manager=manager, scheduler=Scheduler(kv_cache_manager=manager),
        model_client=SlowClient(num_layers=2)))
    run_server.serve("127.0.0.1", int(sys.argv[1]), shutdown_timeout=int(sys.argv[2]))
""")


def _stream_across_sigterm(shutdown_timeout, max_tokens):
    """Send SIGTERM after the first token; return the events and the server's log."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, "-c", SLOW_SERVER, str(port), str(shutdown_timeout)],
        cwd=Path(run_server.__file__).parent,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        url = f"http://127.0.0.1:{port}"
        end = time.monotonic() + 60
        while True:
            try:
                urllib.request.urlopen(url + "/ready", timeout=5).close()
                break
            except OSError:
                assert process.poll() is None and time.monotonic() < end, "server did not start"
                time.sleep(0.1)
        request = urllib.request.Request(
            url + "/v1/completions",
            data=json.dumps({"prompt": "Hi", "max_tokens": max_tokens}).encode(),
            headers={"Content-Type": "application/json"},
        )
        events = []
        with urllib.request.urlopen(request, timeout=30) as response:
            try:
                for line in response:
                    if line.startswith(b"data:"):
                        events.append(json.loads(line[len(b"data:"):]))
                        if len(events) == 1:
                            process.send_signal(signal.SIGTERM)
            except OSError:
                pass  # the server cut the stream
        _, log = process.communicate(timeout=30)
        return events, log
    finally:
        process.kill()
        process.wait()


def test_sigterm_lets_a_running_stream_finish():
    events, _ = _stream_across_sigterm(shutdown_timeout=20, max_tokens=20)
    assert len([event for event in events if "token_id" in event]) == 20
    assert events[-1] == {"finished": True, "text": ""}


def test_sigterm_cuts_a_stream_that_outlasts_the_timeout():
    events, log = _stream_across_sigterm(shutdown_timeout=1, max_tokens=200)
    assert 0 < len(events) < 100
    assert not any(event["finished"] for event in events)
    assert "timeout graceful shutdown exceeded" in log


def test_chunk_and_prefix_cache_options(monkeypatch):
    config = run_server.runtime_config(run_server.parse_args([]))
    assert config.prefill_chunk_size == 64 and config.enable_prefix_cache
    config = run_server.runtime_config(
        run_server.parse_args(["--prefill-chunk-size", "0", "--no-prefix-cache"])
    )
    assert config.prefill_chunk_size is None and not config.enable_prefix_cache
    monkeypatch.setenv("LLM_PREFILL_CHUNK_SIZE", "32")
    monkeypatch.setenv("LLM_PREFIX_CACHE", "0")
    config = run_server.runtime_config(run_server.parse_args([]))
    assert config.prefill_chunk_size == 32 and not config.enable_prefix_cache
