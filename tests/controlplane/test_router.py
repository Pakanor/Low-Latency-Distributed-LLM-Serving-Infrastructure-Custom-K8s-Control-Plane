"""The router against fake engines, over real local sockets."""
import asyncio
import json
import socket
from contextlib import asynccontextmanager, nullcontext

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from controlplane.router import MAX_BODY_BYTES, RouterConfig, create_app
from controlplane.routing import CHUNK_CHARS

PROMPT = {"prompt": "p" * CHUNK_CHARS * 3}


class FakeEngine:
    def __init__(self, status=200, free=1.0, active=0, waiting=0):
        self.status = status
        self.metrics = f"kv_cache_free_pages_ratio {free}\nkv_cache_active_streams {active}\n"
        self.metrics += f"kv_cache_waiting_requests {waiting}\n"
        self.bodies = []
        self.release = asyncio.Event()
        self.disconnected = asyncio.Event()
        self.die = False
        self.url = ""
        self.app = FastAPI()
        self.app.get("/metrics")(self.get_metrics)
        self.app.post("/v1/completions")(self.completions)
        self.app.post("/generate")(self.generate)

    async def get_metrics(self):
        return PlainTextResponse(self.metrics)

    async def completions(self, request: Request):
        self.bodies.append(await request.json())
        if self.status != 200:
            return JSONResponse({"detail": "from engine"}, self.status)

        async def events():
            try:
                yield "data: one\n\n"
                await self.release.wait()
                if self.die:
                    raise RuntimeError("engine died")
                yield "data: two\n\n"
            except asyncio.CancelledError:
                self.disconnected.set()
                raise

        return StreamingResponse(events(), media_type="text/event-stream")

    async def generate(self, request: Request):
        self.bodies.append(await request.json())
        while not await request.is_disconnected():
            await asyncio.sleep(0.01)
        self.disconnected.set()


class Server(uvicorn.Server):
    # Overlapping servers would leave a stopped one's SIGTERM handler behind, and
    # sse-starlette would then end every stream of the tests that run later.
    def capture_signals(self):
        return nullcontext()


@asynccontextmanager
async def serve(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = Server(uvicorn.Config(app, log_level="critical", timeout_graceful_shutdown=1))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.005)
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        await task


def with_router(engines, scenario, dead=0, config=RouterConfig(poll_seconds=60)):
    """Run scenario(client, router) with a router in front of the engines."""

    async def run():
        async with asyncio.timeout(20):
            fakes = [make() for make in engines]
            stack = [serve(fake.app) for fake in fakes]
            for fake, context in zip(fakes, stack):
                fake.url = await context.__aenter__()
            # Bound but not listening: connections are refused.
            sockets = [socket.socket() for _ in range(dead)]
            for sock in sockets:
                sock.bind(("127.0.0.1", 0))
            urls = [fake.url for fake in fakes]
            urls += [f"http://127.0.0.1:{sock.getsockname()[1]}" for sock in sockets]

            async def discover():
                return urls

            app = create_app(config, discover)
            try:
                async with serve(app) as url, httpx.AsyncClient(base_url=url, timeout=5) as client:
                    await scenario(client, app.state.router, fakes)
            finally:
                for sock in sockets:
                    sock.close()
                for fake, context in zip(fakes, stack):
                    fake.release.set()
                    await context.__aexit__(None, None, None)

    asyncio.run(run())


async def finish(client, engine):
    engine.release.set()
    return await client.post("/v1/completions", json=PROMPT)


def test_stream_is_not_buffered():
    async def scenario(client, router, engines):
        async with client.stream("POST", "/v1/completions", json=PROMPT) as response:
            chunks = response.aiter_text()
            # The engine sends the second event only after the first arrived here.
            assert await anext(chunks) == "data: one\n\n"
            assert router.replicas[engines[0].url].in_flight == 1
            engines[0].release.set()
            assert await anext(chunks) == "data: two\n\n"
            assert response.headers["content-type"].startswith("text/event-stream")
        assert router.replicas[engines[0].url].in_flight == 0
        assert engines[0].bodies == [PROMPT]

    with_router([FakeEngine], scenario)


def test_disconnect_during_a_stream_reaches_the_engine():
    async def scenario(client, router, engines):
        async with client.stream("POST", "/v1/completions", json=PROMPT) as response:
            await anext(response.aiter_text())
        await engines[0].disconnected.wait()
        assert router.replicas[engines[0].url].in_flight == 0
        assert router.disconnects == 1

    with_router([FakeEngine], scenario)


def test_disconnect_before_the_answer_reaches_the_engine():
    async def scenario(client, router, engines):
        request = asyncio.create_task(client.post("/generate", json=PROMPT))
        while not engines[0].bodies:
            await asyncio.sleep(0.005)
        request.cancel()
        await engines[0].disconnected.wait()
        assert router.replicas[engines[0].url].in_flight == 0
        assert router.retries == 0

    with_router([FakeEngine], scenario)


def test_retries_another_replica_after_a_503():
    async def scenario(client, router, engines):
        full, good = engines
        response = await finish(client, good)
        assert response.status_code == 200
        assert len(full.bodies) == len(good.bodies) == 1
        assert router.retries == 1

    # The full engine looks better, so it is tried first.
    with_router([lambda: FakeEngine(status=503), lambda: FakeEngine(free=0.5)], scenario)


def test_retries_another_replica_after_a_refused_connection():
    async def scenario(client, router, engines):
        for replica in router.replicas.values():
            replica.metrics = None  # Otherwise the dead replica is never tried.
        router.replicas[engines[0].url].requests = 1
        response = await finish(client, engines[0])
        assert response.text == "data: one\n\ndata: two\n\n"
        assert router.retries == 1

    with_router([FakeEngine], scenario, dead=1)


def test_all_replicas_full_passes_the_engine_503_on():
    async def scenario(client, router, engines):
        response = await client.post("/v1/completions", json=PROMPT)
        assert response.status_code == 503
        assert response.json() == {"detail": "from engine"}
        assert [len(engine.bodies) for engine in engines] == [1, 1]

    with_router([lambda: FakeEngine(status=503)] * 2, scenario)


def test_other_errors_are_passed_through_without_a_retry():
    async def scenario(client, router, engines):
        response = await client.post("/v1/completions", json=PROMPT)
        assert response.status_code == 400
        assert response.json() == {"detail": "from engine"}
        assert sum(len(engine.bodies) for engine in engines) == 1
        assert router.retries == 0

    with_router([lambda: FakeEngine(status=400)] * 2, scenario)


def test_engine_death_mid_stream_is_visible_and_not_retried():
    async def scenario(client, router, engines):
        for engine in engines:
            engine.die = True
            engine.release.set()
        try:
            await client.post("/v1/completions", json=PROMPT)
        except httpx.RemoteProtocolError:
            pass
        else:
            raise AssertionError("a truncated answer looked complete")
        assert sum(len(engine.bodies) for engine in engines) == 1
        assert "router_broken_streams_total 1" in (await client.get("/metrics")).text

    with_router([FakeEngine] * 2, scenario)


def test_silent_engine_gives_504_without_a_retry():
    async def scenario(client, router, engines):
        response = await client.post("/generate", json=PROMPT)
        assert response.status_code == 504
        assert router.retries == 0

    with_router([FakeEngine], scenario, config=RouterConfig(poll_seconds=60, read_timeout=0.05))


def test_no_replicas():
    async def scenario(client, router, engines):
        assert (await client.post("/v1/completions", json=PROMPT)).status_code == 503
        assert (await client.get("/health")).json() == {"status": "ok", "ready_replicas": 0}
        assert "router_no_replica_total 1" in (await client.get("/metrics")).text

    with_router([], scenario)


def test_too_large_body_is_refused():
    async def scenario(client, router, engines):
        response = await client.post("/generate", content=b"x" * (MAX_BODY_BYTES + 1))
        assert response.status_code == 413

    with_router([FakeEngine], scenario)


def test_same_prefix_stays_on_one_replica_until_it_is_overloaded():
    async def scenario(client, router, engines):
        for engine in engines:
            engine.release.set()
        for _ in range(3):
            await client.post("/v1/completions", json=PROMPT)
        first, second = sorted(engines, key=lambda engine: -len(engine.bodies))
        assert (len(first.bodies), len(second.bodies)) == (3, 0)
        assert "router_affinity_hits_total 2" in (await client.get("/metrics")).text

        first.metrics = "kv_cache_free_pages_ratio 0.02\nkv_cache_active_streams 8\n"
        await router.refresh_metrics()
        await client.post("/v1/completions", json=PROMPT)
        assert (len(first.bodies), len(second.bodies)) == (3, 1)

    with_router([FakeEngine] * 2, scenario)


def test_background_polling_picks_up_new_metrics():
    async def scenario(client, router, engines):
        engines[0].metrics = "kv_cache_free_pages_ratio 0.25\n"
        while router.replicas[engines[0].url].metrics.free_ratio != 0.25:
            await asyncio.sleep(0.01)

    with_router([FakeEngine], scenario, config=RouterConfig(poll_seconds=0.02))


def test_replica_list_follows_discovery():
    async def scenario(client, router, engines):
        url = engines[0].url
        router.affinity.record(url, [1])
        busy = router.replicas[url]
        busy.in_flight = 1

        async def nothing():
            return []

        async def broken():
            raise httpx.ConnectError("API server is down")

        router.discover = broken
        try:
            await router.refresh_replicas()
        except httpx.ConnectError:
            pass
        assert router.ready() == [busy]

        router.discover = nothing
        await router.refresh_replicas()
        assert router.ready() == [] and router.replicas == {url: busy}
        busy.in_flight = 0
        await router.refresh_replicas()
        assert router.replicas == {}
        assert router.affinity.cached_share(url, [1]) == 0.0

    with_router([FakeEngine], scenario)


def test_body_is_forwarded_unchanged_even_if_it_is_not_valid():
    async def scenario(client, router, engines):
        response = await client.post("/generate", content=b"[1, 2]", headers={"content-type": "text/plain"})
        assert response.status_code == 422
        assert json.loads(response.content)["detail"] == [1, 2]

    class Strict(FakeEngine):
        async def generate(self, request: Request):
            assert request.headers["content-type"] == "text/plain"
            return JSONResponse({"detail": await request.json()}, 422)

    with_router([Strict], scenario)


def test_metrics_are_typed_and_labelled():
    async def scenario(client, router, engines):
        await finish(client, engines[0])
        response = await client.get("/metrics")
        lines = response.text.splitlines()
        assert response.headers["content-type"].startswith("text/plain; version=0.0.4")
        assert "# TYPE router_requests_total counter" in lines
        assert f'router_requests_total{{replica="{engines[0].url}"}} 1' in lines
        assert "router_broken_streams_total 0" in lines

    with_router([FakeEngine], scenario)


def test_chat_page():
    async def scenario(client, router, engines):
        response = await client.get("/")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert "v1/completions" in response.text

    with_router([], scenario)
