"""KV-aware router in front of the engine replicas."""
import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Optional

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from controlplane import kube, metrics
from controlplane.routing import AffinityIndex, Replica, choose, chunk_chain

logger = logging.getLogger(__name__)

Discover = Callable[[], Awaitable[list[str]]]

MAX_BODY_BYTES = 1024 * 1024
HOP_BY_HOP = {
    b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization",
    b"te", b"trailer", b"transfer-encoding", b"upgrade",
}


@dataclass(frozen=True)
class RouterConfig:
    poll_seconds: float = 1.0
    # Older metrics count as missing.
    stale_seconds: float = 5.0
    # Requests one engine runs at once (its max_batch_size).
    capacity: int = 8
    # Longest silence from an engine; above its own REQUEST_TIMEOUT_SECONDS.
    read_timeout: float = 330.0

    @classmethod
    def from_env(cls) -> "RouterConfig":
        return cls(
            poll_seconds=float(os.getenv("POLL_SECONDS", cls.poll_seconds)),
            stale_seconds=float(os.getenv("METRICS_STALE_SECONDS", cls.stale_seconds)),
            capacity=int(os.getenv("REPLICA_CAPACITY", cls.capacity)),
            read_timeout=float(os.getenv("READ_TIMEOUT_SECONDS", cls.read_timeout)),
        )


@dataclass
class Router:
    config: RouterConfig
    discover: Discover
    client: httpx.AsyncClient
    replicas: dict[str, Replica] = field(default_factory=dict)
    affinity: AffinityIndex = field(default_factory=AffinityIndex)
    affinity_hits: int = 0
    retries: int = 0
    disconnects: int = 0
    no_replica: int = 0
    broken_streams: int = 0

    def ready(self) -> list[Replica]:
        return [replica for replica in self.replicas.values() if replica.ready]

    async def refresh_replicas(self) -> None:
        """Follow the ready pods. If discovery fails, the last known list stays."""
        urls = set(await self.discover())
        for url in urls:
            self.replicas.setdefault(url, Replica(url)).ready = True
        for url in self.replicas.keys() - urls:
            replica = self.replicas[url]
            replica.ready = False
            # Kept while streams run, so that a brief unready spell loses no counts.
            if replica.in_flight == 0:
                del self.replicas[url]
                self.affinity.forget(url)

    async def refresh_metrics(self) -> None:
        await asyncio.gather(*(self._refresh_one(replica) for replica in self.ready()))

    async def _refresh_one(self, replica: Replica) -> None:
        fresh = await metrics.fetch(self.client, replica.url)
        now = time.monotonic()
        if fresh is not None:
            replica.metrics, replica.metrics_time = fresh, now
        elif now - replica.metrics_time > self.config.stale_seconds:
            replica.metrics = None

    async def __call__(self, scope, receive, send) -> None:
        """Proxy one request, and drop the upstream call if the client leaves."""
        request = Request(scope, receive)
        try:
            body = await _read_body(request)
        except ClientDisconnect:
            return
        if body is None:
            await _error(413, "Request body too large")(scope, receive, send)
            return

        work = asyncio.create_task(self._forward(request, body, send))
        gone = asyncio.create_task(_disconnected(receive))
        try:
            await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
            if not work.done():
                self.disconnects += 1
        finally:
            # Cancelling the work closes the upstream connection.
            work.cancel()
            gone.cancel()
            await asyncio.gather(work, gone, return_exceptions=True)
        if not work.cancelled():
            work.result()

    async def _forward(self, request: Request, body: bytes, send) -> None:
        chain = chunk_chain(_prompt(body))
        tried: set[str] = set()
        failure: Optional[Response] = None
        while True:
            candidates = [r for r in self.ready() if r.url not in tried]
            replica = choose(candidates, self.affinity, chain, self.config.capacity)
            if replica is None:
                break
            if tried:
                self.retries += 1
            tried.add(replica.url)
            hit = (
                self.affinity.cached_share(replica.url, chain) > 0
                and not replica.overloaded(self.config.capacity)
            )
            replica.in_flight += 1
            replica.requests += 1
            upstream = None
            try:
                try:
                    upstream = await self.client.send(
                        self._upstream_request(request, replica, body), stream=True
                    )
                    if upstream.status_code == 503:
                        content = await upstream.aread()
                        failure = Response(content, 503, media_type=upstream.headers.get("content-type"))
                        continue
                except httpx.ReadTimeout:
                    # The engine may still be working on it: do not run it twice.
                    failure = _error(504, "Engine did not answer in time")
                    break
                except httpx.TransportError as exc:
                    logger.warning("%s failed: %r", replica.url, exc)
                    replica.metrics = None
                    failure = failure or _error(502, "Engine connection failed")
                    continue
                if upstream.status_code < 400:
                    self.affinity.record(replica.url, chain)
                    self.affinity_hits += hit
                try:
                    await _relay(upstream, send)
                except httpx.TransportError:
                    self.broken_streams += 1
                    raise
            finally:
                replica.in_flight -= 1
                if upstream is not None:
                    await upstream.aclose()
            await send({"type": "http.response.body", "body": b"", "more_body": False})
            return

        if failure is None:
            self.no_replica += 1
            failure = _error(503, "No engine replica is ready")
        await failure(request.scope, request.receive, send)

    def _upstream_request(self, request: Request, replica: Replica, body: bytes) -> httpx.Request:
        skip = HOP_BY_HOP | {b"host", b"content-length"}
        headers = [(k, v) for k, v in request.headers.raw if k.lower() not in skip]
        return self.client.build_request(
            "POST", replica.url + request.url.path, content=body, headers=headers
        )

    def render_metrics(self) -> str:
        replicas = self.replicas.values()
        families = [
            ("router_ready_replicas", "gauge", "Engine replicas that get requests.", len(self.ready())),
            ("router_affinity_hits_total", "counter", "Requests sent to a replica that knew their start.", self.affinity_hits),
            ("router_retries_total", "counter", "Requests tried on another replica.", self.retries),
            ("router_client_disconnects_total", "counter", "Clients that left early.", self.disconnects),
            ("router_no_replica_total", "counter", "Requests refused because no replica was ready.", self.no_replica),
            ("router_broken_streams_total", "counter", "Answers cut off because the engine went away.", self.broken_streams),
            ("router_requests_total", "counter", "Requests sent to a replica.", {r.url: r.requests for r in replicas}),
            ("router_in_flight", "gauge", "Requests running on a replica.", {r.url: r.in_flight for r in replicas}),
        ]
        lines = []
        for name, kind, description, value in families:
            lines += [f"# HELP {name} {description}", f"# TYPE {name} {kind}"]
            if isinstance(value, dict):
                lines += [f'{name}{{replica="{url}"}} {count}' for url, count in value.items()]
            else:
                lines.append(f"{name} {value}")
        return "\n".join(lines) + "\n"


def _error(status: int, detail: str) -> Response:
    return JSONResponse({"detail": detail}, status)


async def _read_body(request: Request) -> Optional[bytes]:
    """The request body, or None if it is too large."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            return None
    return bytes(body)


def _prompt(body: bytes) -> str:
    """The prompt, or "" for a bad request, which the engine rejects itself."""
    try:
        prompt = json.loads(body)["prompt"]
    except (ValueError, KeyError, TypeError, RecursionError):
        return ""
    return prompt if isinstance(prompt, str) else ""


async def _disconnected(receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


async def _relay(upstream: httpx.Response, send) -> None:
    """Pass the response on as it arrives.

    If the engine dies half way, the exception makes the server cut the client's
    connection, so a truncated answer never looks complete.
    """
    headers = [(k.lower(), v) for k, v in upstream.headers.raw if k.lower() not in HOP_BY_HOP]
    await send({"type": "http.response.start", "status": upstream.status_code, "headers": headers})
    async for chunk in upstream.aiter_raw():
        await send({"type": "http.response.body", "body": chunk, "more_body": True})


async def _every(seconds: float, action: Callable[[], Awaitable[None]]) -> None:
    while True:
        await asyncio.sleep(seconds)
        await _attempt(action)


async def _attempt(action: Callable[[], Awaitable[None]]) -> None:
    try:
        await action()
    except Exception as exc:
        logger.warning("%s failed: %r", action.__name__, exc)


def discovery_from_env() -> Discover:
    """ENGINE_URLS is a fixed list for local use; otherwise ask Kubernetes."""
    urls = [url.strip().rstrip("/") for url in os.getenv("ENGINE_URLS", "").split(",") if url.strip()]
    if urls:
        async def static() -> list[str]:
            return urls
        return static
    api = kube.from_cluster()
    service = os.getenv("ENGINE_SERVICE", "llm-engine-service")
    return lambda: api.ready_urls(service)


def create_app(config: Optional[RouterConfig] = None, discover: Optional[Discover] = None) -> FastAPI:
    config = config or RouterConfig.from_env()
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(10.0, connect=2.0, read=config.read_timeout, pool=None),
        # No connection reuse: an idle connection closed by the engine would
        # look like a failed replica.
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=0),
        trust_env=False,
    )
    router = Router(config, discover or discovery_from_env(), client)

    @asynccontextmanager
    async def lifespan(_):
        await _attempt(router.refresh_replicas)
        await _attempt(router.refresh_metrics)
        # Separate loops: a slow API server must not hold back the metrics.
        loops = [
            asyncio.create_task(_every(config.poll_seconds, action))
            for action in (router.refresh_replicas, router.refresh_metrics)
        ]
        yield
        for loop in loops:
            loop.cancel()
        await asyncio.gather(*loops, return_exceptions=True)
        await client.aclose()

    app = FastAPI(title="LLM router", lifespan=lifespan)
    app.state.router = router

    # Healthy without replicas too: clients then get a clear 503 from the router.
    @app.get("/health")
    async def health():
        return {"status": "ok", "ready_replicas": len(router.ready())}

    @app.get("/metrics")
    async def router_metrics():
        return PlainTextResponse(router.render_metrics(), media_type="text/plain; version=0.0.4")

    @app.get("/", include_in_schema=False)
    async def chat():
        return FileResponse(Path(__file__).with_name("chat.html"))

    # Plain ASGI routes: the router controls streaming and disconnects itself.
    for path in ("/v1/completions", "/generate"):
        app.router.routes.append(Route(path, router, methods=["POST"]))
    return app
