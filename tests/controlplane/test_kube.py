import asyncio
import json

import httpx
import pytest

from controlplane import kube
from controlplane.kube import KubeApi


def call(handler, action):
    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="https://kube") as client:
            return await action(KubeApi(client, "ns"))

    return asyncio.run(run())


def endpoint(address, **conditions):
    return {"addresses": [address], "conditions": conditions}


def test_ready_urls():
    def handler(request):
        assert request.url.path == "/apis/discovery.k8s.io/v1/namespaces/ns/endpointslices"
        assert request.url.params["labelSelector"] == "kubernetes.io/service-name=svc"
        port = [{"name": "http", "port": 8000}]
        return httpx.Response(200, json={"items": [
            {"addressType": "IPv4", "ports": port, "endpoints": [
                endpoint("10.0.0.2", ready=True),
                endpoint("10.0.0.1"),
                endpoint("10.0.0.3", ready=False),
                endpoint("10.0.0.4", ready=False, serving=True, terminating=True),
            ]},
            # The same pod may be in two slices for a moment.
            {"addressType": "IPv4", "ports": port, "endpoints": [endpoint("10.0.0.2", ready=True)]},
            {"addressType": "IPv6", "ports": port, "endpoints": [endpoint("fd00::1", ready=True)]},
            {"addressType": "IPv4", "ports": None, "endpoints": None},
        ]})

    urls = call(handler, lambda api: api.ready_urls("svc"))
    assert urls == ["http://10.0.0.1:8000", "http://10.0.0.2:8000", "http://[fd00::1]:8000"]


def test_scale_subresource():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"spec": {"replicas": 2}})

    async def action(api):
        await api.set_replicas("engine", 2)
        return await api.get_replicas("engine")

    assert call(handler, action) == 2
    patch, get = seen
    assert patch.method == "PATCH" and get.method == "GET"
    assert patch.url.path == get.url.path == "/apis/apps/v1/namespaces/ns/deployments/engine/scale"
    assert patch.headers["content-type"] == "application/merge-patch+json"
    assert json.loads(patch.content) == {"spec": {"replicas": 2}}


def test_zero_replicas_are_left_out_by_the_api():
    assert call(lambda _: httpx.Response(200, json={"spec": {}}), lambda api: api.get_replicas("e")) == 0


def test_api_errors_are_raised():
    with pytest.raises(httpx.HTTPStatusError):
        call(lambda _: httpx.Response(403), lambda api: api.ready_urls("svc"))


def test_token_is_read_again_for_every_request(tmp_path, monkeypatch):
    monkeypatch.setattr(kube, "SERVICE_ACCOUNT", tmp_path)
    tokens = []

    def handler(request):
        tokens.append(request.headers["authorization"])
        return httpx.Response(200)

    with httpx.Client(transport=httpx.MockTransport(handler), auth=kube._TokenAuth()) as client:
        for token in ("one\n", "two\n"):
            (tmp_path / "token").write_text(token)
            client.get("https://kube/")
    assert tokens == ["Bearer one", "Bearer two"]
