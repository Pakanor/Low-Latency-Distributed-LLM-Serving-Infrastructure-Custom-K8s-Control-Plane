"""The few Kubernetes API calls the control plane needs, over plain httpx."""
import os
import ssl
from pathlib import Path
from typing import Optional

import httpx

SERVICE_ACCOUNT = Path("/var/run/secrets/kubernetes.io/serviceaccount")


class _TokenAuth(httpx.Auth):
    def auth_flow(self, request):
        # Kubernetes rotates the token, so read it for every request.
        token = (SERVICE_ACCOUNT / "token").read_text().strip()
        request.headers["Authorization"] = f"Bearer {token}"
        yield request


def in_cluster_client() -> httpx.AsyncClient:
    host = os.environ["KUBERNETES_SERVICE_HOST"]
    if ":" in host:
        host = f"[{host}]"
    return httpx.AsyncClient(
        base_url=f"https://{host}:{os.environ['KUBERNETES_SERVICE_PORT']}",
        verify=ssl.create_default_context(cafile=str(SERVICE_ACCOUNT / "ca.crt")),
        auth=_TokenAuth(),
        timeout=5.0,
        trust_env=False,
    )


def in_cluster_namespace() -> str:
    return (SERVICE_ACCOUNT / "namespace").read_text().strip()


class KubeApi:
    def __init__(self, client: httpx.AsyncClient, namespace: str) -> None:
        self._client = client
        self._namespace = namespace

    async def ready_urls(self, service: str) -> list[str]:
        """Base URLs of the service's ready pods."""
        response = await self._client.get(
            f"/apis/discovery.k8s.io/v1/namespaces/{self._namespace}/endpointslices",
            params={"labelSelector": f"kubernetes.io/service-name={service}"},
        )
        response.raise_for_status()
        urls = set()
        for item in response.json().get("items") or []:
            ports = item.get("ports") or []
            if not ports or item.get("addressType") == "FQDN":
                continue
            for endpoint in item.get("endpoints") or []:
                # The API defines a missing "ready" as ready.
                if (endpoint.get("conditions") or {}).get("ready") is False:
                    continue
                # The addresses of one endpoint are interchangeable.
                address = endpoint["addresses"][0]
                host = f"[{address}]" if ":" in address else address
                urls.add(f"http://{host}:{ports[0]['port']}")
        return sorted(urls)

    def _scale_path(self, deployment: str) -> str:
        return f"/apis/apps/v1/namespaces/{self._namespace}/deployments/{deployment}/scale"

    async def get_replicas(self, deployment: str) -> int:
        response = await self._client.get(self._scale_path(deployment))
        response.raise_for_status()
        # The API server leaves out zero values.
        return response.json()["spec"].get("replicas", 0)

    async def set_replicas(self, deployment: str, replicas: int) -> None:
        response = await self._client.patch(
            self._scale_path(deployment),
            json={"spec": {"replicas": replicas}},
            headers={"Content-Type": "application/merge-patch+json"},
        )
        response.raise_for_status()


def from_cluster(namespace: Optional[str] = None) -> KubeApi:
    return KubeApi(in_cluster_client(), namespace or in_cluster_namespace())
