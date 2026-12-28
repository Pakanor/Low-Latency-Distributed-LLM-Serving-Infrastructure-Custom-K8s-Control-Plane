#!/usr/bin/env bash
# Check an installed chart from the outside: chat page, streams, metrics, dashboard.
#   bash tools/smoke_k8s.sh [namespace]      (uses the current kubectl context)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
namespace="${1:-default}"

trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
kubectl -n "$namespace" port-forward svc/llm-router 18080:8080 >/dev/null &
kubectl -n "$namespace" port-forward svc/llm-prometheus 19090:9090 >/dev/null &
kubectl -n "$namespace" port-forward svc/llm-grafana 13000:3000 >/dev/null &

# expect <name> <text that the answer must contain> <curl arguments>
# Tries for a minute: port-forward needs a moment and Prometheus a scrape or two.
expect() {
  local name="$1" text="$2" answer=""
  shift 2
  for _ in $(seq 30); do
    answer="$(curl -fsS --max-time 10 "$@" 2>&1)" || true
    if [[ "$answer" == *"$text"* ]]; then
      echo "ok: $name"
      return 0
    fi
    sleep 2
  done
  echo "failed: $name, last answer: ${answer:0:300}" >&2
  return 1
}

expect "chat page" "<title>llm-infra chat" http://127.0.0.1:18080/
"${PYTHON:-python}" tools/load.py http://127.0.0.1:18080 --clients 3 --seconds 20
echo "ok: streams"
expect "latency histograms in Prometheus" '"value"' http://127.0.0.1:19090/api/v1/query \
  --data-urlencode 'query=sum(llm_time_to_first_token_seconds_count) > 0'
expect "dashboard in Grafana" '"title":"LLM serving"' http://127.0.0.1:13000/api/dashboards/uid/llm-infra
