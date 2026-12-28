#!/usr/bin/env bash
# Break one thing in a running installation, and watch the dashboard while it recovers.
#   bash tools/chaos.sh kill-pod|slow-engine|out-of-memory [namespace]
# Run tools/load.py at the same time. Uses the current kubectl context.
set -euo pipefail
action="${1:-}"
namespace="${2:-default}"
k() { kubectl -n "$namespace" "$@"; }

engine_pod() {
  k get pods -l app=llm-engine --field-selector=status.phase=Running -o name | head -n 1
}

case "$action" in kill-pod|slow-engine|out-of-memory) ;; *) sed -n '2,4p' "$0"; exit 2 ;; esac
pod="$(engine_pod)"
[ -n "$pod" ] || { echo "no running engine pod in namespace $namespace" >&2; exit 1; }
echo "context: $(kubectl config current-context), target: $pod"

case "$action" in
  kill-pod)
    # No grace period, like a crashed node: its streams are cut.
    k delete "$pod" --grace-period=0 --force
    ;;
  slow-engine)
    # Four busy loops share the pod's CPU limit with the engine for a minute.
    k exec "$pod" -- sh -c 'for _ in 1 2 3 4; do timeout 60 python -c "while True: pass" & done; wait' || true
    ;;
  out-of-memory)
    # Grow until the pod's memory limit is hit and the kernel kills the container.
    k exec "$pod" -- python -c '
hog = []
while True:
    hog.append(bytearray(b"x") * (16 << 20))' || true
    k get "$pod" -o jsonpath='{.status.containerStatuses[0].restartCount} restarts, last state: {.status.containerStatuses[0].lastState}{"\n"}'
    ;;
esac
