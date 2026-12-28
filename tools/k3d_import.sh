#!/usr/bin/env bash
# Copy the local images into a k3d cluster and make sure that they arrived.
#   bash tools/k3d_import.sh <cluster>
set -euo pipefail
cluster="${1:?usage: k3d_import.sh <cluster>}"
images=(llm-engine:dev llm-controlplane:dev)

missing() {
  local present image
  present="$(docker exec "k3d-$cluster-server-0" ctr image ls -q)" || present=""
  for image in "${images[@]}"; do
    grep -qxF "docker.io/library/$image" <<<"$present" || echo "$image"
  done
}

# "k3d image import" exits with 0 even when the import failed.
for attempt in 1 2 3 4 5; do
  k3d image import -c "$cluster" "${images[@]}" || true
  left="$(missing)"
  if [ -z "$left" ]; then
    echo "all images are in the cluster"
    exit 0
  fi
  echo "attempt $attempt, still missing: ${left//$'\n'/ }" >&2
  sleep 5
done
exit 1
