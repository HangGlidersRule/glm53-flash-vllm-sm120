#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_IMAGE_ID="sha256:7d5efdc4af6ceaa61deeaa529963718da099837ca4e04742fb09f5fe78129251"
IMAGE_TAG="${IMAGE_TAG:-glm53-official-fp8-performance:cumem-context-preserving}"
BROKER_VOLUME="glm53-cumem-proof-$$"
EXPORTER_CONTAINER="${BROKER_VOLUME}-exporter"
BASE_IMAGE_REF="glm53-cumem-build-base:$$"

cleanup() {
  docker rm -f "${EXPORTER_CONTAINER}" >/dev/null 2>&1 || true
  docker volume rm "${BROKER_VOLUME}" >/dev/null 2>&1 || true
  docker image rm "${BASE_IMAGE_REF}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

[[ "$(uname -m)" == x86_64 ]]
[[ "$(docker image inspect "${BASE_IMAGE_ID}" --format '{{.Id}}')" == "${BASE_IMAGE_ID}" ]]
[[ "$(docker image inspect "${BASE_IMAGE_ID}" --format '{{.Architecture}}')" == amd64 ]]
docker image tag "${BASE_IMAGE_ID}" "${BASE_IMAGE_REF}"

DOCKER_BUILDKIT=1 docker build \
  --pull=false \
  --build-arg "BASE_IMAGE=${BASE_IMAGE_REF}" \
  --build-arg "BASE_IMAGE_ID=${BASE_IMAGE_ID}" \
  --tag "${IMAGE_TAG}" \
  --file "${SCRIPT_DIR}/Dockerfile.cumem-ipc" \
  "${SCRIPT_DIR}"

[[ "$(docker image inspect "${IMAGE_TAG}" --format '{{.Architecture}}')" == amd64 ]]
[[ "$(docker image inspect "${IMAGE_TAG}" --format \
  '{{index .Config.Labels "io.github.devinkuhn.glm53.cumem-ipc.base-image-id"}}')" == \
  "${BASE_IMAGE_ID}" ]]

docker run --rm --network=none --platform linux/amd64 \
  --env CUDA_VISIBLE_DEVICES= \
  --env NVIDIA_VISIBLE_DEVICES=void \
  --entrypoint /usr/local/bin/verify-glm53-cumem-ipc \
  "${IMAGE_TAG}" --build-check

docker volume create "${BROKER_VOLUME}" >/dev/null
docker run --rm --name "${EXPORTER_CONTAINER}" --network=none --platform linux/amd64 \
  --env LMCACHE_CUMEM_BROKER_DIR=/run/lmcache-cumem \
  --volume "${BROKER_VOLUME}:/run/lmcache-cumem" \
  --entrypoint /usr/local/bin/verify-glm53-cumem-ipc \
  "${IMAGE_TAG}" --cross-container-broker-exporter &
exporter_run_pid=$!
docker run --rm --network=none --platform linux/amd64 \
  --env LMCACHE_CUMEM_BROKER_DIR=/run/lmcache-cumem \
  --volume "${BROKER_VOLUME}:/run/lmcache-cumem" \
  --entrypoint /usr/local/bin/verify-glm53-cumem-ipc \
  "${IMAGE_TAG}" --cross-container-broker-importer
wait "${exporter_run_pid}"

docker run --rm --network=none --platform linux/amd64 \
  --gpus all --ipc=host --ulimit memlock=-1 \
  --env LMCACHE_CUMEM_BROKER_DIR=/run/lmcache-cumem \
  --volume "${BROKER_VOLUME}:/run/lmcache-cumem" \
  --entrypoint /usr/local/bin/verify-glm53-cumem-ipc \
  "${IMAGE_TAG}" --native-four-gpu

docker image inspect "${IMAGE_TAG}" \
  --format 'Image ID: {{.Id}} Architecture: {{.Architecture}}'
