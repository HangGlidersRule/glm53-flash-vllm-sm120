#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_IMAGE_ID="sha256:5ad5ee36653fa4e8bd075f0cf523b1024bb42979f1abe38c4e6d09b1bf2721e9"
BASE_IMAGE_TAG="glm53-official-fp8-performance:official-lmcache-hybrid-engine-driven"
IMAGE_TAG="${IMAGE_TAG:-glm53-official-fp8-performance:official-lmcache-eviction-backpressure}"

[[ "$(uname -m)" == x86_64 ]]
[[ "$(docker image inspect "${BASE_IMAGE_TAG}" --format '{{.Id}}')" == "${BASE_IMAGE_ID}" ]]
[[ "$(docker image inspect "${BASE_IMAGE_TAG}" --format '{{.Architecture}}')" == amd64 ]]

DOCKER_BUILDKIT=0 docker build \
  --pull=false \
  --build-arg "BASE_IMAGE=${BASE_IMAGE_ID}" \
  --build-arg "BASE_IMAGE_ID=${BASE_IMAGE_ID}" \
  --tag "${IMAGE_TAG}" \
  --file "${SCRIPT_DIR}/Dockerfile.backpressure" \
  "${SCRIPT_DIR}"

[[ "$(docker image inspect "${IMAGE_TAG}" --format '{{.Architecture}}')" == amd64 ]]
[[ "$(docker image inspect "${IMAGE_TAG}" --format \
  '{{index .Config.Labels "io.github.devinkuhn.glm53.official-lmcache.backpressure-base-image-id"}}')" == \
  "${BASE_IMAGE_ID}" ]]

docker run --rm --network=none --platform linux/amd64 \
  --env CUDA_VISIBLE_DEVICES= \
  --env NVIDIA_VISIBLE_DEVICES=void \
  --entrypoint /usr/local/bin/verify-glm53-official-lmcache-port \
  "${IMAGE_TAG}" --backpressure-only

docker image inspect "${IMAGE_TAG}" \
  --format 'Image ID: {{.Id}} Architecture: {{.Architecture}}'
