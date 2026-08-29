#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_IMAGE_ID="sha256:3cb5acb17d33c661f70876fad1159637797f28305f109ea4b5088894116cd86b"
BASE_IMAGE_TAG="glm53-flash-b12x-owned:65ee126-cutlass462-fp8-ignore"
IMAGE_TAG="${IMAGE_TAG:-glm53-flash-b12x-mtp5:65ee126-routing-fix}"

[[ "$(docker image inspect "${BASE_IMAGE_TAG}" --format '{{.Id}}')" == "${BASE_IMAGE_ID}" ]]

docker build \
  --network=none \
  --build-arg "BASE_IMAGE=${BASE_IMAGE_TAG}" \
  --build-arg "BASE_IMAGE_ID=${BASE_IMAGE_ID}" \
  --tag "${IMAGE_TAG}" \
  --file "${SCRIPT_DIR}/Dockerfile" \
  "${SCRIPT_DIR}"

[[ "$(docker image inspect "${BASE_IMAGE_TAG}" --format '{{.Id}}')" == "${BASE_IMAGE_ID}" ]]
[[ "$(docker image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "org.opencontainers.image.base.digest"}}')" == \
  "${BASE_IMAGE_ID}" ]]

docker run --rm --network=none \
  --entrypoint /usr/local/bin/verify-glm53-mtp-b12x \
  "${IMAGE_TAG}"

docker image inspect "${IMAGE_TAG}" \
  --format 'Image ID: {{.Id}} Base: {{index .Config.Labels "org.opencontainers.image.base.digest"}}'
