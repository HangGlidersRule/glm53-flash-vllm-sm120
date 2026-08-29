#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_IMAGE_ID="sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
BASE_IMAGE_TAG="glm53-official-fp8-performance:cumem-context-preserving"
IMAGE_TAG="${IMAGE_TAG:-glm53-official-fp8-performance:uniform-decode-prefill-guard}"
docker_cmd=(docker)

[[ "$("${docker_cmd[@]}" image inspect "${BASE_IMAGE_TAG}" --format '{{.Id}}')" == \
  "${BASE_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${BASE_IMAGE_TAG}" \
  --format '{{.Architecture}}')" == amd64 ]]

"${docker_cmd[@]}" build \
  --pull=false \
  --network=none \
  --build-arg "BASE_IMAGE=${BASE_IMAGE_TAG}" \
  --build-arg "BASE_IMAGE_ID=${BASE_IMAGE_ID}" \
  --tag "${IMAGE_TAG}" \
  --file "${SCRIPT_DIR}/Dockerfile" \
  "${SCRIPT_DIR}"

[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "org.opencontainers.image.base.digest"}}')" == \
  "${BASE_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.fused-dcp-metadata"}}')" == \
  "preserved-from-stable-base" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.gdn-cudagraph-support"}}')" == \
  "UNIFORM_BATCH" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.effective-cudagraph-mode"}}')" == \
  "FULL_DECODE_ONLY" ]]

"${docker_cmd[@]}" run --rm --network=none --platform linux/amd64 \
  --entrypoint /usr/local/bin/verify-glm53-uniform-decode-guard \
  "${IMAGE_TAG}"

"${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format 'Image ID: {{.Id}} Base: {{index .Config.Labels "org.opencontainers.image.base.digest"}}'
