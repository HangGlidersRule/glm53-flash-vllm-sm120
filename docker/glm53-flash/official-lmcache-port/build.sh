#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_IMAGE_ID="sha256:1e131a3c0f3347ca24286cd24a3a14f8117faed63bebec3c3fe50af682841c91"
BASE_IMAGE_TAG="glm53-official-fp8-performance:official-lmcache-0.5.4"
DONOR_IMAGE_ID="sha256:75870ba0b54f80886bd8f9eb3db6497875a82c0a511a83f81382ce9a82af7de8"
DONOR_IMAGE_TAG="vllm/vllm-openai:glm53-flash"
IMAGE_TAG="${IMAGE_TAG:-glm53-official-fp8-performance:official-lmcache-connector-view}"

[[ "$(uname -m)" == x86_64 ]]
[[ "$(docker image inspect "${BASE_IMAGE_TAG}" --format '{{.Id}}')" == "${BASE_IMAGE_ID}" ]]
[[ "$(docker image inspect "${BASE_IMAGE_TAG}" --format '{{.Architecture}}')" == amd64 ]]
[[ "$(docker image inspect "${DONOR_IMAGE_TAG}" --format '{{.Id}}')" == "${DONOR_IMAGE_ID}" ]]
[[ "$(docker image inspect "${DONOR_IMAGE_TAG}" --format '{{.Architecture}}')" == amd64 ]]

docker build \
  --pull=false \
  --build-arg "BASE_IMAGE=${BASE_IMAGE_TAG}" \
  --build-arg "DONOR_IMAGE=${DONOR_IMAGE_TAG}" \
  --tag "${IMAGE_TAG}" \
  --file "${SCRIPT_DIR}/Dockerfile" \
  "${SCRIPT_DIR}"

[[ "$(docker image inspect "${IMAGE_TAG}" --format '{{.Architecture}}')" == amd64 ]]
[[ "$(docker image inspect "${BASE_IMAGE_TAG}" --format '{{.Id}}')" == "${BASE_IMAGE_ID}" ]]
[[ "$(docker image inspect "${DONOR_IMAGE_TAG}" --format '{{.Id}}')" == "${DONOR_IMAGE_ID}" ]]
[[ "$(docker image inspect "${IMAGE_TAG}" --format \
  '{{index .Config.Labels "io.github.devinkuhn.glm53.cupy.version"}}')" == "14.0.1" ]]
[[ "$(docker image inspect "${IMAGE_TAG}" --format \
  '{{index .Config.Labels "io.github.devinkuhn.glm53.mamba-unified.source-sha256"}}')" == \
  "9f4810a898f2c704382d431f75b67edb3bbb333375c1d3d09c85cbcf2adc1c43" ]]
[[ "$(docker image inspect "${IMAGE_TAG}" --format \
  '{{index .Config.Labels "io.github.devinkuhn.glm53.mamba-unified.workspace-sha256"}}')" == \
  "72acc5ae3f61f7ecbebdb3a3a16b7c69c064d6fd7af23a1fcc3cf946bdaee952" ]]

docker run --rm --network=none --gpus all --platform linux/amd64 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --entrypoint /usr/local/bin/verify-glm53-official-lmcache-port \
  "${IMAGE_TAG}"

docker image inspect "${IMAGE_TAG}" \
  --format 'Image ID: {{.Id}} Architecture: {{.Architecture}}'
