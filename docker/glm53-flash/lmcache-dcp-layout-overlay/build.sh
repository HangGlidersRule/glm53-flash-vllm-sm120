#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE_C_IMAGE_ID="sha256:2e31c46eee70e161723fb0f75cc0ec75ee9c395c2b56c30a929fa8fd236f564b"
PHASE_C_IMAGE_TAG="glm53-official-fp8-performance:pooled-selector-graph"
PHASE_B_IMAGE_ID="sha256:47f2a56428bdbe8bbd458e3fe4f2c29b0eb1dd2b5e6684c4f70131621c938fc7"
ROOTFS_BASE_IMAGE_ID="sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
ROOTFS_BASE_IMAGE_TAG="glm53-official-fp8-performance:cumem-context-preserving"
IMAGE_TAG="${IMAGE_TAG:-glm53-official-fp8-performance:lmcache-dcp-layout-c5}"
docker_cmd=(docker)

actual_phase_c="$("${docker_cmd[@]}" image inspect "${PHASE_C_IMAGE_TAG}" \
  --format '{{.Id}}')"
[[ "${actual_phase_c}" == "${PHASE_C_IMAGE_ID}" ]] || {
  echo "actual Phase C source image mismatch: ${actual_phase_c}" >&2
  exit 1
}
[[ "$("${docker_cmd[@]}" image inspect "${ROOTFS_BASE_IMAGE_TAG}" \
  --format '{{.Id}}')" == "${ROOTFS_BASE_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${ROOTFS_BASE_IMAGE_TAG}" \
  --format '{{.Architecture}}')" == amd64 ]]
rootfs_base_layers="$("${docker_cmd[@]}" image inspect "${ROOTFS_BASE_IMAGE_TAG}" \
  --format '{{len .RootFS.Layers}}')"
(( rootfs_base_layers <= 126 )) || {
  echo "consolidation base has too many layers: ${rootfs_base_layers}" >&2
  exit 1
}

"${docker_cmd[@]}" build \
  --pull=false \
  --network=none \
  --build-arg "ROOTFS_BASE_IMAGE=${ROOTFS_BASE_IMAGE_TAG}" \
  --build-arg "ROOTFS_BASE_IMAGE_ID=${ROOTFS_BASE_IMAGE_ID}" \
  --build-arg "PHASE_B_IMAGE_ID=${PHASE_B_IMAGE_ID}" \
  --build-arg "PHASE_C_IMAGE_ID=${PHASE_C_IMAGE_ID}" \
  --tag "${IMAGE_TAG}" \
  --file "${SCRIPT_DIR}/Dockerfile" \
  "${SCRIPT_DIR}/.."

[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "org.opencontainers.image.base.digest"}}')" == \
  "${ROOTFS_BASE_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase-c-source.digest"}}')" == \
  "${PHASE_C_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase"}}')" == "C.5" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.gdn-cudagraph-support"}}')" == \
  "UNIFORM_BATCH" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.mixed-full-qualified"}}')" == \
  "false" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.lmcache-dcp-layout.scheduler-block"}}')" == \
  "9216" ]]
image_layers="$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{len .RootFS.Layers}}')"
(( image_layers <= 127 )) || {
  echo "Phase C.5 image has too many layers: ${image_layers}" >&2
  exit 1
}

"${docker_cmd[@]}" run --rm --network=none --platform linux/amd64 \
  --entrypoint /usr/local/bin/verify-glm53-pooled-selector-graph \
  "${IMAGE_TAG}"
"${docker_cmd[@]}" run --rm --network=none --platform linux/amd64 \
  --entrypoint /usr/local/bin/verify-glm53-lmcache-dcp-layout \
  "${IMAGE_TAG}"
"${docker_cmd[@]}" image inspect "${IMAGE_TAG}" |
  python "${SCRIPT_DIR}/verify_no_secrets.py"

"${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format 'Image ID: {{.Id}} Rootfs base: {{index .Config.Labels "org.opencontainers.image.base.digest"}} Phase C source: {{index .Config.Labels "io.github.devinkuhn.glm53.phase-c-source.digest"}} Layers: {{len .RootFS.Layers}}'
