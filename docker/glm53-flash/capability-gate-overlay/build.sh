#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE_C5_IMAGE_ID="sha256:882abf1800a68123b5a2e2c5165d9ef23af8ba58642246e86f07b5769f033aa7"
PHASE_D1_IMAGE_ID="sha256:3b1c21c43aef319006246331d28240bbe4d948f31cb6bc9d488af48a4516bc4f"
PHASE_D2_IMAGE_ID="sha256:c1b493f8e92a72ef03402dba83857891a8911359c15facf6b81bbf08321d1f3e"
PHASE_D3_IMAGE_ID="sha256:a555a8a5bfdcb3ecd6ce758fe6b3c12385d6ae33f77d8b30322f0a6e734ee4a1"
PHASE_D4_IMAGE_ID="sha256:52c119c315c4d130645b4da0fff969959258de27624202a701ee2cb01138d65c"
PHASE_D5_IMAGE_ID="sha256:1a0f2e8c3132e1309896ac5e918c4fe872bc0e6e4cf0c68359a646225e5df0b7"
PHASE_D6_IMAGE_ID="sha256:baf45181f4687bfbe4e9e0b1a3bbbe48706993f204534587f5e58f29c5f6cb43"
PHASE_D7_IMAGE_ID="sha256:aa76934b89cc336c4633296755b790a0276e2ee880d1ea93ff1126b1f5ddeb36"
PHASE_D8_IMAGE_ID="sha256:28c94a285bb8b97ba659f026a795d91b43b038907dd6c5b461485515412c9aa0"
PHASE_D9_IMAGE_ID="sha256:7edaa101d14a45f351ff79be73b8ce37120473c10755769d6db03d6c5ae1c11f"
PHASE_C_IMAGE_ID="sha256:2e31c46eee70e161723fb0f75cc0ec75ee9c395c2b56c30a929fa8fd236f564b"
PHASE_B_IMAGE_ID="sha256:47f2a56428bdbe8bbd458e3fe4f2c29b0eb1dd2b5e6684c4f70131621c938fc7"
ROOTFS_BASE_IMAGE_ID="sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
ROOTFS_BASE_IMAGE="${ROOTFS_BASE_IMAGE:-${ROOTFS_BASE_IMAGE_ID}}"
IMAGE_TAG="${IMAGE_TAG:-glm53-official-fp8-performance:lmcache-alignment-abi-d10}"
docker_cmd=(docker)

[[ "$("${docker_cmd[@]}" image inspect "${ROOTFS_BASE_IMAGE}" \
  --format '{{.Id}}')" == "${ROOTFS_BASE_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${ROOTFS_BASE_IMAGE}" \
  --format '{{.Architecture}}')" == amd64 ]]
rootfs_base_layers="$("${docker_cmd[@]}" image inspect "${ROOTFS_BASE_IMAGE}" \
  --format '{{len .RootFS.Layers}}')"
(( rootfs_base_layers <= 126 )) || {
  echo "consolidation base has too many layers: ${rootfs_base_layers}" >&2
  exit 1
}

"${docker_cmd[@]}" build \
  --pull=false \
  --network=none \
  --build-arg "ROOTFS_BASE_IMAGE=${ROOTFS_BASE_IMAGE}" \
  --build-arg "ROOTFS_BASE_IMAGE_ID=${ROOTFS_BASE_IMAGE_ID}" \
  --build-arg "PHASE_B_IMAGE_ID=${PHASE_B_IMAGE_ID}" \
  --build-arg "PHASE_C_IMAGE_ID=${PHASE_C_IMAGE_ID}" \
  --build-arg "PHASE_C5_IMAGE_ID=${PHASE_C5_IMAGE_ID}" \
  --build-arg "PHASE_D1_IMAGE_ID=${PHASE_D1_IMAGE_ID}" \
  --build-arg "PHASE_D2_IMAGE_ID=${PHASE_D2_IMAGE_ID}" \
  --build-arg "PHASE_D3_IMAGE_ID=${PHASE_D3_IMAGE_ID}" \
  --build-arg "PHASE_D4_IMAGE_ID=${PHASE_D4_IMAGE_ID}" \
  --build-arg "PHASE_D5_IMAGE_ID=${PHASE_D5_IMAGE_ID}" \
  --build-arg "PHASE_D6_IMAGE_ID=${PHASE_D6_IMAGE_ID}" \
  --build-arg "PHASE_D7_IMAGE_ID=${PHASE_D7_IMAGE_ID}" \
  --build-arg "PHASE_D8_IMAGE_ID=${PHASE_D8_IMAGE_ID}" \
  --build-arg "PHASE_D9_IMAGE_ID=${PHASE_D9_IMAGE_ID}" \
  --tag "${IMAGE_TAG}" \
  --file "${SCRIPT_DIR}/Dockerfile" \
  "${SCRIPT_DIR}/.."

[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "org.opencontainers.image.base.digest"}}')" == \
  "${ROOTFS_BASE_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase-c5-source.digest"}}')" == \
  "${PHASE_C5_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase-d1-source.digest"}}')" == \
  "${PHASE_D1_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase-d2-source.digest"}}')" == \
  "${PHASE_D2_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase-d3-source.digest"}}')" == \
  "${PHASE_D3_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase-d4-source.digest"}}')" == \
  "${PHASE_D4_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase-d5-source.digest"}}')" == \
  "${PHASE_D5_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase-d6-source.digest"}}')" == \
  "${PHASE_D6_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase-d7-source.digest"}}')" == \
  "${PHASE_D7_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase-d8-source.digest"}}')" == \
  "${PHASE_D8_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase-d9-source.digest"}}')" == \
  "${PHASE_D9_IMAGE_ID}" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.phase"}}')" == "D10" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.effective-cudagraph-mode"}}')" == \
  "FULL" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.diagnostic-speculator-eager-env"}}')" == \
  "GLM53_DIAGNOSTIC_SPECULATOR_EAGER=1" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.diagnostic-full-trace-env"}}')" == \
  "GLM53_DIAGNOSTIC_FULL_TRACE=1" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.diagnostic-speculator-mode"}}')" == \
  "NONE" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.gdn-cudagraph-support"}}')" == \
  "ALWAYS" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.mixed-full-qualified"}}')" == \
  "capability-gated" ]]
[[ "$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{index .Config.Labels "io.github.devinkuhn.glm53.kda-chunk-metadata"}}')" == \
  "precomputed" ]]
image_layers="$("${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format '{{len .RootFS.Layers}}')"
(( image_layers <= 127 )) || {
  echo "Phase D10 image has too many layers: ${image_layers}" >&2
  exit 1
}

"${docker_cmd[@]}" run --rm --network=none --platform linux/amd64 \
  --entrypoint /usr/local/bin/verify-glm53-capability-gate \
  "${IMAGE_TAG}"
"${docker_cmd[@]}" image inspect "${IMAGE_TAG}" |
  python "${SCRIPT_DIR}/../lmcache-dcp-layout-overlay/verify_no_secrets.py"

"${docker_cmd[@]}" image inspect "${IMAGE_TAG}" \
  --format 'Image ID: {{.Id}} Rootfs base: {{index .Config.Labels "org.opencontainers.image.base.digest"}} Phase C.5 source: {{index .Config.Labels "io.github.devinkuhn.glm53.phase-c5-source.digest"}} Phase D9 source: {{index .Config.Labels "io.github.devinkuhn.glm53.phase-d9-source.digest"}} Phase: {{index .Config.Labels "io.github.devinkuhn.glm53.phase"}} Layers: {{len .RootFS.Layers}}'
