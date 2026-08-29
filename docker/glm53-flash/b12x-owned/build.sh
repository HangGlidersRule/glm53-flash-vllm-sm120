#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIGEST="sha256:957c0efe3102b45e5b430625b64b3fe131c49013729af0c34f5c71e906d3cf77"
BASE_IMAGE="nvcr.io/nvidia/pytorch@${BASE_DIGEST}"
IMAGE_TAG="${IMAGE_TAG:-glm53-official-fp8-performance:479f2ee-b12x2fcf23a}"
MAX_JOBS="${MAX_JOBS:-32}"
NVCC_THREADS="${NVCC_THREADS:-4}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-/model}"

[[ "$(uname -m)" == x86_64 ]]
[[ -f "${CHECKPOINT_PATH}/config.json" ]]
[[ -f "${CHECKPOINT_PATH}/model.safetensors.index.json" ]]
base_id="$(docker image inspect "${BASE_IMAGE}" --format '{{.Id}}')"
[[ "$(docker image inspect "${BASE_IMAGE}" --format '{{.Architecture}}')" == amd64 ]]

docker build \
  --pull=false \
  --build-arg "MAX_JOBS=${MAX_JOBS}" \
  --build-arg "NVCC_THREADS=${NVCC_THREADS}" \
  --tag "${IMAGE_TAG}" \
  --file "${SCRIPT_DIR}/Dockerfile" \
  "${SCRIPT_DIR}"

[[ "$(docker image inspect "${IMAGE_TAG}" --format '{{.Architecture}}')" == amd64 ]]
[[ "$(docker image inspect "${BASE_IMAGE}" --format '{{.Id}}')" == "${base_id}" ]]

declare -A labels=(
  [org.opencontainers.image.base.digest]="${BASE_DIGEST}"
  [io.github.devinkuhn.glm53.vllm.commit]="479f2eef391516a6e5aedafc5783867b6b77ade9"
  [io.github.devinkuhn.glm53.vllm.tree]="bbe1d1f078ef027e93b2eb7f0a9db04a5b52a956"
  [io.github.devinkuhn.glm53.vllm.version]="0.1.dev0+glm53.fp8perf.479f2ee"
  [io.github.devinkuhn.glm53.b12x.commit]="2fcf23a0ce269be27b2e03fece73d46e90e6aeea"
  [io.github.devinkuhn.glm53.b12x.tree]="58a046fc8faa747346f40f87166cda7e0f67ff47"
  [io.github.devinkuhn.glm53.b12x.version]="1.3.0"
  [io.github.devinkuhn.glm53.flashinfer.commit]="1ac6942776b383c6b03c7a5805a22e72a3e3349f"
  [io.github.devinkuhn.glm53.flashinfer.tree]="641389e5ae3d06d7e29d22bfd42d78f0d016e78f"
  [io.github.devinkuhn.glm53.flashinfer.version]="0.6.18+cu133"
  [io.github.devinkuhn.glm53.cutlass.repo]="https://github.com/NVIDIA/cutlass.git"
  [io.github.devinkuhn.glm53.cutlass.version]="4.6.2"
  [io.github.devinkuhn.glm53.cutlass.commit]="6c65a175668952f09bcbf66cb97a8de1b734b4a0"
  [io.github.devinkuhn.glm53.cutlass.tree]="52d7e0df80589e84c4c7c08eba864e4c00a3f64a"
  [io.github.devinkuhn.glm53.cutlass.architecture]="sm_120a"
  [io.github.devinkuhn.glm53.cutlass.qualification]="passed-exact-shape-sm120"
  [io.github.devinkuhn.glm53.source-manifest.sha256]="0f8dc73ec2d28e5291be79cc6ade51b836c487401086ad19d979772fcdef4cae"
  [io.github.devinkuhn.glm53.runtime-architecture]="amd64-sm120-official-fp8-mtp3-tp4-dcp1-dcp4"
  [io.github.devinkuhn.glm53.attention]="b12x-sparse-mla-dsa-indexer"
  [io.github.devinkuhn.glm53.weights]="official-fp8-unchanged"
  [io.github.devinkuhn.glm53.linear]="b12x-fp8"
  [io.github.devinkuhn.glm53.target-moe]="humming-fp8-b12x-unavailable"
  [io.github.devinkuhn.glm53.draft]="mtp3-b12x-attention-humming-fp8-moe"
  [io.github.devinkuhn.glm53.cudagraph]="full-graph-owned-resources"
  [io.github.devinkuhn.glm53.sparse-workspace]="max-batch-bounded-by-max-seqs"
  [io.github.devinkuhn.glm53.pcie-allreduce]="profile-controlled-matched-ab"
)

label_args=()
for key in "${!labels[@]}"; do
  actual="$(docker image inspect "${IMAGE_TAG}" --format "{{index .Config.Labels \"${key}\"}}")"
  [[ "${actual}" == "${labels[$key]}" ]]
  label_args+=(--label "${key}=${actual}")
done

docker run --rm --network=none --platform linux/amd64 \
  --entrypoint /usr/local/bin/verify-glm53-b12x-owned \
  "${IMAGE_TAG}" --skip-device-check "${label_args[@]}"

docker run --rm --network=none --platform linux/amd64 --gpus all \
  --volume "${CHECKPOINT_PATH}:/model:ro" \
  --entrypoint /usr/local/bin/verify-glm53-selective-fp8 \
  "${IMAGE_TAG}" --model /model

for profile in \
  official-fp8-mtp3-dcp1-speed \
  official-fp8-mtp3-performance \
  official-fp8-mtp3-performance-ar \
  official-fp8-mtp5-eager-rollback; do
  docker run --rm --network=none --platform linux/amd64 \
    --entrypoint /usr/local/bin/serve-glm53-official-fp8 \
    --env "GLM53_RUNTIME_PROFILE=${profile}" \
    "${IMAGE_TAG}" --render-argv
done

docker image inspect "${IMAGE_TAG}" \
  --format 'Image ID: {{.Id}} Architecture: {{.Architecture}}'
