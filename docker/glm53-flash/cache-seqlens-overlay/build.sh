#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_IMAGE_TAG="glm53-official-fp8-performance:479f2ee-b12x2fcf23a"
BASE_IMAGE_ID="sha256:32c3cdc917d649fad0877c3bc96828df1fd00579e3c07ec27ac6b2427476beff"
IMAGE_TAG="${IMAGE_TAG:-glm53-official-fp8-performance:479f2ee-cache-seqlens}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-/model}"

[[ "$(uname -m)" == x86_64 ]]
[[ -f "${CHECKPOINT_PATH}/config.json" ]]
[[ -f "${CHECKPOINT_PATH}/model.safetensors.index.json" ]]
[[ "$(docker image inspect "${BASE_IMAGE_TAG}" --format '{{.Id}}')" == "${BASE_IMAGE_ID}" ]]
[[ "$(docker image inspect "${BASE_IMAGE_TAG}" --format '{{.Architecture}}')" == amd64 ]]

docker build \
  --pull=false \
  --build-arg "BASE_IMAGE=${BASE_IMAGE_TAG}" \
  --tag "${IMAGE_TAG}" \
  --file "${SCRIPT_DIR}/Dockerfile" \
  "${SCRIPT_DIR}"

[[ "$(docker image inspect "${IMAGE_TAG}" --format '{{.Architecture}}')" == amd64 ]]
[[ "$(docker image inspect "${BASE_IMAGE_TAG}" --format '{{.Id}}')" == "${BASE_IMAGE_ID}" ]]

declare -A labels=(
  [io.github.devinkuhn.glm53.cache-seqlens.base-image-id]="${BASE_IMAGE_ID}"
  [io.github.devinkuhn.glm53.cache-seqlens.contract]="request-rows-max-8"
  [io.github.devinkuhn.glm53.cache-seqlens.patch-sha256]="0a3779388cc5d3e404249d74b7794f68332c05662ce01bfc61437818da4e8c6c"
  [io.github.devinkuhn.glm53.cache-seqlens.source-before-sha256]="519d592b8732c05d974b5d5fe03d06d003015732b71173b198b9f71934d83914"
  [io.github.devinkuhn.glm53.cache-seqlens.source-after-sha256]="4655446f06df11fb8c66c6fc979b8c60e5165195182e1d59ad08d99c7b77f5c4"
  [io.github.devinkuhn.glm53.profile-workspace.contract]="no-full-logits-reservation"
  [io.github.devinkuhn.glm53.profile-workspace.patch-sha256]="dfdc9b9de8105ddb8ec5f380387fcee8559d667f3879932900aca44822c11103"
  [io.github.devinkuhn.glm53.profile-workspace.source-before-sha256]="ea8bdd2bd23f61811001a879623218f4a6c678f1e566946f1d6098d3e01f688d"
  [io.github.devinkuhn.glm53.profile-workspace.source-after-sha256]="85424c6662cf7e73e7f7d002216f3f897d1c7eb88f3d3e2056e7ed2ad9bc1ecf"
)

label_args=()
for key in "${!labels[@]}"; do
  actual="$(docker image inspect "${IMAGE_TAG}" --format "{{index .Config.Labels \"${key}\"}}")"
  [[ "${actual}" == "${labels[$key]}" ]]
  label_args+=(--label "${key}=${actual}")
done

docker run --rm --network=none --platform linux/amd64 \
  --entrypoint /usr/local/bin/verify-glm53-cache-seqlens \
  "${IMAGE_TAG}" "${label_args[@]}"

# The immutable parent ID above is the evidence for its already-qualified source
# set. Its verifier must reject this overlay because the adapter hash changed.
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
