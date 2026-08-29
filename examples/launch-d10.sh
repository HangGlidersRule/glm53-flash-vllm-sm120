#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?set MODEL_PATH to official revision 3f1971b7b5f7a528c9c4ef6212c8785298a8c24a}"
: "${LMCACHE_CONFIG_FILE:?set LMCACHE_CONFIG_FILE to an operator-owned LMCache 0.5.4 config}"
: "${LMCACHE_CUMEM_BROKER_DIR:?set LMCACHE_CUMEM_BROKER_DIR to a shared, pre-existing broker directory}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-glm-5.3-flash}"
KV_PROFILE="${GLM53_KV_PROFILE:-2.75-gib-startup}"

case "${KV_PROFILE}" in
  2.75-gib-startup)
    # Clean startup/health/mapping only. Long context is not qualified.
    kv_cache_memory=2952790016
    ;;
  3.0-gib-short-only)
    # Unqualified and unsafe under stress; 204k prefill failed.
    [[ "${GLM53_ALLOW_UNQUALIFIED_PROFILE:-0}" == "1" ]] || {
      echo "3.0-gib-short-only requires GLM53_ALLOW_UNQUALIFIED_PROFILE=1" >&2
      exit 2
    }
    kv_cache_memory=3221225472
    ;;
  *)
    echo "unknown GLM53_KV_PROFILE: ${KV_PROFILE}" >&2
    exit 2
    ;;
esac

export LMCACHE_CONFIG_FILE
export LMCACHE_CUMEM_BROKER_DIR
export VLLM_ATTENTION_BACKEND=B12X
export VLLM_PCIE_ALLREDUCE_BACKEND=b12x
export VLLM_ENABLE_PCIE_ALLREDUCE=1
export B12X_ENABLE_FP6=0
export B12X_ENABLE_NVFP4=0

speculative_config='{"method":"mtp","num_speculative_tokens":3,"moe_backend":"humming","attention_backend":"B12X"}'
graph_config='{"cudagraph_mode":"FULL","use_inductor_graph_partition":true}'
kv_transfer_config='{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'

command=(
  vllm serve "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --trust-remote-code
  --dtype bfloat16
  --attention-backend B12X
  --moe-backend humming
  --linear-backend b12x
  --tensor-parallel-size 4
  --decode-context-parallel-size 4
  --cp-kv-cache-interleave-size 4
  --distributed-executor-backend mp
  --kv-cache-memory "${kv_cache_memory}"
  --max-model-len 1048576
  --max-num-seqs 4
  --block-size 2304
  --kv-cache-dtype fp8_e4m3
  --max-num-batched-tokens 8192
  --enable-prefix-caching
  --enable-chunked-prefill
  --async-scheduling
  --speculative-config "${speculative_config}"
  --compilation-config "${graph_config}"
  --kv-transfer-config "${kv_transfer_config}"
  --reasoning-parser glm45
  --tool-call-parser glm47
  --enable-auto-tool-choice
  --default-chat-template-kwargs '{"reasoning_effort":"high"}'
)

if [[ "${1:-}" == "--render-argv" ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

echo "WARNING: experimental D10 community derivative; not production-qualified." >&2
exec "${command[@]}"
