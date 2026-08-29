# syntax=docker/dockerfile:1.7

ARG ROOTFS_BASE_IMAGE=glm53-official-fp8-performance:cumem-context-preserving
ARG ROOTFS_BASE_IMAGE_ID=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883
FROM ${ROOTFS_BASE_IMAGE}

ARG PHASE_B_IMAGE_ID=sha256:47f2a56428bdbe8bbd458e3fe4f2c29b0eb1dd2b5e6684c4f70131621c938fc7
ARG PHASE_C_IMAGE_ID=sha256:2e31c46eee70e161723fb0f75cc0ec75ee9c395c2b56c30a929fa8fd236f564b
ARG PHASE_C5_IMAGE_ID=sha256:882abf1800a68123b5a2e2c5165d9ef23af8ba58642246e86f07b5769f033aa7
ARG PHASE_D1_IMAGE_ID=sha256:3b1c21c43aef319006246331d28240bbe4d948f31cb6bc9d488af48a4516bc4f
ARG PHASE_D2_IMAGE_ID=sha256:c1b493f8e92a72ef03402dba83857891a8911359c15facf6b81bbf08321d1f3e
ARG PHASE_D3_IMAGE_ID=sha256:a555a8a5bfdcb3ecd6ce758fe6b3c12385d6ae33f77d8b30322f0a6e734ee4a1
ARG PHASE_D4_IMAGE_ID=sha256:52c119c315c4d130645b4da0fff969959258de27624202a701ee2cb01138d65c
ARG PHASE_D5_IMAGE_ID=sha256:1a0f2e8c3132e1309896ac5e918c4fe872bc0e6e4cf0c68359a646225e5df0b7
ARG PHASE_D6_IMAGE_ID=sha256:baf45181f4687bfbe4e9e0b1a3bbbe48706993f204534587f5e58f29c5f6cb43
ARG PHASE_D7_IMAGE_ID=sha256:aa76934b89cc336c4633296755b790a0276e2ee880d1ea93ff1126b1f5ddeb36
ARG PHASE_D8_IMAGE_ID=sha256:28c94a285bb8b97ba659f026a795d91b43b038907dd6c5b461485515412c9aa0
ARG PHASE_D9_IMAGE_ID=sha256:7edaa101d14a45f351ff79be73b8ce37120473c10755769d6db03d6c5ae1c11f

SHELL ["/bin/bash", "-euxo", "pipefail", "-c"]

ENV GLM53_GDN_ARENA_BASE_IMAGE_ID=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883
ENV GLM53_POOLED_SELECTOR_BASE_IMAGE_ID=sha256:47f2a56428bdbe8bbd458e3fe4f2c29b0eb1dd2b5e6684c4f70131621c938fc7
ENV GLM53_LMCACHE_DCP_BASE_IMAGE_ID=sha256:2e31c46eee70e161723fb0f75cc0ec75ee9c395c2b56c30a929fa8fd236f564b
ENV GLM53_CAPABILITY_GATE_BASE_IMAGE_ID=sha256:882abf1800a68123b5a2e2c5165d9ef23af8ba58642246e86f07b5769f033aa7
ENV GLM53_KDA_CAPACITY_BASE_IMAGE_ID=sha256:3b1c21c43aef319006246331d28240bbe4d948f31cb6bc9d488af48a4516bc4f
ENV GLM53_KDA_PLAN_CAPACITY_BASE_IMAGE_ID=sha256:c1b493f8e92a72ef03402dba83857891a8911359c15facf6b81bbf08321d1f3e
ENV GLM53_DIAGNOSTIC_GATE_BASE_IMAGE_ID=sha256:a555a8a5bfdcb3ecd6ce758fe6b3c12385d6ae33f77d8b30322f0a6e734ee4a1
ENV GLM53_PRECOMPUTED_KDA_BASE_IMAGE_ID=sha256:52c119c315c4d130645b4da0fff969959258de27624202a701ee2cb01138d65c
ENV GLM53_SPECULATOR_EAGER_BASE_IMAGE_ID=sha256:1a0f2e8c3132e1309896ac5e918c4fe872bc0e6e4cf0c68359a646225e5df0b7
ENV GLM53_FULL_TRACE_BASE_IMAGE_ID=sha256:baf45181f4687bfbe4e9e0b1a3bbbe48706993f204534587f5e58f29c5f6cb43
ENV GLM53_CAPTURE_REPLAY_CONTRACT_BASE_IMAGE_ID=sha256:aa76934b89cc336c4633296755b790a0276e2ee880d1ea93ff1126b1f5ddeb36
ENV GLM53_BRANCH_SPECIALIZED_GRAPH_BASE_IMAGE_ID=sha256:28c94a285bb8b97ba659f026a795d91b43b038907dd6c5b461485515412c9aa0
ENV GLM53_LMCACHE_ALIGNMENT_ABI_BASE_IMAGE_ID=sha256:7edaa101d14a45f351ff79be73b8ce37120473c10755769d6db03d6c5ae1c11f

RUN --mount=type=bind,source=.,target=/overlay,readonly \
    install -m 0555 \
      /overlay/truthful-full-piecewise-overlay/patch_vllm_truthful_graph_dispatch.py \
      /usr/local/bin/patch-glm53-truthful-graph-dispatch \
 && install -m 0555 \
      /overlay/truthful-full-piecewise-overlay/serve-glm53-official-fp8 \
      /usr/local/bin/serve-glm53-official-fp8 \
 && install -m 0555 \
      /overlay/gdn-metadata-arena-overlay/patch_vllm_gdn_metadata_arena.py \
      /usr/local/bin/patch-glm53-gdn-metadata-arena \
 && install -m 0555 \
      /overlay/gdn-metadata-arena-overlay/verify_image.py \
      /usr/local/bin/verify-glm53-gdn-metadata-arena \
 && install -m 0555 \
      /overlay/pooled-selector-graph-overlay/patch_vllm_pooled_selector_graph.py \
      /usr/local/bin/patch-glm53-pooled-selector-graph \
 && install -m 0555 \
      /overlay/pooled-selector-graph-overlay/verify_image.py \
      /usr/local/bin/verify-glm53-pooled-selector-graph \
 && install -m 0555 \
      /overlay/lmcache-dcp-layout-overlay/verify_image.py \
      /usr/local/bin/verify-glm53-lmcache-dcp-layout \
 && install -m 0555 \
      /overlay/capability-gate-overlay/patch_vllm_glm53_capability_gate.py \
      /usr/local/bin/patch-glm53-capability-gate \
 && install -m 0555 \
      /overlay/capability-gate-overlay/verify_image.py \
      /usr/local/bin/verify-glm53-capability-gate \
 && phase_a_source="$(python /usr/local/bin/patch-glm53-truthful-graph-dispatch \
      /opt/glm53-src/vllm)" \
 && purelib="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
 && phase_a_installed="$(python /usr/local/bin/patch-glm53-truthful-graph-dispatch \
      "${purelib}")" \
 && test "${phase_a_source}" = "${phase_a_installed}" \
 && phase_b_source="$(python /usr/local/bin/patch-glm53-gdn-metadata-arena \
      /opt/glm53-src/vllm)" \
 && phase_b_installed="$(python /usr/local/bin/patch-glm53-gdn-metadata-arena \
      "${purelib}")" \
 && test "${phase_b_source}" = "${phase_b_installed}" \
 && /usr/local/bin/verify-glm53-gdn-metadata-arena \
 && phase_c_source="$(python /usr/local/bin/patch-glm53-pooled-selector-graph \
      /opt/glm53-src/vllm)" \
 && phase_c_installed="$(python /usr/local/bin/patch-glm53-pooled-selector-graph \
      "${purelib}")" \
 && test "${phase_c_source}" = "${phase_c_installed}" \
 && install -m 0444 \
      /overlay/lmcache-dcp-layout-overlay/dcp_layout.py \
      "${purelib}/lmcache/integration/vllm/dcp_layout.py" \
 && install -m 0444 \
      /overlay/official-lmcache-port/payload/site-packages/lmcache/integration/vllm/kv_cache_group_edits.py \
      "${purelib}/lmcache/integration/vllm/kv_cache_group_edits.py" \
 && install -m 0444 \
      /overlay/official-lmcache-port/payload/site-packages/lmcache/integration/vllm/lmcache_mp_connector.py \
      "${purelib}/lmcache/integration/vllm/lmcache_mp_connector.py" \
 && install -m 0444 \
      /overlay/official-lmcache-port/source-manifest.json \
      /opt/glm53-runtime/official-lmcache-port-manifest.json \
 && test "$(sha256sum "${purelib}/lmcache/integration/vllm/dcp_layout.py" | cut -d' ' -f1)" = \
      "56999cd19717b88f1287a169d3448bdd46e07767417e55d3a392cb9e5e5d0944" \
 && test "$(sha256sum "${purelib}/lmcache/integration/vllm/kv_cache_group_edits.py" | cut -d' ' -f1)" = \
      "26c03947652b1c85b3303f7dbaad6aa5f1d3ded1fa1988ac237805162c4d6d25" \
 && test "$(sha256sum "${purelib}/lmcache/integration/vllm/lmcache_mp_connector.py" | cut -d' ' -f1)" = \
      "4a9a74a026542fde65d3962cbd7c9f26504d16fb3e0eae9385b8babb2c30384f" \
 && test "$(sha256sum /opt/glm53-runtime/official-lmcache-port-manifest.json | cut -d' ' -f1)" = \
      "20abaf33308cd1aa5fa39a7087c4bbc9452057e71a281cc21919da88cc86b8c2" \
 && /usr/local/bin/verify-glm53-pooled-selector-graph \
 && /usr/local/bin/verify-glm53-lmcache-dcp-layout --build-check \
 && phase_d_source="$(python /usr/local/bin/patch-glm53-capability-gate \
      /opt/glm53-src/vllm)" \
 && phase_d_installed="$(python /usr/local/bin/patch-glm53-capability-gate \
      "${purelib}")" \
 && test "${phase_d_source}" = "${phase_d_installed}" \
 && /usr/local/bin/verify-glm53-capability-gate

LABEL org.opencontainers.image.base.digest="sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883" \
      io.github.devinkuhn.glm53.stable-source.digest="sha256:becb7b0cff6b831a166817ec41c7b868bf2770849c8fbbaf3c613c42c5bfbd05" \
      io.github.devinkuhn.glm53.phase-b-source.digest="${PHASE_B_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase-c-source.digest="${PHASE_C_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase-c5-source.digest="${PHASE_C5_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase-d1-source.digest="${PHASE_D1_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase-d2-source.digest="${PHASE_D2_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase-d3-source.digest="${PHASE_D3_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase-d4-source.digest="${PHASE_D4_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase-d5-source.digest="${PHASE_D5_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase-d6-source.digest="${PHASE_D6_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase-d7-source.digest="${PHASE_D7_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase-d8-source.digest="${PHASE_D8_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase-d9-source.digest="${PHASE_D9_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase="D10" \
      io.github.devinkuhn.glm53.diagnostic-target-full-env="GLM53_DIAGNOSTIC_TARGET_FULL=1" \
      io.github.devinkuhn.glm53.diagnostic-speculator-eager-env="GLM53_DIAGNOSTIC_SPECULATOR_EAGER=1" \
      io.github.devinkuhn.glm53.diagnostic-full-trace-env="GLM53_DIAGNOSTIC_FULL_TRACE=1" \
      io.github.devinkuhn.glm53.diagnostic-full-trace="capture-replay-contract" \
      io.github.devinkuhn.glm53.diagnostic-speculator-mode="NONE" \
      io.github.devinkuhn.glm53.requested-cudagraph-mode="FULL" \
      io.github.devinkuhn.glm53.effective-cudagraph-mode="FULL" \
      io.github.devinkuhn.glm53.dispatch-invariant="prefill-never-decode-full" \
      io.github.devinkuhn.glm53.full-graph-identity="target-execution-branch" \
      io.github.devinkuhn.glm53.full-graph-branches="PREFILL,SPEC_DECODE,DECODE" \
      io.github.devinkuhn.glm53.full-graph-missing-branch="NONE" \
      io.github.devinkuhn.glm53.gdn-metadata-arena="fixed-address" \
      io.github.devinkuhn.glm53.gdn-cudagraph-support="ALWAYS" \
      io.github.devinkuhn.glm53.gdn-source-marker="fixed-address-gdn-metadata-v1" \
      io.github.devinkuhn.glm53.pooled-selector="fixed-address-vectorized" \
      io.github.devinkuhn.glm53.selector-source-marker="fixed-address-vectorized-pooled-selector-v1" \
      io.github.devinkuhn.glm53.kda-capacity="full-graph" \
      io.github.devinkuhn.glm53.kda-plan-max-num-seqs="8" \
      io.github.devinkuhn.glm53.kda-live-max-num-seqs="4" \
      io.github.devinkuhn.glm53.kda-state-index-columns="4" \
      io.github.devinkuhn.glm53.kda-source-marker="full-graph-kda-capacity-v1" \
      io.github.devinkuhn.glm53.kda-chunk-metadata="precomputed" \
      io.github.devinkuhn.glm53.kda-chunk-source-marker="precomputed-kda-chunks-v1" \
      io.github.devinkuhn.glm53.mixed-full-qualified="capability-gated" \
      io.github.devinkuhn.glm53.capability-max-num-seqs="8" \
      io.github.devinkuhn.glm53.capability-max-num-batched-tokens="32768" \
      io.github.devinkuhn.glm53.lmcache-dcp-layout="resolved-physical-v1" \
      io.github.devinkuhn.glm53.lmcache-alignment-abi="resolved-geometry-v1" \
      io.github.devinkuhn.glm53.lmcache-dcp-layout.scheduler-block="9216" \
      io.github.devinkuhn.glm53.lmcache-dcp-layout.interleave="4"
