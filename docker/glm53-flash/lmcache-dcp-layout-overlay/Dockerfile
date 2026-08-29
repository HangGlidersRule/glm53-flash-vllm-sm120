# syntax=docker/dockerfile:1.7

ARG ROOTFS_BASE_IMAGE=glm53-official-fp8-performance:cumem-context-preserving
ARG ROOTFS_BASE_IMAGE_ID=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883
FROM ${ROOTFS_BASE_IMAGE}

ARG PHASE_B_IMAGE_ID=sha256:47f2a56428bdbe8bbd458e3fe4f2c29b0eb1dd2b5e6684c4f70131621c938fc7
ARG PHASE_C_IMAGE_ID=sha256:2e31c46eee70e161723fb0f75cc0ec75ee9c395c2b56c30a929fa8fd236f564b

SHELL ["/bin/bash", "-euxo", "pipefail", "-c"]

ENV GLM53_GDN_ARENA_BASE_IMAGE_ID=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883
ENV GLM53_POOLED_SELECTOR_BASE_IMAGE_ID=sha256:47f2a56428bdbe8bbd458e3fe4f2c29b0eb1dd2b5e6684c4f70131621c938fc7
ENV GLM53_LMCACHE_DCP_BASE_IMAGE_ID=sha256:2e31c46eee70e161723fb0f75cc0ec75ee9c395c2b56c30a929fa8fd236f564b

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
      "273c27bb73b5917d6b9487bc5adde9ede575b2c342716e623ab761890ccbd9d0" \
 && test "$(sha256sum /opt/glm53-runtime/official-lmcache-port-manifest.json | cut -d' ' -f1)" = \
      "13c65f50433988e87703178e2d928a8f83a25d2bb7ac9f458308db0d505b04b1" \
 && /usr/local/bin/verify-glm53-pooled-selector-graph \
 && /usr/local/bin/verify-glm53-lmcache-dcp-layout --build-check

LABEL org.opencontainers.image.base.digest="sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883" \
      io.github.devinkuhn.glm53.stable-source.digest="sha256:becb7b0cff6b831a166817ec41c7b868bf2770849c8fbbaf3c613c42c5bfbd05" \
      io.github.devinkuhn.glm53.phase-b-source.digest="${PHASE_B_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase-c-source.digest="${PHASE_C_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase="C.5" \
      io.github.devinkuhn.glm53.requested-cudagraph-mode="FULL" \
      io.github.devinkuhn.glm53.effective-cudagraph-mode="FULL_AND_PIECEWISE" \
      io.github.devinkuhn.glm53.dispatch-invariant="prefill-never-full" \
      io.github.devinkuhn.glm53.gdn-metadata-arena="fixed-address" \
      io.github.devinkuhn.glm53.gdn-cudagraph-support="UNIFORM_BATCH" \
      io.github.devinkuhn.glm53.pooled-selector="fixed-address-vectorized" \
      io.github.devinkuhn.glm53.mixed-full-qualified="false" \
      io.github.devinkuhn.glm53.lmcache-dcp-layout="resolved-physical-v1" \
      io.github.devinkuhn.glm53.lmcache-dcp-layout.upstream-pr="LMCache/LMCache#4809" \
      io.github.devinkuhn.glm53.lmcache-dcp-layout.group-spans="9216,2304" \
      io.github.devinkuhn.glm53.lmcache-dcp-layout.scheduler-block="9216" \
      io.github.devinkuhn.glm53.lmcache-dcp-layout.interleave="4" \
      io.github.devinkuhn.glm53.lmcache-dcp-layout.geometry-sha256="56999cd19717b88f1287a169d3448bdd46e07767417e55d3a392cb9e5e5d0944" \
      io.github.devinkuhn.glm53.lmcache-dcp-layout.connector-sha256="273c27bb73b5917d6b9487bc5adde9ede575b2c342716e623ab761890ccbd9d0" \
      io.github.devinkuhn.glm53.source-manifest.sha256="13c65f50433988e87703178e2d928a8f83a25d2bb7ac9f458308db0d505b04b1"
