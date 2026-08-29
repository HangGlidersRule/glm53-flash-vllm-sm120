# syntax=docker/dockerfile:1.7

ARG ROOTFS_BASE_IMAGE=glm53-official-fp8-performance:cumem-context-preserving
ARG ROOTFS_BASE_IMAGE_ID=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883
FROM ${ROOTFS_BASE_IMAGE}

ARG PHASE_B_IMAGE_ID=sha256:47f2a56428bdbe8bbd458e3fe4f2c29b0eb1dd2b5e6684c4f70131621c938fc7

SHELL ["/bin/bash", "-euxo", "pipefail", "-c"]

ENV GLM53_GDN_ARENA_BASE_IMAGE_ID=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883
ENV GLM53_POOLED_SELECTOR_BASE_IMAGE_ID=sha256:47f2a56428bdbe8bbd458e3fe4f2c29b0eb1dd2b5e6684c4f70131621c938fc7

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
 && source_result="$(python /usr/local/bin/patch-glm53-pooled-selector-graph \
      /opt/glm53-src/vllm)" \
 && installed_result="$(python /usr/local/bin/patch-glm53-pooled-selector-graph \
      "${purelib}")" \
 && test "${source_result}" = "${installed_result}" \
 && /usr/local/bin/verify-glm53-pooled-selector-graph

LABEL org.opencontainers.image.base.digest="sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883" \
      io.github.devinkuhn.glm53.phase-b-source.digest="${PHASE_B_IMAGE_ID}" \
      io.github.devinkuhn.glm53.phase="C" \
      io.github.devinkuhn.glm53.pooled-selector="fixed-address-vectorized" \
      io.github.devinkuhn.glm53.effective-cudagraph-mode="FULL_AND_PIECEWISE" \
      io.github.devinkuhn.glm53.gdn-cudagraph-support="UNIFORM_BATCH" \
      io.github.devinkuhn.glm53.mixed-full-qualified="false"
