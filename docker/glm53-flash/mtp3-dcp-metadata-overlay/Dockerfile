# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE=glm53-official-fp8-performance:cumem-context-preserving
ARG BASE_IMAGE_ID=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-euxo", "pipefail", "-c"]

ENV GLM53_MTP3_DCP_OVERLAY_BASE_IMAGE_ID=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883

RUN --mount=type=bind,source=.,target=/overlay,readonly \
    install -m 0555 /overlay/patch_vllm_mtp3_dcp_metadata.py \
      /usr/local/bin/patch-glm53-mtp3-dcp-metadata \
 && install -m 0555 /overlay/verify_image.py \
      /usr/local/bin/verify-glm53-mtp3-dcp-metadata \
 && source_result="$(python /usr/local/bin/patch-glm53-mtp3-dcp-metadata \
      /opt/glm53-src/vllm)" \
 && purelib="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
 && installed_result="$(python /usr/local/bin/patch-glm53-mtp3-dcp-metadata \
      "${purelib}")" \
 && test "${source_result}" = "${installed_result}" \
 && /usr/local/bin/verify-glm53-mtp3-dcp-metadata

LABEL org.opencontainers.image.base.digest="sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883" \
      io.github.devinkuhn.glm53.mtp3-dcp-metadata="rebuild-per-draft-step-under-dcp" \
      io.github.devinkuhn.glm53.mtp3-dcp-metadata.b12x-source-sha256="93b26f69fc42389c23e5049fa3eff7b90f9cb0d2013934fdfec85d69985b0db6" \
      io.github.devinkuhn.glm53.mtp3-dcp-metadata.runner-source-sha256="c544542178d9056323d1968700cd913935ac0078ac994c69ebd27da606158ec7" \
      io.github.devinkuhn.glm53.uniform-decode="shape-and-prompt-state" \
      io.github.devinkuhn.glm53.gdn-cudagraph-support="UNIFORM_BATCH" \
      io.github.devinkuhn.glm53.effective-cudagraph-mode="FULL_DECODE_ONLY"
