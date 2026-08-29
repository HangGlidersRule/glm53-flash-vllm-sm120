# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE=glm53-official-fp8-performance:cumem-context-preserving
ARG BASE_IMAGE_ID=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-euxo", "pipefail", "-c"]

ENV GLM53_UNIFORM_DECODE_GUARD_BASE_IMAGE_ID=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883

RUN --mount=type=bind,source=.,target=/overlay,readonly \
    install -m 0555 /overlay/patch_vllm_uniform_decode_guard.py \
      /usr/local/bin/patch-glm53-uniform-decode-guard \
 && install -m 0555 /overlay/verify_image.py \
      /usr/local/bin/verify-glm53-uniform-decode-guard \
 && source_result="$(python /usr/local/bin/patch-glm53-uniform-decode-guard \
      /opt/glm53-src/vllm)" \
 && purelib="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
 && installed_result="$(python /usr/local/bin/patch-glm53-uniform-decode-guard \
      "${purelib}")" \
 && test "${source_result}" = "${installed_result}" \
 && /usr/local/bin/verify-glm53-uniform-decode-guard

LABEL org.opencontainers.image.base.digest="sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883" \
      io.github.devinkuhn.glm53.uniform-decode="scheduler-output-prefill-guard" \
      io.github.devinkuhn.glm53.uniform-decode.runner-source-sha256="d009ae0590d81d4b9f0da91356b4205995701b6c7f38c3d7e9bd0d98d2787f1a" \
      io.github.devinkuhn.glm53.fused-dcp-metadata="preserved-from-stable-base" \
      io.github.devinkuhn.glm53.gdn-cudagraph-support="UNIFORM_BATCH" \
      io.github.devinkuhn.glm53.effective-cudagraph-mode="FULL_DECODE_ONLY"
