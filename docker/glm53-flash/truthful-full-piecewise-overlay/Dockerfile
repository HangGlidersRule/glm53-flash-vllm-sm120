# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE=glm53-official-fp8-performance:cumem-context-preserving
ARG BASE_IMAGE_ID=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-euxo", "pipefail", "-c"]

ENV GLM53_TRUTHFUL_GRAPHS_BASE_IMAGE_ID=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883

RUN --mount=type=bind,source=.,target=/overlay,readonly \
    install -m 0555 /overlay/patch_vllm_truthful_graph_dispatch.py \
      /usr/local/bin/patch-glm53-truthful-graph-dispatch \
 && install -m 0555 /overlay/serve-glm53-official-fp8 \
      /usr/local/bin/serve-glm53-official-fp8 \
 && install -m 0555 /overlay/verify_image.py \
      /usr/local/bin/verify-glm53-truthful-full-piecewise \
 && source_result="$(python /usr/local/bin/patch-glm53-truthful-graph-dispatch \
      /opt/glm53-src/vllm)" \
 && purelib="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
 && installed_result="$(python /usr/local/bin/patch-glm53-truthful-graph-dispatch \
      "${purelib}")" \
 && test "${source_result}" = "${installed_result}" \
 && /usr/local/bin/verify-glm53-truthful-full-piecewise

LABEL org.opencontainers.image.base.digest="sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883" \
      io.github.devinkuhn.glm53.stable-source.digest="sha256:becb7b0cff6b831a166817ec41c7b868bf2770849c8fbbaf3c613c42c5bfbd05" \
      io.github.devinkuhn.glm53.requested-cudagraph-mode="FULL" \
      io.github.devinkuhn.glm53.effective-cudagraph-mode="FULL_AND_PIECEWISE" \
      io.github.devinkuhn.glm53.gdn-cudagraph-support="UNIFORM_BATCH" \
      io.github.devinkuhn.glm53.mixed-full-qualified="false" \
      io.github.devinkuhn.glm53.dispatch-invariant="prefill-never-full"
