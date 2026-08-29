# syntax=docker/dockerfile:1.7

# The build wrapper fails closed unless this local tag resolves to the qualified
# combined B12X/CUTLASS/selective-FP8 image ID below.
ARG BASE_IMAGE=glm53-flash-b12x-owned:65ee126-cutlass462-fp8-ignore
ARG BASE_IMAGE_ID=sha256:3cb5acb17d33c661f70876fad1159637797f28305f109ea4b5088894116cd86b
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-euxo", "pipefail", "-c"]

COPY --chmod=0555 patch_vllm_mtp_b12x.py /tmp/patch_vllm_mtp_b12x.py
COPY --chmod=0555 verify_image.py /usr/local/bin/verify-glm53-mtp-b12x

RUN source_root=/opt/glm53-src/vllm \
 && purelib="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
 && test "$(python /tmp/patch_vllm_mtp_b12x.py "${source_root}")" = \
      "d033e6030be91244085573b654f6378050b4b886603b9b0e9182ea4a4c694e02" \
 && test "$(python /tmp/patch_vllm_mtp_b12x.py "${purelib}")" = \
      "d033e6030be91244085573b654f6378050b4b886603b9b0e9182ea4a4c694e02" \
 && rm /tmp/patch_vllm_mtp_b12x.py

ENV GLM53_MTP_OVERLAY_BASE_IMAGE_ID=sha256:3cb5acb17d33c661f70876fad1159637797f28305f109ea4b5088894116cd86b \
    GLM53_MTP_ROUTING_SOURCE_SHA256=d033e6030be91244085573b654f6378050b4b886603b9b0e9182ea4a4c694e02

RUN /usr/local/bin/verify-glm53-mtp-b12x

LABEL org.opencontainers.image.base.digest="sha256:3cb5acb17d33c661f70876fad1159637797f28305f109ea4b5088894116cd86b" \
      io.github.devinkuhn.glm53.mtp-routing="glm5next-target-b12x-inheritance" \
      io.github.devinkuhn.glm53.mtp-routing.source-sha256="d033e6030be91244085573b654f6378050b4b886603b9b0e9182ea4a4c694e02" \
      io.github.devinkuhn.glm53.runtime="mtp5-tp4-dcp4-fp8-ds-mla"
