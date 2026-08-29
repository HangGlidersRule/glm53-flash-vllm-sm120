# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE=nvcr.io/nvidia/pytorch@sha256:957c0efe3102b45e5b430625b64b3fe131c49013729af0c34f5c71e906d3cf77
FROM ${BASE_IMAGE} AS source-build

ARG VLLM_REPO=https://github.com/local-inference-lab/vllm.git
ARG VLLM_COMMIT=479f2eef391516a6e5aedafc5783867b6b77ade9
ARG VLLM_TREE=bbe1d1f078ef027e93b2eb7f0a9db04a5b52a956
ARG VLLM_VERSION=0.1.dev0+glm53.fp8perf.479f2ee
ARG B12X_REPO=https://github.com/local-inference-lab/b12x.git
ARG B12X_COMMIT=2fcf23a0ce269be27b2e03fece73d46e90e6aeea
ARG B12X_TREE=58a046fc8faa747346f40f87166cda7e0f67ff47
ARG FLASHINFER_REPO=https://github.com/voipmonitor/flashinfer.git
ARG FLASHINFER_COMMIT=1ac6942776b383c6b03c7a5805a22e72a3e3349f
ARG FLASHINFER_TREE=641389e5ae3d06d7e29d22bfd42d78f0d016e78f
ARG CUTLASS_REPO=https://github.com/NVIDIA/cutlass.git
ARG CUTLASS_COMMIT=6c65a175668952f09bcbf66cb97a8de1b734b4a0
ARG CUTLASS_TREE=52d7e0df80589e84c4c7c08eba864e4c00a3f64a
ARG MAX_JOBS=32
ARG NVCC_THREADS=4

SHELL ["/bin/bash", "-euxo", "pipefail", "-c"]

ENV VIRTUAL_ENV=/opt/glm53-venv \
    PATH=/opt/glm53-venv/bin:${PATH} \
    TORCH_CUDA_ARCH_LIST=12.0a \
    CMAKE_CUDA_ARCHITECTURES=120a \
    FLASHINFER_CUDA_ARCH_LIST=12.0f \
    FLASHINFER_LOCAL_VERSION=cu133 \
    FLASHINFER_DISABLE_VERSION_CHECK=1 \
    MAX_JOBS=${MAX_JOBS} \
    NVCC_THREADS=${NVCC_THREADS} \
    VLLM_TARGET_DEVICE=cuda \
    VLLM_USE_PRECOMPILED=0 \
    VLLM_CUTLASS_SRC_DIR=/opt/glm53-src/cutlass

RUN python3 -m venv --system-site-packages "${VIRTUAL_ENV}" \
 && python -m pip install --upgrade \
      "pip<26" \
      "setuptools>=77.0.3,<81.0.0" \
      "setuptools-scm>=8" \
      "setuptools-rust>=1.9.0" \
      "cmake>=3.26.1" \
      ninja \
      packaging \
      wheel \
      build

RUN mkdir -p /opt/glm53-src /opt/glm53-wheels \
 && clone_exact() { \
      repo="$1"; commit="$2"; tree="$3"; destination="$4"; \
      git clone --filter=blob:none --no-checkout "${repo}" "${destination}"; \
      git -C "${destination}" fetch --depth=1 origin "${commit}"; \
      git -C "${destination}" checkout --detach "${commit}"; \
      test "$(git -C "${destination}" rev-parse HEAD)" = "${commit}"; \
      test "$(git -C "${destination}" rev-parse 'HEAD^{tree}')" = "${tree}"; \
    }; \
    clone_exact "${VLLM_REPO}" "${VLLM_COMMIT}" "${VLLM_TREE}" /opt/glm53-src/vllm; \
    clone_exact "${B12X_REPO}" "${B12X_COMMIT}" "${B12X_TREE}" /opt/glm53-src/b12x; \
    clone_exact "${FLASHINFER_REPO}" "${FLASHINFER_COMMIT}" "${FLASHINFER_TREE}" \
      /opt/glm53-src/flashinfer; \
    clone_exact "${CUTLASS_REPO}" "${CUTLASS_COMMIT}" "${CUTLASS_TREE}" \
      /opt/glm53-src/cutlass; \
    git -C /opt/glm53-src/flashinfer submodule update --init --recursive

# Resolve the public source stack against the CUDA 13.3 / PyTorch 2.13 ABI
# already supplied by the official NGC base. The source-built FlashInfer wheel
# replaces the vLLM requirement pin without replacing Torch.
RUN python -m pip install -r /opt/glm53-src/vllm/requirements/common.txt \
 && awk \
      '!/^(-r common.txt|torch==|torchaudio==|torchvision==|flashinfer-|--extra-index-url)/' \
      /opt/glm53-src/vllm/requirements/cuda.txt > /tmp/vllm-cuda-runtime.txt \
 && python -m pip install -r /tmp/vllm-cuda-runtime.txt \
 && python -m pip install \
      "nvidia-cutlass-dsl[cu13]==4.6.2" \
      "nvidia-cutlass-dsl-libs-base==4.6.2" \
      "nvidia-cutlass-dsl-libs-core==4.6.2" \
      "nvidia-cutlass-dsl-libs-cu13==4.6.2" \
      "apache-tvm-ffi>=0.1.6,!=0.1.8,!=0.1.8.post0,<0.2" \
      cuda-python \
      rich

RUN cd /opt/glm53-src/flashinfer \
 && FLASHINFER_ENABLE_SM90=0 BUILD_NVEP=0 BUILD_NCCL_EP=0 BUILD_NIXL_EP=0 \
      python -m pip wheel --no-build-isolation --no-deps \
      --wheel-dir /opt/glm53-wheels . \
 && test "$(find /opt/glm53-wheels -maxdepth 1 -name 'flashinfer_python-*.whl' | wc -l)" -eq 1 \
 && python -m pip install --no-deps --force-reinstall \
      /opt/glm53-wheels/flashinfer_python-*.whl

RUN python -m pip wheel --no-build-isolation --no-deps \
      --wheel-dir /opt/glm53-wheels /opt/glm53-src/b12x \
 && python -m pip install --no-deps --force-reinstall \
      /opt/glm53-wheels/b12x-1.3.0-*.whl

RUN cd /opt/glm53-src/vllm \
 && VLLM_VERSION_OVERRIDE="${VLLM_VERSION}" \
      python -m pip wheel --no-build-isolation --no-deps \
      --wheel-dir /opt/glm53-wheels . \
 && python -m pip install --no-deps --force-reinstall \
      /opt/glm53-wheels/vllm-*.whl \
 && test "$(python -c 'import torch; print(torch.__version__)')" = \
      "2.13.0a0+9186a08b2c.nv26.07" \
 && test "$(python -c 'import torch; print(torch.version.cuda)')" = "13.3" \
 && test "$(python -c 'import importlib.metadata as m; print(m.version("vllm"))')" = \
      "${VLLM_VERSION}" \
 && test "$(python -c 'import importlib.metadata as m; print(m.version("b12x"))')" = "1.3.0"

RUN --mount=type=bind,source=patch_vllm_cutlass.py,target=/tmp/patch_vllm_cutlass.py,readonly \
    python /tmp/patch_vllm_cutlass.py /opt/glm53-src/vllm \
 && python /tmp/patch_vllm_cutlass.py \
      "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

RUN --mount=type=bind,source=patch_vllm_sparse_workspace.py,target=/tmp/patch_vllm_sparse_workspace.py,readonly \
    test "$(python /tmp/patch_vllm_sparse_workspace.py /opt/glm53-src/vllm)" = \
      "519d592b8732c05d974b5d5fe03d06d003015732b71173b198b9f71934d83914" \
 && test "$(python /tmp/patch_vllm_sparse_workspace.py \
      "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')")" = \
      "519d592b8732c05d974b5d5fe03d06d003015732b71173b198b9f71934d83914"

RUN --mount=type=bind,source=patch_vllm_fp8_ignore.py,target=/tmp/patch_vllm_fp8_ignore.py,readonly \
    test "$(python /tmp/patch_vllm_fp8_ignore.py /opt/glm53-src/vllm)" = \
      "1e964854893b2efc7e559d0cb5c611744db5c0ba99cbbc1d25d8c28a5eb80d5f" \
 && test "$(python /tmp/patch_vllm_fp8_ignore.py \
      "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')")" = \
      "1e964854893b2efc7e559d0cb5c611744db5c0ba99cbbc1d25d8c28a5eb80d5f"

RUN --mount=type=bind,source=patch_vllm_linear_fallback.py,target=/tmp/patch_vllm_linear_fallback.py,readonly \
    test "$(python /tmp/patch_vllm_linear_fallback.py /opt/glm53-src/vllm)" = \
      "bfd0dee4428c0cccdebaf1a4e4f0f05b1aa6be05c4c4f6bfcd39c51b23ca4cf3" \
 && test "$(python /tmp/patch_vllm_linear_fallback.py \
      "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')")" = \
      "bfd0dee4428c0cccdebaf1a4e4f0f05b1aa6be05c4c4f6bfcd39c51b23ca4cf3"

RUN rm -rf \
      /opt/glm53-src/vllm/.git \
      /opt/glm53-src/vllm/tests \
      /opt/glm53-src/vllm/docs \
      /opt/glm53-src/b12x/.git \
      /opt/glm53-src/b12x/tests \
      /opt/glm53-src/flashinfer/.git \
      /opt/glm53-src/flashinfer/tests \
      /opt/glm53-src/flashinfer/build \
      /opt/glm53-src/cutlass/.git \
      /opt/glm53-src/cutlass/test \
      /opt/glm53-src/cutlass/examples \
      /opt/glm53-src/cutlass/tools/profiler \
      /root/.cache/pip

FROM ${BASE_IMAGE} AS runtime

ARG VLLM_COMMIT=479f2eef391516a6e5aedafc5783867b6b77ade9
ARG VLLM_TREE=bbe1d1f078ef027e93b2eb7f0a9db04a5b52a956
ARG VLLM_VERSION=0.1.dev0+glm53.fp8perf.479f2ee
ARG B12X_COMMIT=2fcf23a0ce269be27b2e03fece73d46e90e6aeea
ARG B12X_TREE=58a046fc8faa747346f40f87166cda7e0f67ff47
ARG FLASHINFER_COMMIT=1ac6942776b383c6b03c7a5805a22e72a3e3349f
ARG FLASHINFER_TREE=641389e5ae3d06d7e29d22bfd42d78f0d016e78f
ARG CUTLASS_COMMIT=6c65a175668952f09bcbf66cb97a8de1b734b4a0
ARG CUTLASS_TREE=52d7e0df80589e84c4c7c08eba864e4c00a3f64a

COPY --from=source-build /opt/glm53-venv /opt/glm53-venv
COPY --from=source-build /opt/glm53-src /opt/glm53-src
COPY source-manifest.json /opt/glm53-runtime/source-manifest.json
COPY --chmod=0555 verify_image.py /usr/local/bin/verify-glm53-b12x-owned
COPY --chmod=0555 verify_selective_fp8.py /usr/local/bin/verify-glm53-selective-fp8
COPY --chmod=0555 qualify_cutlass_sm120_fp8.py /usr/local/bin/qualify-cutlass-sm120-fp8
COPY --chmod=0555 serve-official-fp8 /usr/local/bin/serve-glm53-official-fp8

ENV VIRTUAL_ENV=/opt/glm53-venv \
    PATH=/opt/glm53-venv/bin:${PATH} \
    GLM53_BASE_AMD64_DIGEST=sha256:957c0efe3102b45e5b430625b64b3fe131c49013729af0c34f5c71e906d3cf77 \
    GLM53_VLLM_COMMIT=${VLLM_COMMIT} \
    GLM53_B12X_COMMIT=${B12X_COMMIT} \
    GLM53_FLASHINFER_COMMIT=${FLASHINFER_COMMIT} \
    GLM53_CUTLASS_COMMIT=${CUTLASS_COMMIT} \
    TORCH_CUDA_ARCH_LIST=12.0a \
    CMAKE_CUDA_ARCHITECTURES=120a \
    FLASHINFER_CUDA_ARCH_LIST=12.0f \
    VLLM_TARGET_DEVICE=cuda \
    VLLM_ATTENTION_BACKEND=B12X \
    VLLM_PCIE_ALLREDUCE_BACKEND=b12x \
    B12X_ENABLE_FP6=0 \
    B12X_ENABLE_NVFP4=0

RUN /usr/local/bin/verify-glm53-b12x-owned --skip-labels --skip-device-check

LABEL org.opencontainers.image.base.name="nvcr.io/nvidia/pytorch@sha256:957c0efe3102b45e5b430625b64b3fe131c49013729af0c34f5c71e906d3cf77" \
      org.opencontainers.image.base.digest="sha256:957c0efe3102b45e5b430625b64b3fe131c49013729af0c34f5c71e906d3cf77" \
      io.github.devinkuhn.glm53.vllm.repo="https://github.com/local-inference-lab/vllm.git" \
      io.github.devinkuhn.glm53.vllm.commit="${VLLM_COMMIT}" \
      io.github.devinkuhn.glm53.vllm.tree="${VLLM_TREE}" \
      io.github.devinkuhn.glm53.vllm.version="${VLLM_VERSION}" \
      io.github.devinkuhn.glm53.b12x.repo="https://github.com/local-inference-lab/b12x.git" \
      io.github.devinkuhn.glm53.b12x.commit="${B12X_COMMIT}" \
      io.github.devinkuhn.glm53.b12x.tree="${B12X_TREE}" \
      io.github.devinkuhn.glm53.b12x.version="1.3.0" \
      io.github.devinkuhn.glm53.flashinfer.repo="https://github.com/voipmonitor/flashinfer.git" \
      io.github.devinkuhn.glm53.flashinfer.commit="${FLASHINFER_COMMIT}" \
      io.github.devinkuhn.glm53.flashinfer.tree="${FLASHINFER_TREE}" \
      io.github.devinkuhn.glm53.flashinfer.version="0.6.18+cu133" \
      io.github.devinkuhn.glm53.cutlass.repo="https://github.com/NVIDIA/cutlass.git" \
      io.github.devinkuhn.glm53.cutlass.version="4.6.2" \
      io.github.devinkuhn.glm53.cutlass.commit="${CUTLASS_COMMIT}" \
      io.github.devinkuhn.glm53.cutlass.tree="${CUTLASS_TREE}" \
      io.github.devinkuhn.glm53.cutlass.architecture="sm_120a" \
      io.github.devinkuhn.glm53.cutlass.qualification="passed-exact-shape-sm120" \
      io.github.devinkuhn.glm53.source-manifest.sha256="0f8dc73ec2d28e5291be79cc6ade51b836c487401086ad19d979772fcdef4cae" \
      io.github.devinkuhn.glm53.runtime-architecture="amd64-sm120-official-fp8-mtp3-tp4-dcp1-dcp4" \
      io.github.devinkuhn.glm53.attention="b12x-sparse-mla-dsa-indexer" \
      io.github.devinkuhn.glm53.weights="official-fp8-unchanged" \
      io.github.devinkuhn.glm53.linear="b12x-fp8" \
      io.github.devinkuhn.glm53.target-moe="humming-fp8-b12x-unavailable" \
      io.github.devinkuhn.glm53.draft="mtp3-b12x-attention-humming-fp8-moe" \
      io.github.devinkuhn.glm53.cudagraph="full-graph-owned-resources" \
      io.github.devinkuhn.glm53.sparse-workspace="max-batch-bounded-by-max-seqs" \
      io.github.devinkuhn.glm53.pcie-allreduce="profile-controlled-matched-ab"
