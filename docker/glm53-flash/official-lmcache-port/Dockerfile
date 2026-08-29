# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE_ID=sha256:1e131a3c0f3347ca24286cd24a3a14f8117faed63bebec3c3fe50af682841c91
ARG BASE_IMAGE=glm53-official-fp8-performance:official-lmcache-0.5.4
ARG DONOR_IMAGE_ID=sha256:75870ba0b54f80886bd8f9eb3db6497875a82c0a511a83f81382ce9a82af7de8
ARG DONOR_IMAGE=vllm/vllm-openai:glm53-flash

FROM ${DONOR_IMAGE} AS cupy-donor

FROM ${BASE_IMAGE}
ARG BASE_IMAGE_ID
ARG DONOR_IMAGE_ID

SHELL ["/bin/bash", "-euxo", "pipefail", "-c"]

COPY --chmod=0555 patch_lmcache_padded_packed_stride.py /usr/local/bin/patch-lmcache-padded-packed-stride
COPY --chmod=0555 patch_lmcache_slot_stride.py /usr/local/bin/patch-lmcache-slot-stride
COPY payload/site-packages/lmcache/integration/vllm/kv_cache_group_edits.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/integration/vllm/kv_cache_group_edits.py
COPY payload/site-packages/lmcache/v1/distributed/admission.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/distributed/admission.py
COPY payload/site-packages/lmcache/v1/distributed/config.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/distributed/config.py
COPY payload/site-packages/lmcache/v1/distributed/l1_manager.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/distributed/l1_manager.py
COPY payload/site-packages/lmcache/v1/distributed/storage_manager.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/distributed/storage_manager.py
COPY payload/site-packages/lmcache/v1/distributed/storage_controllers/eviction_controller.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/distributed/storage_controllers/eviction_controller.py
COPY payload/site-packages/lmcache/v1/multiprocess/custom_types.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/custom_types.py
COPY payload/site-packages/lmcache/v1/multiprocess/transfer_context/base.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/transfer_context/base.py
COPY payload/site-packages/lmcache/v1/multiprocess/transfer_context/worker_transfer.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/transfer_context/worker_transfer.py
COPY payload/site-packages/lmcache/v1/multiprocess/transfer_context/async_engine_driven.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/transfer_context/async_engine_driven.py
COPY payload/site-packages/lmcache/v1/multiprocess/transfer_context/pickle.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/transfer_context/pickle.py
COPY payload/site-packages/lmcache/v1/multiprocess/transfer_context/shm.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/transfer_context/shm.py
COPY payload/site-packages/lmcache/v1/multiprocess/modules/engine_driven_transfer.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/modules/engine_driven_transfer.py
COPY payload/site-packages/lmcache/v1/multiprocess/modules/server_transfer.py /opt/glm53-venv/lib/python3.12/site-packages/lmcache/v1/multiprocess/modules/server_transfer.py
COPY payload/site-packages/lmcache/cuda_ops.cpython-312-x86_64-linux-gnu.so /opt/glm53-venv/lib/python3.12/site-packages/lmcache/cuda_ops.cpython-312-x86_64-linux-gnu.so
COPY --from=cupy-donor /usr/local/lib/python3.12/dist-packages/cupy /opt/glm53-venv/lib/python3.12/site-packages/cupy
COPY --from=cupy-donor /usr/local/lib/python3.12/dist-packages/cupy_backends /opt/glm53-venv/lib/python3.12/site-packages/cupy_backends
COPY --from=cupy-donor /usr/local/lib/python3.12/dist-packages/cupyx /opt/glm53-venv/lib/python3.12/site-packages/cupyx
COPY --from=cupy-donor /usr/local/lib/python3.12/dist-packages/cupy_cuda13x-14.0.1.dist-info /opt/glm53-venv/lib/python3.12/site-packages/cupy_cuda13x-14.0.1.dist-info
COPY source-manifest.json /opt/glm53-runtime/official-lmcache-port-manifest.json
COPY --chmod=0555 verify_image.py /usr/local/bin/verify-glm53-official-lmcache-port

RUN test "$(sha256sum /opt/glm53-src/vllm/vllm/v1/kv_cache_interface.py | cut -d' ' -f1)" = \
      "72acc5ae3f61f7ecbebdb3a3a16b7c69c064d6fd7af23a1fcc3cf946bdaee952" \
 && test "$(sha256sum /opt/glm53-venv/lib/python3.12/site-packages/vllm/v1/kv_cache_interface.py | cut -d' ' -f1)" = \
      "9f4810a898f2c704382d431f75b67edb3bbb333375c1d3d09c85cbcf2adc1c43" \
 && test "$(/opt/glm53-venv/bin/python /usr/local/bin/patch-lmcache-padded-packed-stride \
      /opt/glm53-venv/lib/python3.12/site-packages)" = \
      "71f6e2a740a082955a59df3284fa13dc67d123d61268a3a71c986a4488477df4" \
 && test "$(/opt/glm53-venv/bin/python /usr/local/bin/patch-lmcache-slot-stride \
      /opt/glm53-venv/lib/python3.12/site-packages | tr '\n' ' ')" = \
      "lmcache/v1/gpu_connector/gpu_connectors.py=94b230d6ac7cb2fb1676a54a52dfdd322553180729e0eb812d9371d4a494a221 lmcache/v1/platform/torch_ops.py=5df72787a4ed23e126d260f0ad3fa753599866ef6ae41acf3e9777bcc14f859f " \
 && test "$(sha256sum /opt/glm53-venv/lib/python3.12/site-packages/lmcache/cuda_ops.cpython-312-x86_64-linux-gnu.so | cut -d' ' -f1)" = \
      "bf3bc464f058797d9930f1cc152eeb351081c098d0a1b8964eaa183085e9f844" \
 && /usr/local/bin/verify-glm53-official-lmcache-port --build-check

LABEL io.github.devinkuhn.glm53.official-lmcache.base-image-id="${BASE_IMAGE_ID}" \
      io.github.devinkuhn.glm53.official-lmcache.donor-image-id="${DONOR_IMAGE_ID}" \
      io.github.devinkuhn.glm53.cupy.distribution="cupy-cuda13x" \
      io.github.devinkuhn.glm53.cupy.version="14.0.1" \
      io.github.devinkuhn.glm53.cupy.record-sha256="6355efcea20303e5f73bb42c88e7bf9a42071d7210aa3e0cb023611840a240f5" \
      io.github.devinkuhn.glm53.cupy.tree-sha256="a48ea05a635a065ade9aa90ed01397b3b7c19957de0caa23470fcc6fdc82e081" \
      io.github.devinkuhn.glm53.official-lmcache.version="0.5.4" \
      io.github.devinkuhn.glm53.official-lmcache.otel-prometheus-exporter="0.65b0" \
      io.github.devinkuhn.glm53.mamba-unified.contract="connector-only-padded-page-view" \
      io.github.devinkuhn.glm53.mamba-unified.source-sha256="9f4810a898f2c704382d431f75b67edb3bbb333375c1d3d09c85cbcf2adc1c43" \
      io.github.devinkuhn.glm53.mamba-unified.workspace-sha256="72acc5ae3f61f7ecbebdb3a3a16b7c69c064d6fd7af23a1fcc3cf946bdaee952" \
      io.github.devinkuhn.glm53.mamba-unified.donor-view-source-sha256="1dd3dd2826a2cc73005e7baecb71c26de8d56285b35d780716ab11ffe0f8495b" \
      io.github.devinkuhn.glm53.lmcache-padded-packed.format="NL_X_NB_NH_BS_CS:12" \
      io.github.devinkuhn.glm53.lmcache-padded-packed.python-sha256="71f6e2a740a082955a59df3284fa13dc67d123d61268a3a71c986a4488477df4" \
      io.github.devinkuhn.glm53.lmcache-padded-packed.cuda-ops-sha256="0c9d1093843478eb8e5010509c694c17b75b5a0de1973dcb72087f4aaa9db937"
