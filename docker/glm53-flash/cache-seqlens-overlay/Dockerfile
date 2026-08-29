# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE=glm53-official-fp8-performance:479f2ee-b12x2fcf23a
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-euxo", "pipefail", "-c"]

COPY --chmod=0555 patch_vllm_cache_seqlens.py /usr/local/bin/patch-glm53-cache-seqlens
COPY --chmod=0555 patch_vllm_profile_workspace.py /usr/local/bin/patch-glm53-profile-workspace
COPY --chmod=0555 verify_image.py /usr/local/bin/verify-glm53-cache-seqlens
COPY --chmod=0555 serve-official-fp8 /usr/local/bin/serve-glm53-official-fp8
COPY source-manifest.json /opt/glm53-cache-seqlens/source-manifest.json

RUN test "$(python /usr/local/bin/patch-glm53-cache-seqlens /opt/glm53-src/vllm)" = \
      "4655446f06df11fb8c66c6fc979b8c60e5165195182e1d59ad08d99c7b77f5c4" \
 && test "$(python /usr/local/bin/patch-glm53-cache-seqlens \
      "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')")" = \
      "4655446f06df11fb8c66c6fc979b8c60e5165195182e1d59ad08d99c7b77f5c4" \
 && test "$(python /usr/local/bin/patch-glm53-profile-workspace /opt/glm53-src/vllm)" = \
      "85424c6662cf7e73e7f7d002216f3f897d1c7eb88f3d3e2056e7ed2ad9bc1ecf" \
 && test "$(python /usr/local/bin/patch-glm53-profile-workspace \
      "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')")" = \
      "85424c6662cf7e73e7f7d002216f3f897d1c7eb88f3d3e2056e7ed2ad9bc1ecf" \
 && /usr/local/bin/verify-glm53-cache-seqlens --skip-labels

LABEL io.github.devinkuhn.glm53.cache-seqlens.base-image-id="sha256:32c3cdc917d649fad0877c3bc96828df1fd00579e3c07ec27ac6b2427476beff" \
      io.github.devinkuhn.glm53.cache-seqlens.contract="request-rows-max-8" \
      io.github.devinkuhn.glm53.cache-seqlens.patch-sha256="0a3779388cc5d3e404249d74b7794f68332c05662ce01bfc61437818da4e8c6c" \
      io.github.devinkuhn.glm53.cache-seqlens.source-before-sha256="519d592b8732c05d974b5d5fe03d06d003015732b71173b198b9f71934d83914" \
      io.github.devinkuhn.glm53.cache-seqlens.source-after-sha256="4655446f06df11fb8c66c6fc979b8c60e5165195182e1d59ad08d99c7b77f5c4" \
      io.github.devinkuhn.glm53.profile-workspace.contract="no-full-logits-reservation" \
      io.github.devinkuhn.glm53.profile-workspace.patch-sha256="dfdc9b9de8105ddb8ec5f380387fcee8559d667f3879932900aca44822c11103" \
      io.github.devinkuhn.glm53.profile-workspace.source-before-sha256="ea8bdd2bd23f61811001a879623218f4a6c678f1e566946f1d6098d3e01f688d" \
      io.github.devinkuhn.glm53.profile-workspace.source-after-sha256="85424c6662cf7e73e7f7d002216f3f897d1c7eb88f3d3e2056e7ed2ad9bc1ecf"
