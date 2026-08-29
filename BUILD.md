# Build

## Scope

The reproducible public path builds the D10 consolidation from the immutable
root runtime and the source overlays in this repository. The root runtime was
itself derived from the exact NGC/component pins below. Some historical
intermediate images were never published; where a local input cannot be
obtained publicly, availability is explicitly unknown.

## Prerequisites

- amd64 Linux
- Docker with BuildKit
- NVIDIA Container Toolkit for GPU verification
- four SM120 GPUs for the native qualification commands
- Python 3.12 and pytest for source-only verification
- model and cache directories supplied by the operator

No build or launch script pushes an image or mutates an external service.

## Immutable inputs

```text
NGC ancestor:
nvcr.io/nvidia/pytorch@sha256:957c0efe3102b45e5b430625b64b3fe131c49013729af0c34f5c71e906d3cf77

D10 root runtime image ID:
sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883

Expected final local image ID:
sha256:3d4b98348b854f1f9cc4391bf81bcd05ea8f7dceb32c3abccd7fb88906263a35
```

The public registry reference is **Not published**. Whether the NGC ancestor
can be pulled without an authenticated NGC entitlement is
**UNKNOWN — needs verification**. If it cannot, load a legally obtained local
copy whose ID/digest matches the value above.

The D10 root runtime is also not a registry reference. Supply it locally, for
example by loading an archive from an authorized source, then verify it:

```bash
export ROOTFS_BASE_IMAGE=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883
test "$(docker image inspect "$ROOTFS_BASE_IMAGE" --format '{{.Id}}')" = \
  "sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883"
test "$(docker image inspect "$ROOTFS_BASE_IMAGE" --format '{{.Architecture}}')" = amd64
```

## Component source build

`docker/glm53-flash/b12x-owned/Dockerfile` starts from the exact NGC digest,
clones and verifies:

- vLLM `479f2eef391516a6e5aedafc5783867b6b77ade9`
- B12X `2fcf23a0ce269be27b2e03fece73d46e90e6aeea`
- FlashInfer `1ac6942776b383c6b03c7a5805a22e72a3e3349f`
- CUTLASS `6c65a175668952f09bcbf66cb97a8de1b734b4a0`

Build it with a generic local tag:

```bash
export IMAGE_TAG=glm53-sm120-b12x:local
docker/glm53-flash/b12x-owned/build.sh
```

Then apply the cache-seqlens and MTP/B12X overlays with their respective
`build.sh` scripts after assigning the expected base tag locally. Each script
checks the immutable input image ID before building.

The LMCache integration records a 0.5.4 donor source commit of
`3e11b8ed191631e6f098b8038235823f1a410b24`. Its manifest and payload are under
`docker/glm53-flash/official-lmcache-port/`. The build stages verify the donor
payload, native extension hashes, padded physical stride, hybrid groups,
backpressure, and cuMem CUDA IPC.

The complete historical root-runtime reconstruction requires local immutable
intermediate image IDs recorded by those scripts. Public availability of those
intermediates is **UNKNOWN — needs verification**. Do not substitute
same-named mutable tags. If they are unavailable, use the exact D10 root
runtime input and build the public D10 consolidation directly.

## Build the D10 consolidation

```bash
export ROOTFS_BASE_IMAGE=sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883
export IMAGE_TAG=glm53-flash-vllm-sm120:d10-local
docker/glm53-flash/capability-gate-overlay/build.sh
```

This applies the D10 overlays from the repository to the immutable root
filesystem, runs the in-image source verifier, and leaves the image only in
the local Docker store.

## Verify the result

```bash
docker image inspect "$IMAGE_TAG" --format \
  'ID={{.Id}} ARCH={{.Architecture}} PHASE={{index .Config.Labels "io.github.devinkuhn.glm53.phase"}}'

docker run --rm --network=none --platform linux/amd64 \
  --entrypoint /usr/local/bin/verify-glm53-capability-gate \
  "$IMAGE_TAG"

python scripts/verify-public-checkpoint.py
python -m pytest -q
```

An identical build from identical local inputs is expected to produce the
recorded final local ID, but BuildKit/version metadata can affect image config
identity. Source hashes and image labels are the required independent checks;
do not retag an unmatched image as if it were the recorded artifact.

## Launch paths

The model and cache paths are external data and are not part of this
repository:

```bash
export MODEL_PATH=/path/to/model/revision-3f1971b7b5f7a528c9c4ef6212c8785298a8c24a
export LMCACHE_LOCAL_CPU=true
export LMCACHE_MAX_LOCAL_CPU_SIZE=48
export LMCACHE_CUMEM_BROKER_DIR=/path/to/shared/broker
bash examples/launch-d10.sh --render-argv
```

Review the rendered command before running it. See [VALIDATION.md](VALIDATION.md)
for the unqualified profiles and known OOM boundary.
