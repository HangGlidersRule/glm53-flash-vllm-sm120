# Required Image Thread: GLM-5.3 Flash vLLM SM120 D10

## Image name

`devinkuhn/glm53-flash-vllm-sm120`

## Status

Experimental community derivative. It is not official, recommended, or
production-qualified.

## Dedicated support-thread link

`UNKNOWN — needs verification`

## Maintainer and support

- Support owner: Devin Kuhn
- Issue tracker:
  <https://github.com/devinkuhn/glm53-flash-vllm-sm120/issues>
- Security reports: follow [SECURITY.md](SECURITY.md)

## Image availability

- Public registry reference: **Not published**
- Verified local immutable image ID:
  `sha256:3d4b98348b854f1f9cc4391bf81bcd05ea8f7dceb32c3abccd7fb88906263a35`
- Root runtime image ID:
  `sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883`

The image IDs above are local Docker content identities, not pullable image
references.

## Source and model

- Public checkpoint source: D10 export from
  `96598dc29401c1254e1c6702a2f0d773747d073a`
- Official model revision:
  `3f1971b7b5f7a528c9c4ef6212c8785298a8c24a`
- Weight status: official FP8 weights unchanged
- Selective BF16 exclusions: preserved by the source overlay

## What this image changes

- Rebuilds pinned vLLM, B12X, FlashInfer, and CUTLASS sources for SM120.
- Adds selective-FP8, sparse-workspace, linear fallback, cache-seqlens, and
  MTP/B12X overlays.
- Integrates LMCache 0.5.4 donor code, padded packed-stride handling,
  engine-driven hybrid groups, eviction backpressure, and cuMem CUDA IPC.
- Adds DCP4/interleave-4 physical layout geometry.
- Uses fixed-address GDN and pooled-selector metadata arenas.
- Gates and dispatches true FULL graphs by target execution branch.
- Resolves the final LMCache Mamba validator ABI against physical geometry.

## Tested hardware and runtime

- 4× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (SM120, 96 GB)
- NVIDIA driver 595.71.05
- amd64 Linux
- Docker 29.7.1
- CUDA runtime 13.0.1 from the final image environment

## Tested configuration

- Tensor parallel: 4
- Decode context parallel: 4
- KV-cache interleave: 4
- Exact maximum model length: 1,048,576
- Maximum sequences in final integrated tests: 4
- Speculation: MTP3
- Attention/linear: B12X sparse MLA and B12X linear
- MoE: Humming FP8
- PCIe all-reduce: B12X
- Graphs: true FULL for target and speculator
- LMCache: 0.5.4, 48 GiB RAM tier, CUDA IPC, four registrations

## Validation summary

- Source D10 static suite: 333 passed, 8 skipped.
- Native no-LMCache true FULL target+speculator smoke: passed with coherent raw
  output.
- 3.0 GiB KV/rank short-serving profile: 1,682,598 KV tokens (1.60× exact-1M
  capacity), coherent short output, four mappings, and 401–440 MiB free/GPU
  before later stress.
- 2.75 GiB clean startup profile: 1,544,414 KV tokens (1.47× exact-1M
  capacity), endpoint health 200, four mappings, and 665–704 MiB free/GPU
  before later stress.

These are validation observations, not final performance claims.

## Known issues and limitations

- D10 single-request C1 decode is approximately 22 tok/s and remains
  regressed. C2–C8 results differ sharply, so the D10 benchmark is invalidated
  for C1 and is not a performance baseline.
- D11 work is not included.
- LMCache cold store/reload is not qualified. Short requests emitted store
  errors. A separate 204,012-token cold-prefill test failed before LMCache
  stored anything; this was a transient-headroom failure, not a store-path
  failure.
- The 3.0 GiB profile fell to an unsafe 29–70 MiB free VRAM after benchmarking.
  In the 204,012-token cold-prefill test, GPU3 reported about 144.81 MiB free
  and then failed a 144 MiB DCP all-gather allocation. LMCache stored zero
  bytes. This does not establish a general 204k model limit.
- The 2.75 GiB profile was not tested with a long-context request.
- Integrated C8 / `max_num_seqs=8` true FULL operation was not tested.
- NVFP4 KV is unsupported on the custom B12X GLM sparse-MLA backend. Upstream
  vLLM PR #40177 supports NVFP4 only through FlashInfer TRTLLM and rejects MLA.
- The optional `triton_kernels.matmul_ogs` import warning is nonfatal on the
  Humming/B12X path.
- The public registry image is not published.

## Launch example

See [`examples/launch-d10.sh`](examples/launch-d10.sh). Model and LMCache paths
are supplied through environment variables. Unqualified profiles are opt-in.

## Reproduction

See [BUILD.md](BUILD.md) for digest-pinned source and image prerequisites and
[PROVENANCE.md](PROVENANCE.md) for the full chain.

## Publication checklist

- [x] Experimental/community status is prominent.
- [x] Exact source checkpoint and component commits are recorded.
- [x] Official model revision and unchanged-weight status are recorded.
- [x] Local immutable image ID is recorded as a local identity only.
- [x] Public registry reference is stated as Not published.
- [x] Hardware, runtime, and tested D10 configuration are recorded.
- [x] C1 regression and all known LMCache/VRAM limitations are prominent.
- [x] Public-export tests and mechanical release verifier are included.
- [x] Generic launch example avoids private paths and hosts.
- [x] Issue tracker location is recorded.
- [ ] Public registry image has been published.
- [ ] Dedicated Discord support thread exists and its link is verified.
- [ ] LMCache cold store/reload has been qualified.
- [ ] Long context has been qualified on the 2.75 GiB profile.
- [ ] Integrated C8 true FULL operation has been tested.
- [ ] Repository-wide license choice has been confirmed.
