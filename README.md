# GLM-5.3 Flash vLLM SM120 checkpoint

> **Experimental community derivative — not official, not recommended for
> production, and not a stable performance release.**

This repository is a sanitized source and provenance checkpoint for
`devinkuhn/glm53-flash-vllm-sm120`. It captures the D10 build overlays used to
run unchanged official GLM-5.3 Flash FP8 weights on four SM120 GPUs with vLLM,
B12X, Humming MoE, MTP3, true FULL target/speculator CUDA graphs, and an
experimental LMCache 0.5.4 CUDA-IPC integration.

The container image is **not published**. The verified local immutable image ID
is `sha256:3d4b98348b854f1f9cc4391bf81bcd05ea8f7dceb32c3abccd7fb88906263a35`;
this is a local Docker image ID, not a pullable registry reference. The public
registry reference is **Not published**.

## Identities

- Source checkpoint: `96598dc29401c1254e1c6702a2f0d773747d073a`
- Root runtime image ID:
  `sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883`
- NGC ancestor:
  `nvcr.io/nvidia/pytorch@sha256:957c0efe3102b45e5b430625b64b3fe131c49013729af0c34f5c71e906d3cf77`
- Official model revision:
  `3f1971b7b5f7a528c9c4ef6212c8785298a8c24a` (weights unchanged)

## Status

D10 static source tests passed at the private source checkpoint (333 passed,
8 skipped). This public export has its own independent curated tests; run them
as described in [VALIDATION.md](VALIDATION.md).

The tested integrated recipe was TP4/DCP4/interleave 4, exact max model length
1,048,576, MTP3, Humming FP8 MoE, B12X sparse MLA/linear and PCIe all-reduce,
true FULL target/speculator graphs, and LMCache 0.5.4 with a 48 GiB RAM tier
and four CUDA-IPC registrations. This does **not** establish production
stability or long-context qualification.

## Important limitations

- D10 has an unresolved single-request decode regression of about 22 tok/s;
  C2–C8 behavior differs sharply. D11 work is intentionally absent.
- LMCache cold store/reload is not qualified. Successful registration and
  mapping do not prove RAM offload correctness.
- The integrated 3.0 GiB KV/rank profile failed a 204,012-token cold prefill:
  GPU3 had about 144.81 MiB free when a 144 MiB DCP all-gather allocation
  failed. LMCache had stored zero bytes. This is a profile headroom failure,
  not an LMCache store-path defect or a general 204k model limit. The 2.75 GiB
  profile has only clean startup/health/mapping evidence; long context was not
  tested.
- C8 (`max_num_seqs=8`) with integrated true FULL graphs was not tested.
- NVFP4 KV is unsupported by this custom B12X sparse-MLA backend.

See [VALIDATION.md](VALIDATION.md) for the complete limitation matrix.

## Navigation

- [BUILD.md](BUILD.md) — reproducible source/build sequence
- [PROVENANCE.md](PROVENANCE.md) — component, image, and commit chain
- [VALIDATION.md](VALIDATION.md) — exact evidence and non-claims
- [SUPPORT_THREAD.md](SUPPORT_THREAD.md) — publication/support checklist
- [LICENSES.md](LICENSES.md) — upstream attribution and obligations
- [`checkpoint.json`](checkpoint.json) — machine-readable checkpoint record
- [`examples/launch-d10.sh`](examples/launch-d10.sh) — generic launch example

Before sharing a change, run:

```bash
python scripts/verify-public-checkpoint.py
python -m pytest -q
```
