# Validation

## Evidence boundary

This checkpoint separates three kinds of evidence:

1. The private D10 source checkpoint's static suite: **333 passed, 8 skipped**.
2. Native D10 runtime observations recorded below.
3. The independent public-export tests, which validate the curated source
   overlays and publication metadata without requiring the private fleet.

The 333/8 result was produced at source commit
`96598dc29401c1254e1c6702a2f0d773747d073a`; it is not claimed as a run from
this public export.

The curated public-export suite passes independently: **188 passed, 8
skipped**.

## Verified environment

- 4× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
- SM120, 96 GB per GPU
- NVIDIA driver 595.71.05
- amd64 Linux
- Docker 29.7.1
- CUDA runtime 13.0.1 from the final image environment

## Integrated D10 configuration

| Setting | Tested value |
|---|---|
| Tensor parallel | 4 |
| Decode context parallel | 4 |
| KV-cache interleave | 4 |
| Maximum model length | exactly 1,048,576 |
| Maximum sequences | 4 |
| Weights | official FP8, unchanged |
| Selective exclusions | BF16 exclusions preserved |
| Speculator | MTP3 |
| Attention / linear | B12X sparse MLA / B12X |
| MoE | Humming FP8 |
| All-reduce | B12X PCIe |
| Target graph | true FULL |
| Speculator graph | true FULL |
| LMCache | 0.5.4 |
| LMCache RAM tier | 48 GiB |
| LMCache transport | CUDA IPC, four registrations |

## Results

### Native graph smoke without LMCache

The true FULL target+speculator path passed a native smoke test and emitted
coherent raw output. This isolates graph functionality from LMCache startup,
but is not a throughput qualification.

### 3.0 GiB KV/rank short-serving profile

- 1,682,598 KV tokens
- 1.60× exact-1M token capacity
- short coherent output
- four LMCache mappings
- 401–440 MiB free per GPU before later stress
- later post-benchmark free VRAM fell to 29–70 MiB
- a 204,012-token cold prefill failed when GPU3, with about 144.81 MiB free,
  could not satisfy a 144 MiB DCP all-gather allocation

This profile is unsafe for general use and did not qualify long-context
serving.

### 2.75 GiB clean startup checkpoint

- 1,544,414 KV tokens
- 1.47× exact-1M token capacity
- health endpoint returned HTTP 200
- four LMCache mappings
- 665–704 MiB free per GPU before later stress

No long-context request was run for this profile. Startup, health, and mapping
evidence must not be interpreted as stable production qualification.

### D10 performance observation

The D10 benchmark is **invalidated for C1**: single-request decode regressed to
approximately 22 tok/s, while C2–C8 behavior differs sharply. It is retained
only as a diagnostic observation and is not a final performance claim or a
baseline suitable for comparison.

## LMCache qualification boundary

LMCache registration and four CUDA-IPC mappings succeeded. Cold store/reload
did not qualify:

- short requests emitted store errors;
- a separate 204,012-token cold-prefill request OOMed before LMCache stored
  anything; this was a profile headroom failure, not a store-path failure;
- therefore no claim is made about correct RAM offload or reload behavior.

## Limitation matrix

| Area | Status | Evidence / limitation |
|---|---|---|
| Community derivative | Experimental | Not official or recommended |
| C1 decode | Failed performance expectation | ~22 tok/s regression unresolved in D10 |
| C2–C8 decode | Behavior differs | Not directly comparable to C1 |
| D11 fixes | Excluded | This export ends at D10 |
| LMCache registration | Passed | Four GPU registrations/mappings |
| LMCache cold store/reload | Not qualified | Short-request store errors; no successful store/reload proof |
| 3.0 GiB short serving | Partial | Coherent short output, unsafe later VRAM |
| 3.0 GiB 204,012-token cold prefill | Failed | GPU3 had ~144.81 MiB free; 144 MiB DCP all-gather allocation failed before any LMCache store |
| 2.75 GiB startup/health | Passed | HTTP 200 and four mappings |
| 2.75 GiB long context | Not tested | No long request was attempted |
| C8 integrated true FULL | Not tested | Final integrated tests used `max_num_seqs=4` |
| NVFP4 KV on B12X MLA | Unsupported | Upstream support path rejects MLA |
| Optional Triton import | Nonfatal warning | Humming/B12X path continues |
| Public image pull | Unavailable | Public registry reference is Not published |

## Public-export verification

From the repository root:

```bash
python scripts/verify-public-checkpoint.py
python -m pytest -q
python -m compileall -q scripts tests docker/glm53-flash
bash -n examples/launch-d10.sh
git diff --check
```

The release verifier validates required files, JSON structure and SHA formats,
source references, private-string exclusions, and common secret patterns.
Image builds and four-GPU native tests require the immutable local image inputs
described in [BUILD.md](BUILD.md).
