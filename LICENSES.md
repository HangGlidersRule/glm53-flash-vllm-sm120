# Licensing and attribution

## Repository-wide license

Copyright (c) 2026 Devin Kuhn. All rights reserved. The files this repository
adds (scripts, build files, tests and documentation) are proprietary: no license
to use, copy, modify or distribute them is granted except under a separate
written agreement with Devin Kuhn. This does not replace or relax any upstream
license or model terms: the components below keep their own licenses.

## Upstream components

This checkpoint references or derives runtime code from:

- vLLM: <https://github.com/local-inference-lab/vllm>
- B12X: <https://github.com/local-inference-lab/b12x>
- FlashInfer: <https://github.com/voipmonitor/flashinfer>
- NVIDIA CUTLASS: <https://github.com/NVIDIA/cutlass>
- LMCache: <https://github.com/LMCache/LMCache>
- NVIDIA PyTorch container:
  <https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch>
- GLM-5.3 Flash model:
  <https://huggingface.co/zai-org/GLM-5.3-Flash>

Consult the license file and terms at each exact pinned source revision. This
document deliberately does not infer a license from a project name or from a
different revision.

## Vendored payload

`docker/glm53-flash/official-lmcache-port/payload/` originated from the
LMCache 0.5.4 donor integration. The source manifest identifies LMCache commit
`3e11b8ed191631e6f098b8038235823f1a410b24` for the rebuilt CUDA operations
and records hashes for copied and modified files.

The payload also contains distribution metadata and license notices for
included Python distributions where they were present in the donor. Preserve
those notices when redistributing a built artifact. Native binaries and copied
packages remain subject to their upstream terms.

## Model and container terms

Model weights are not included in this repository and were not modified by
the derivative. Users must obtain revision
`3f1971b7b5f7a528c9c4ef6212c8785298a8c24a` under the model publisher's
applicable terms.

The NGC ancestor and NVIDIA CUDA/PyTorch components are subject to NVIDIA's
container and software terms. A source-code license does not grant permission
to redistribute the ancestor image or model weights.

## Redistribution checklist

- Verify every upstream license at the pinned revision.
- Preserve copyright, attribution, and license notices.
- Confirm rights to redistribute any native extension or container layer.
- Keep model weights outside this repository unless their terms explicitly
  permit redistribution.
- Resolve the repository-wide license before treating this as an openly
  licensed aggregate work.
