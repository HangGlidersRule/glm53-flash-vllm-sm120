# Provenance

## Checkpoint identity

- Source checkpoint:
  `96598dc29401c1254e1c6702a2f0d773747d073a`
- Verified local D10 image ID:
  `sha256:3d4b98348b854f1f9cc4391bf81bcd05ea8f7dceb32c3abccd7fb88906263a35`
- Public registry reference: **Not published**
- D10 consolidation root runtime image ID:
  `sha256:9730a320ca290a4fc534de0650b5f509fd969d690e2344987b4f08cfd9ffa883`
- NGC ancestor:
  `nvcr.io/nvidia/pytorch@sha256:957c0efe3102b45e5b430625b64b3fe131c49013729af0c34f5c71e906d3cf77`

Local image IDs are content identities in the source environment and are not
registry references.

## Source components

| Component | Repository | Commit | Version |
|---|---|---|---|
| vLLM | <https://github.com/local-inference-lab/vllm.git> | `479f2eef391516a6e5aedafc5783867b6b77ade9` | `0.1.dev0+glm53.fp8perf.479f2ee` |
| B12X | <https://github.com/local-inference-lab/b12x.git> | `2fcf23a0ce269be27b2e03fece73d46e90e6aeea` | `1.3.0` |
| FlashInfer | <https://github.com/voipmonitor/flashinfer.git> | `1ac6942776b383c6b03c7a5805a22e72a3e3349f` | `0.6.18+cu133` |
| CUTLASS | <https://github.com/NVIDIA/cutlass.git> | `6c65a175668952f09bcbf66cb97a8de1b734b4a0` | `4.6.2` |
| LMCache | <https://github.com/LMCache/LMCache.git> | `3e11b8ed191631e6f098b8038235823f1a410b24` | `0.5.4` |

The official model revision is
`3f1971b7b5f7a528c9c4ef6212c8785298a8c24a`. Its FP8 weight files are
unchanged; this checkpoint changes runtime sources and integration behavior,
not model weights.

The source manifests also pin upstream Git tree IDs and per-file SHA-256
values. Those values are verified during image construction.

## Build lineage

The NGC ancestor supplies the original CUDA/PyTorch environment. The
`b12x-owned` stage builds the exact vLLM, B12X, FlashInfer, and CUTLASS source
pins and applies the CUTLASS, sparse-workspace, selective-FP8, and linear
fallback overlays. Subsequent source overlays add cache-seqlens and MTP/B12X
integration.

LMCache 0.5.4 is a pinned donor payload. The repository records its modified
Python sources, native extension identity, odd packed-width and physical-slot
stride patches, hybrid engine-driven groups, bounded eviction/backpressure,
and cuMem POSIX-FD/SCM_RIGHTS CUDA-IPC broker. The consolidated root runtime
used by D10 is the context-preserving cuMem image identified above.

D10 then reconstructs the final filesystem from the immutable root runtime
and applies the committed overlays in order: truthful graph dispatch,
fixed-address GDN metadata, fixed-address pooled selector, DCP layout,
capability/capacity gating, branch-specialized FULL graph dispatch, and the
LMCache validator ABI correction.

Some intermediate images are only local immutable inputs. Their names in
build scripts are convenience tags; their `sha256:` IDs are authoritative.

## Derivative commit chain

The following first-parent chain is the complete derivative sequence requested
from the context-preserving root commit through D10, oldest first:

| Phase | Commit | Subject |
|---|---|---|
| Root | `56965f899aeed615628689b559ffbb16083a8fbb` | preserve CUDA contexts across LMCache unregister |
| A0 | `5126fb6169baf79c51f1e4c37f2cbb50d30f8ea4` | preserve GDN full-graph fail-closed gate |
| A1 | `426bd7dbb4104d79a22efb7b4843d734d505983a` | record native full-graph rejection |
| A2 | `621c3a65266169d1b875185ad58f0b72f378f3c1` | rebuild GLM draft metadata under DCP |
| A3 | `e0f8f9df3d8b3126121994cf6975eea7796b8e53` | reject GLM prefills from decode graphs |
| A | `eb3971030beddb86deccdb0b3cb6e1d0c87d2349` | route GLM prefills through piecewise graphs |
| B | `95e853337ea5f98bbb6de7889d7c033f67254482` | stabilize GDN metadata addresses |
| C | `9c9d73c7f52d80ccd7b054116690cc7b494bee2c` | stabilize pooled selector graph replay |
| C.5 | `65e98778120cc13fbb796d2b4a72b4a6aec0ba49` | align LMCache DCP cache geometry |
| D1 | `bbf1efb4efc869c444345227a705b9a73b50e280` | gate GLM mixed FULL graphs |
| D2a | `e5c0a705451c2ff7b2817e29e8c49716d915a698` | honor GLM full-graph capture capacity |
| D2 | `e83f736845055e88f1b4cfa87bb820bcc0fc5b6f` | size KDA for full graph capture |
| D3 | `3d39898553c0b12126c41a6a5795b86f95a2a342` | separate KDA plan and live capacity |
| D4 | `719313f8be998770e46e426778aed329b9fdd1e4` | gate diagnostic target-only FULL graphs |
| D5a | `3c4e5b1753a9c2df32b42d6b37045ef17c6cf93e` | reuse precomputed KDA chunk metadata |
| D5 | `42aee72960603086cf356791551af9a04268993c` | thread precomputed KDA chunk offsets |
| D6 | `520aa0cabc277b0f1d3fd21249d7649c159c36c0` | isolate GLM speculator graphs diagnostically |
| D7a | `cc1cb5da803c08e47e3ac20ee039e73671280de3` | instrument GLM full graph replay |
| D7 | `9df7bc53c3a17cf2fc686a9d6def7d31e3d92d15` | make GLM replay checkpoints unambiguous |
| D8 | `51aef6d836b6afac87f6aefd856a088d3b0434d5` | instrument GLM capture/replay contract |
| D9 | `35270136100b16813dec4125fa96e192bd79d09a` | specialize GLM FULL graphs by execution branch |
| D10 | `96598dc29401c1254e1c6702a2f0d773747d073a` | align LMCache Mamba validator ABI |

Commit subjects are normalized descriptions of the committed source history.
D11 exact-decode work is not part of this repository.
