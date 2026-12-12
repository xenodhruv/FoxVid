# Roadmap

**Active contract · FV-006 · Reconciliation, awaiting review.** Audit the five commits through `e89fd58`, reconcile notebook history and preserve the verified GPU path. Read-only provider checks and offline regression tests only. Manager review and owner approval precede merge. No follow-on work is authorized.

| Mission | Status | Evidence or acceptance |
| --- | --- | --- |
| CPU transport and legacy cleanup | Live verified | Retrieved the transport result. The owner verified that the legacy notebooks were removed. |
| Single-notebook lifecycle and public package wiring | Live verified | Reused the managed notebook for CPU preflight version 2, retrieved its report, and verified that Kaggle still returned a distinct status for version 1. |
| Publish the first compatible public package | Published, owner verified | The owner confirmed signed-out access, Apache-2.0 attribution, and cleanup of the publishing session and token. Local inspection confirmed 19 publication manifest entries and 28,928,887,859 serving bytes. |
| Verify the mounted public package and promote it | Complete | Kaggle's Python failed at `ensurepip` in v1. V2 passed with the isolated worker installed through Kaggle's base pip. All 19 files matched the publication manifest, and the exact handle is in the registry. |
| Retrieve the first GPU render | Live verified | Managed notebook v3 completed on T4. The worker ran all 12 denoising steps. FFmpeg independently decoded all 17 frames of the retrieved MP4. Timings, peak memory and quota are in the benchmark. |
| Validate a usable T4 render profile | Live verified | Managed notebook v4 produced a coherent cat-and-garden clip at 832 × 480. Evidence covers one prompt and seed. The benchmark records attention, latent checks, phase timings and quota. |
| TPU allocation | Blocked | [Three CPU-only reports](BENCHMARKS.md#allocation-evidence). No TPU inference or hardware validation. |

## Proposed order after review

1. Resolve the [candidate's distribution and hardware gates](MODELS.md#image-conditioning-candidate). Prove private image transfer, recovery and cleanup with synthetic input on CPU before using artwork.
2. Validate a single keyframe against the artwork benchmark. Then evaluate first/last and intermediate anchors separately.
3. Bound multi-clip jobs and measure warm throughput. Evaluate stronger models against the same quality and cost criteria.

TPU work is parked independently. The sole proposed control needs explicit approval. Start one editor v5e-8 session on the existing temporary resource if supported, with quota available and no competing session. Stop within five minutes, even on failure. Use preinstalled JAX only. Require eight distinct TPU devices of the expected kind and a synchronized BF16 matrix product with a checked cross-device sum. Success establishes interactive access and narrows the issue to batch delivery. CPU-only leaves allocation blocked. Missing runtime, partial devices or bad arithmetic leave validation incomplete. Stop the session and confirm idle in every case.

## Optimization backlog

- Compare split GPU encoder/renderer placement with independent work on both T4s. Separate loading from encoding and measure peak RAM and VRAM.
- Evaluate hardware-specific quantization, fewer steps, efficient attention, VAE decoding and compiled graph reuse with visual checks.
- Compare cold and warm runs, independent seeds, model reuse, bounded batches and partial-result recovery. Test native timing and anime frame holds.
- After allocation evidence, evaluate mounted weights, TorchTPU and JAX/Vidax compatibility, tensor and sequence parallelism, compile cost and quality.

[Publication plan](MODELS.md) · [Benchmark record](BENCHMARKS.md)
