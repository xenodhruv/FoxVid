# Roadmap

**FV-014 · LTX image-to-video implemented, live run pending.** `generate --model ltx-video-2b-distilled --image` is wired to the private input and the pinned native pipeline. The worker ran end to end offline at 576 × 384 × 49 with tiny random weights. Neon's package passed the mounted CPU preflight and is registered. Image-to-video stays unverified until one T4 render succeeds.

**FV-012 · Private image transport live verified on CPU.** Kaggle does not preserve the dataset version pin. Mounted SHA-256 verification enforces the binding. LTX public redistribution stays blocked (see [Models](MODELS.md#publication-contract-for-neon)). TPU scheduling is a critical unresolved blocker under separate provider escalation.

| Mission | Status | Evidence or acceptance |
| --- | --- | --- |
| CPU transport and legacy cleanup | Live verified | Retrieved the transport result. The owner verified that the legacy notebooks were removed. |
| Single-notebook lifecycle and public package wiring | Live verified | Reused the managed notebook for CPU preflight version 2, retrieved its report, and verified that Kaggle still returned a distinct status for version 1. |
| Publish the first compatible public package | Published, owner verified | The owner confirmed signed-out access, Apache-2.0 attribution, and cleanup of the publishing session and token. Local inspection confirmed 19 publication manifest entries and 28,928,887,859 serving bytes. |
| Verify the mounted public package and promote it | Complete | Kaggle's Python failed at `ensurepip` in v1. V2 passed with the isolated worker installed through Kaggle's base pip. All 19 files matched the publication manifest, and the exact handle is in the registry. |
| Retrieve the first GPU render | Live verified | Managed notebook v3 completed on T4. The worker ran all 12 denoising steps. FFmpeg independently decoded all 17 frames of the retrieved MP4. Timings, peak memory and quota are in the benchmark. |
| Validate a usable T4 render profile | Live verified | Managed notebook v4 produced a coherent cat-and-garden clip at 832 × 480. Evidence covers one prompt and seed. The benchmark records attention, latent checks, phase timings and quota. |
| Private image input transport | Live verified (CPU, synthetic) | Notebook v8 mounted a private per-job dataset, verified both files by SHA-256 and returned the report. Cleanup deleted the dataset, and the owner inventory confirmed it. Kaggle stored the attachment without its version pin. [Evidence](BENCHMARKS.md#private-image-transport) |
| LTX-Video 2B distilled image-to-video | Package CPU preflight verified; GPU render pending | Native two-pass first-frame adapter on two T4s. Notebook v9 verified every serving hash of the registered package. Image-to-video stays unverified until the T4 render succeeds. [Evidence](BENCHMARKS.md#ltx-package-cpu-preflight) |
| TPU allocation | Critical blocker | [The post-verification run stalled before execution](BENCHMARKS.md#post-verification-scheduled-control). Ask Kaggle to inspect scheduler placement before requesting another hardware test. |

## Proposed order for future contracts

1. Clear the [LTX publication gates](MODELS.md#publication-contract-for-neon) or select an authorized distribution route. Keep Wan 2.2 TI2V 5B as the alternative.
2. Confirm Kaggle's retention terms for deleted private datasets before using real artwork.
3. Validate a single keyframe against the artwork benchmark. Evaluate first/last and intermediate anchors separately.
4. Bound multi-clip jobs and measure warm throughput. Evaluate stronger models against the same quality and cost criteria.

## Optimization backlog

- Compare split GPU encoder/renderer placement with independent work on both T4s. Separate loading from encoding and measure peak RAM and VRAM.
- Evaluate distillation, hardware-specific quantization, fewer steps, efficient attention, VAE decoding and compiled graph reuse with visual checks.
- Compare cold and warm runs, independent seeds, model reuse, bounded batches and partial-result recovery. Test native timing and anime frame holds.
- After allocation evidence, evaluate mounted weights, TorchTPU and JAX/Vidax compatibility, tensor and sequence parallelism, compile cost and quality.

[Publication plan](MODELS.md) · [Benchmark record](BENCHMARKS.md)
