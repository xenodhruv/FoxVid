# Project closure

Active development ended in December 2026. FoxVid validated single-notebook orchestration, versioned model mounts, and dual-T4 image-conditioned batches. The project did not achieve repeatable anime-quality motion, affordable turnaround, or reliable TPU availability. The engineering milestones and backlog below are retained for review.

**FV-019 · Historical MiniMax H3 feasibility study.** The proposed dual-T4 FL2VA adapter reached offline prototype testing. FoxVid did not run H3 on accelerators or verify deployment authorization. [H3 research](MODELS.md#minimax-h3-research)

**FV-016 · Keyframe control and warm batches live verified.** `generate --end/--keyframe` and `batch` rendered three clips of owner-approved anime stills in one job (notebook v13). Keyframes keep identity: start-only drifted off-model, start+end invented in-between motion, start+middle+end was best but its blink partly cross-fades. Warm clips take about 50 s after a 142 s cold load. [Evidence](BENCHMARKS.md#keyframe-control-and-warm-batch)

**FV-014 · First LTX image-to-video clip delivered.** `generate --model ltx-video-2b-distilled --image` rendered a coherent 2 s clip from a synthetic keyframe on two T4s (notebook v12). Prompt adherence (no full blink, a stronger mouth motion than asked) and slight eye-detail drift remain. Real artwork waits on Kaggle's retention terms.

**FV-012 · Private image transport live verified on CPU.** Kaggle does not preserve the dataset version pin. Mounted SHA-256 verification enforces the binding. The later published LTX package has unresolved distribution questions (see [Models](MODELS.md#hosted-package-closure-review)). TPU allocation remains unverified.

| Mission | Status | Evidence or acceptance |
| --- | --- | --- |
| CPU transport and legacy cleanup | Live verified | Retrieved the transport result. The owner verified that the legacy notebooks were removed. |
| Single-notebook lifecycle and public package wiring | Live verified | Reused the managed notebook for CPU preflight version 2, retrieved its report, and verified that Kaggle still returned a distinct status for version 1. |
| Publish the first compatible public package | Published, owner verified | The owner confirmed signed-out access, Apache-2.0 attribution, and cleanup of the publishing session and token. Local inspection confirmed 19 publication manifest entries and 28,928,887,859 serving bytes. |
| Verify the mounted public package and promote it | Complete | Kaggle's Python failed at `ensurepip` in v1. V2 passed with the isolated worker installed through Kaggle's base pip. All 19 files matched the publication manifest, and the exact handle is in the registry. |
| Retrieve the first GPU render | Live verified | Managed notebook v3 completed on T4. The worker ran all 12 denoising steps. FFmpeg independently decoded all 17 frames of the retrieved MP4. Timings, peak memory and quota are in the benchmark. |
| Validate a usable T4 render profile | Live verified | Managed notebook v4 produced a coherent cat-and-garden clip at 832 × 480. Evidence covers one prompt and seed. The benchmark records attention, latent checks, phase timings and quota. |
| Private image input transport | Live verified (CPU, synthetic) | Notebook v8 mounted a private per-job dataset, verified both files by SHA-256 and returned the report. Cleanup deleted the dataset, and the owner inventory confirmed it. Kaggle stored the attachment without its version pin. [Evidence](BENCHMARKS.md#private-image-transport) |
| LTX-Video 2B distilled image-to-video | Live verified (T4 ×2, synthetic keyframe) | Notebook v12 animated a synthetic anime keyframe into a 49-frame 576 × 384 MP4 with stable identity, colours and visible motion. v10 and v11 failed on an offload setting and a decode OOM, both fixed. [Evidence](BENCHMARKS.md#first-ltx-image-to-video-clip) |
| Keyframe conditioning and warm batch | Live verified (T4 ×2, 3 clips, owner-approved stills) | Notebook v13: first, first-last and three-keyframe clips, all inputs hash-verified, per-stage timings, partial-recovery path, dataset deleted. Quality not yet production. [Evidence](BENCHMARKS.md#keyframe-control-and-warm-batch) |
| TPU allocation | Unresolved at closure | [The post-verification run stalled before execution](BENCHMARKS.md#post-verification-scheduled-control). No TPU computation was verified. |

## Unexecuted follow-up proposals

1. Clear the [LTX publication gates](MODELS.md#publication-contract-for-neon) or select an authorized distribution route. Keep Wan 2.2 TI2V 5B as the alternative.
2. Confirm Kaggle's retention terms for deleted private datasets before using real artwork.
3. Test denser keyframes (every 12 frames) on LTX 2B with the same set. If the in-betweens still cross-fade, evaluate a stronger first/last-frame model (LTX-Video 13B or Wan 2.1 FLF2V 14B), which needs more than one 16 GB T4.
4. Decode on the second T4 after T5 is freed to remove per-clip host transfers and restore `cuda:0` headroom.

## Historical optimization backlog

- Compare split GPU encoder/renderer placement with independent work on both T4s. Separate loading from encoding and measure peak RAM and VRAM.
- Evaluate distillation, hardware-specific quantization, fewer steps, efficient attention, VAE decoding and compiled graph reuse with visual checks.
- Compare cold and warm runs, independent seeds, model reuse, bounded batches and partial-result recovery. Test native timing and anime frame holds.
- After allocation evidence, evaluate mounted weights, TorchTPU and JAX/Vidax compatibility, tensor and sequence parallelism, compile cost and quality.

[Publication plan](MODELS.md) · [Benchmark record](BENCHMARKS.md)
