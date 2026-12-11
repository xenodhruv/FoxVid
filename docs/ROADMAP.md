# Roadmap

| Mission | Status | Evidence or acceptance |
| --- | --- | --- |
| CPU transport and legacy cleanup | Live verified | Retrieved the transport result. The owner verified that the legacy notebooks were removed. |
| Single-notebook lifecycle and public package wiring | Live verified | Reused the managed notebook for CPU preflight version 2, retrieved its report, and verified that Kaggle still returned a distinct status for version 1. |
| Publish the first compatible public package | Published, owner verified | The owner confirmed signed-out access, Apache-2.0 attribution, and cleanup of the publishing session and token. Local inspection confirmed 19 publication manifest entries and 28,928,887,859 serving bytes. |
| Verify the mounted public package and promote it | Complete | Kaggle's Python failed at `ensurepip` in v1. V2 passed with the isolated worker installed through Kaggle's base pip. All 19 files matched the publication manifest, and the exact handle is in the registry. |
| Retrieve the first GPU render | Live verified | Managed notebook v3 completed on T4. The worker ran all 12 denoising steps. FFmpeg independently decoded all 17 frames of the retrieved MP4. Timings, peak memory and quota are in the benchmark. |
| Validate a usable T4 render profile | Live verified | Managed notebook v4 produced a coherent cat-and-garden clip at 832 × 480. Evidence covers one prompt and seed. The benchmark records attention, latent checks, phase timings and quota. |
| Use both T4s efficiently | Next | Compare split encoder/renderer placement with the baseline. Measure load, forward time, RAM and quota. Denoising was the largest measured phase at 480p. |
| Bounded multi-clip generation | Pending | Reuse loaded components within one job and verify independent seeds, partial results and provider minutes per accepted clip. |
| TorchTPU on Kaggle v5e-8 | Research | Check mounted-package compatibility and compare cold startup, compilation, warm rendering and quality. |
| Stronger models and image-conditioned generation | Research | Onboard and verify each model and input mode independently. |

[Publication plan](MODELS.md) · [Benchmark record](BENCHMARKS.md)
