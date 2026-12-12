# FoxVid

**A Rust CLI for remote AI video inference on Kaggle.**

> **Archived engineering experiment.** Active development has ended. FoxVid demonstrated remote video generation, but it did not reach the quality, turnaround, or cost needed for production anime.

FoxVid submits a render, tracks its exact notebook version, and retrieves the MP4. The local CLI handles configuration and job state. Python inference, accelerator dependencies, and model weights stay on Kaggle.

## Architecture

```mermaid
flowchart LR
    CLI["Local Rust CLI"] -->|"Submit and track version"| Job["One managed private Kaggle notebook"]
    Inputs["Private image inputs"] -->|"SHA-256 checked mount"| Job
    Models["Versioned Kaggle model packages"] -->|"Mounted weights"| Job
    Job --> Worker["Python worker on remote accelerators"]
    Worker -->|"MP4 and run receipt"| CLI
```

The CLI checks notebook ownership before use, keeps versioned receipts for recovery, and supports guarded cleanup of job inputs and disposable local files. The worker loads pinned model attachments without repeatedly fetching weights from upstream. [Architecture and lifecycle](docs/ARCHITECTURE.md)

## What ran

- **Text-to-video.** Wan 2.1 1.3B generated a recognizable cat-and-garden clip at 832 × 480 from its pinned package. The worker used one T4 in a dual-T4 allocation.
- **Image-to-video and keyframes.** LTX-Video 2B distilled rendered first-frame, first/last-frame, and three-keyframe clips. The third anchor improved character consistency. The blink partly cross-faded and secondary motion remained limited.
- **Dual GPU and warm batches.** LTX placed the T5 encoder on one T4 and rendering on the other. One job rendered three separately conditioned clips while reusing loaded components. [Model adapters](docs/MODELS.md) · [Visual review](docs/BENCHMARKS.md#keyframe-control-and-warm-batch)

## Measured performance

| Kaggle run | Output | Worker time | Provider turnaround |
| --- | --- | --- | --- |
| Wan v4 · one T4 used | 832 × 480, 33 frames | 1,242.7 s | Complete within 24m 34s of local job creation |
| LTX v12 · two T4s | 576 × 384, 49 frames | 212.1 s | About 8.1 min from submit to retrieval |
| LTX v13 · two T4s, three clips | 736 × 416, 49 frames each | 320.6 s total | Unmeasured |

In v13, model loading took **141.6 s** once. The two warm clips averaged **50.4 s** each. These measurements cover different workloads and timing boundaries. [Full benchmark record](docs/BENCHMARKS.md)

## Research and limits

- **JAX/TPU.** A maintainer diagnostic checks device placement, BF16 computation, and cross-device collectives. Earlier runs fell back to CPU, and a later headless request never reached execution. FoxVid recorded no successful TPU computation or TPU video inference. [Allocation evidence](docs/BENCHMARKS.md#post-verification-scheduled-control)
- **MiniMax H3.** The repository preserves an offline-tested headless adapter prototype and pinned checkpoint research. FoxVid did not run H3 on a GPU or TPU. Deployment remained subject to runtime qualification and territorial licensing. [H3 research](docs/MODELS.md#minimax-h3-research)
- **Loading experiments.** The FV-017 snapshot preserves a tested synthetic-weight prototype for a single-pass LTX checkpoint reader and an FP16 T5 packaging study. It records test results and unmeasured hypotheses separately. [Loading study](docs/research/FV-017.md)

FoxVid was developed by Dhruv with AI-assisted engineering from OpenAI Codex, Claude, and ChatGPT. [Project closure](docs/ROADMAP.md) · [Historical CLI instructions](https://github.com/xenodhruv/FoxVid/blob/b4562853bf1aef598e7e4666dcf7f108953fe3e3/README.md)
