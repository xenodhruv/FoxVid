# Benchmarks

No successful inference benchmark has been recorded. Offline tests and configured time limits are excluded from performance results.

## Live evidence

| Run | Observed result | Hardware and timing |
| --- | --- | --- |
| Legacy transport smoke | Completed and returned `smoke.json`. | Kaggle CPU. No saved timing or exact hardware details. |
| Legacy Wan model preflight | Failed when KaggleHub requested an undeclared attachment. No model load or render completed. | Kaggle CPU, Python 3.13 in the traceback. The terminal exception appeared around 32.24 seconds on Kaggle's log clock. This is neither end-to-end latency nor inference time. |
| Public Wan package publication | Owner confirmed successful publication, public access and source integrity. Local review of the 19-file manifest confirmed 28,928,887,859 serving bytes. The text encoder accounts for 22,723,695,074 bytes. | Kaggle CPU with no accelerator use reported. Publication timing and peak memory were not recorded. Mounted CPU preflight is pending. |
| Managed notebook, Wan preflight v1 | Kaggle's Python virtual environment bootstrap failed at `ensurepip` before model loading. | Kaggle CPU, Python 3.13. The raised subprocess error appeared at about 1.68 s on Kaggle's log clock. |
| Managed notebook, Wan preflight v2 | Complete. The publication manifest matched all 19 mounted files. BF16 CPU prompt encoding, render model loading, and 17-frame MP4 decoding passed. The managed notebook was reused, and Kaggle still returned the separate failure status for version 1. | Kaggle CPU, PyTorch 2.11.0+cpu. Worker time 603.94 s, peak worker RSS 16,388,427,776 bytes (15.26 GiB). |

Version 2 spent 3.26 s resolving the mount, 21.28 s installing dependencies, 207.58 s validating and hashing files, 328.25 s loading the encoder and encoding prompts, 42.89 s loading render models, and 0.68 s probing the synthetic MP4. It used Diffusers 0.36.0, Transformers 4.57.3, and Accelerate 1.15.0. The run measured CPU verification, without video denoising or GPU performance.

There is no measured GPU or TPU quota consumption for a FoxVid inference job.

## Reproduce the first proof

Use the same FoxVid commit, worker dependencies, exact model handle, prompt, seed, dimensions, frame count, steps, and provider accelerator. The first proposed GPU request targets a T4 runtime at 256 × 160, 17 frames, 12 steps, seed 42, and 16 fps. These are planned inputs.

Record actual devices and software versions, queued and running durations, quota before and after, and whether the environment was cold. The preflight report separates mount resolution, dependencies, mounted file hashing, CPU prompt loading and encoding, render model loading, and the 17-frame synthetic MP4 probe. It records worker peak host RSS. The later GPU manifest also records worker peak host RSS and CUDA allocated and reserved bytes for the selected device. Use provider observations for quota and queue time. Worker RSS measures the process and does not include system-wide page cache or other processes. Worker timings exclude remote environment bootstrap and provider queue time.
