# Benchmarks

No successful inference benchmark has been recorded. Offline tests and configured time limits are excluded from performance results.

## Live evidence

| Run | Observed result | Hardware and timing |
| --- | --- | --- |
| Legacy transport smoke | Completed and returned `smoke.json`. | Kaggle CPU. No saved timing or exact hardware details. |
| Legacy Wan model preflight | Failed when KaggleHub requested an undeclared attachment. No model load or render completed. | Kaggle CPU, Python 3.13 in the traceback. The terminal exception appeared around 32.24 seconds on Kaggle's log clock. This is neither end-to-end latency nor inference time. |
| Public Wan package publication | Owner confirmed successful publication, public access and source integrity. Local review of the 19-file manifest confirmed 28,928,887,859 serving bytes. The text encoder accounts for 22,723,695,074 bytes. | Kaggle CPU with no accelerator use reported. Publication timing and peak memory were not recorded. Mounted CPU preflight is pending. |
| Managed notebook, Wan preflight v1 | The owner confirmed that the first version was submitted and reported `ERROR`. | CPU requested with GPU and TPU disabled. Logs and measurements are pending authenticated Kaggle access from the agent host. |

There is no measured GPU or TPU quota consumption for a FoxVid inference job.

## Reproduce the first proof

Use the same FoxVid commit, worker dependencies, exact model handle, prompt, seed, dimensions, frame count, steps, and provider accelerator. The first proposed GPU request targets a T4 runtime at 256 × 160, 17 frames, 12 steps, seed 42, and 16 fps. These are planned inputs.

Record actual devices and software versions, queued and running durations, quota before and after, and whether the environment was cold. The preflight report separates mount resolution, dependencies, mounted file hashing, CPU prompt loading and encoding, render model loading, and the 17-frame synthetic MP4 probe. It records worker peak host RSS. The later GPU manifest also records worker peak host RSS and CUDA allocated and reserved bytes for the selected device. Use provider observations for quota and queue time. Worker RSS measures the process and does not include system-wide page cache or other processes. Worker timings exclude remote environment bootstrap and provider queue time.
