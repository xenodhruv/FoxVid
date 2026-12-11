# Benchmarks

No successful inference benchmark has been recorded. Offline tests and configured time limits are excluded from performance results.

## Live evidence

| Run | Observed result | Hardware and timing |
| --- | --- | --- |
| Legacy transport smoke | Completed and returned `smoke.json`. | Kaggle CPU. No saved timing or exact hardware details. |
| Legacy Wan model preflight | Failed when KaggleHub requested an undeclared attachment. No model load or render completed. | Kaggle CPU, Python 3.13 in the traceback. The terminal exception appeared around 32.24 seconds on Kaggle's log clock. This is neither end-to-end latency nor inference time. |

Both recorded runs were CPU submissions. There is no measured GPU or TPU quota consumption for a FoxVid inference job.

## Reproduce the first proof

Use the same FoxVid commit, worker dependencies, exact model handle, prompt, seed, dimensions, frame count, steps, and provider accelerator. The first proposed GPU request targets a T4 runtime at 256 × 160, 17 frames, 12 steps, seed 42, and 16 fps. These are planned inputs.

Record the actual device and software versions, queued and running durations, available quota before and after, and whether the environment was cold. Keep mount resolution, dependency installation, model validation and loading, inference, export, and MP4 verification timings distinct. Use `manifest.json` for worker timings and provider observations for queue time and quota. Include the preflight report's package checksums and dependency versions as provenance. The current worker timing excludes initial remote environment bootstrap and provider queue time.
