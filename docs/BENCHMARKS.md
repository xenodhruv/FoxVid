# Benchmarks

This record uses live Kaggle jobs. Offline tests and configured execution limits are excluded from performance measurements.

## Live evidence

| Run | Observed result | Hardware and timing |
| --- | --- | --- |
| Legacy transport smoke | Completed and returned `smoke.json`. | Kaggle CPU. No saved timing or exact hardware details. |
| Legacy Wan model preflight | Failed when KaggleHub requested an undeclared attachment. No model load or render completed. | Kaggle CPU, Python 3.13 in the traceback. The terminal exception appeared around 32.24 seconds on Kaggle's log clock. This is neither end-to-end latency nor inference time. |
| Public Wan package publication | Owner confirmed successful publication, public access and source integrity. Local review of the 19-file manifest confirmed 28,928,887,859 serving bytes. The text encoder accounts for 22,723,695,074 bytes. | Kaggle CPU with no accelerator use reported. Publication timing and peak memory were not recorded. |
| Managed notebook, Wan preflight v1 | Kaggle's Python virtual environment bootstrap failed at `ensurepip` before model loading. | Kaggle CPU, Python 3.13. The raised subprocess error appeared at about 1.68 s on Kaggle's log clock. |
| Managed notebook, Wan preflight v2 | Complete. The publication manifest matched all 19 mounted files. BF16 CPU prompt encoding, render model loading, and 17-frame MP4 decoding passed. The managed notebook was reused, and Kaggle still returned the separate failure status for version 1. | Kaggle CPU, PyTorch 2.11.0+cpu. Worker time 603.94 s, peak worker RSS 16,388,427,776 bytes (15.26 GiB). |

Version 2 spent 3.26 s resolving the mount, 21.28 s installing dependencies, 207.58 s validating and hashing files, 328.25 s loading the encoder and encoding prompts, 42.89 s loading render models, and 0.68 s probing the synthetic MP4. It used Diffusers 0.36.0, Transformers 4.57.3, and Accelerate 1.15.0. Excluding full hashing, preflight took about 396 s before allowing for GPU denoising, decoding or provider startup. A 600 s cap therefore left about 204 s for those phases. The first GPU test used a 780 s cap, equivalent to 26 device-minutes across the two attached T4s.

## First GPU inference

Managed notebook version 3 completed on 12 December 2026 (IST). The job reused the verified Wan 2.1 T2V 1.3B Diffusers package at Kaggle model version 1. The logs and worker manifest both show all 12 denoising steps. Local FFprobe and FFmpeg verified H.264, 256 × 160, 16 fps, 17 distinct decoded frames, and a duration of 1.0625 s. The clip had substantial visual artifacts and did not clearly depict the requested subject. This run verified the inference and delivery path. Wan publishes this model for 480p. [Wan model card](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)

| Worker phase | Time |
| --- | ---: |
| CUDA initialization and mount resolution | 9.19 s |
| Python dependency installation | 16.56 s |
| Mounted-file structural validation | 12.62 s |
| CPU text-encoder load and prompt encoding | 198.89 s |
| Transformer and VAE loading | 33.57 s |
| Denoising, including pipeline preparation | 8.64 s |
| VAE decode and output postprocessing | 15.35 s |
| MP4 encoding and worker decode check | 0.60 s |
| **Total worker time** | **295.43 s** |

Kaggle exposed two Tesla T4 devices with the `NvidiaTeslaT4` preset. Inference used `cuda:0` with compute capability 7.5 and 14.56 GiB of visible VRAM on that device. Peak worker RSS was 15.59 GiB. Peak CUDA allocation was 2.70 GiB and peak allocator reservation was 2.95 GiB. The transformer ran in FP16, the CPU encoder in BF16, and the VAE in FP32 with tiled decoding and model CPU offload.

The worker used PyTorch 2.11.0+cu130, CUDA 13.0, Diffusers 0.36.0, Transformers 4.57.3 and Accelerate 1.15.0. Pip reported conflicts with unused preinstalled Gradio and Dopamine packages. Dependency installation, imports and inference completed.

Kaggle status polling observed about nine minutes in the queue and about eight minutes between first seeing `RUNNING` and first seeing `COMPLETE`. The last saved Kaggle log event was at 307.44 s on its worker log clock. GPU quota moved from 30.00 h to 29.91 h remaining, a displayed charge of about 5.4 minutes at the provider's reporting precision. TPU stayed at 20.00 h remaining. After output retrieval, FoxVid reported the managed notebook ready to reuse. The 295.43 s measured worker time fit within 600 s for this request on this host.

## Reproduce the first proof

Use the PowerShell example in the [README](../README.md) with this implementation and the pinned model from the registry. The prompt was `A cat walking through a garden`, with 256 × 160, 17 frames, 12 steps, seed 42, 16 fps and a 780 s execution cap. The model was loaded entirely from the Kaggle mount.

Record actual devices, dependency versions, and quota snapshots. Worker timings exclude provider queue time and remote virtual-environment bootstrap. Peak host RSS measures the worker process. CUDA peaks report PyTorch allocator bytes on the selected device. Use provider observations for billing and queue time.
