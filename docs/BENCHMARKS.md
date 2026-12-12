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

The first smoke test used the [original worker and command](https://github.com/xenodhruv/FoxVid/tree/66e289feec9cbf3380782bd744c215feb74fea9f). The prompt was `A cat walking through a garden`, with 256 × 160, 17 frames, 12 steps, seed 42, 16 fps and a 780 s execution cap. The model was loaded entirely from the Kaggle mount.

Record actual devices, dependency versions, and quota snapshots. Worker timings exclude provider queue time and remote virtual-environment bootstrap. Peak host RSS measures the worker process. CUDA peaks report PyTorch allocator bytes on the selected device. Use provider observations for billing and queue time.

## First visually usable T4 clip

Managed notebook version 4 completed on 12 December 2026 (IST). It used the same pinned public Wan 2.1 Diffusers package as version 3. The [README command](https://github.com/xenodhruv/FoxVid/blob/b4562853bf1aef598e7e4666dcf7f108953fe3e3/README.md#generation) gives the exact request, with package flow shift 3, guidance 5, 512-token conditioning and seed 42. Local FFmpeg decoded 33 distinct H.264 frames at 832 × 480 and 16 fps (2.0625 s). Visual review showed a recognizable black cat walking toward the camera through grass and flowers, with coherent forward movement and no severe color or geometry artifacts.

| Worker phase | Time |
| --- | ---: |
| CUDA initialization and managed mount resolution | 18.46 s |
| Request-sized attention probe | 2.53 s |
| Remote dependencies and checkpoint structural validation | 41.43 s |
| CPU UMT5 weight load | 96.54 s |
| CPU UMT5 positive and negative forward passes | 221.39 s |
| Remaining prompt setup, tokenization, casts and checks | 38.04 s |
| Transformer and VAE loading | 36.00 s |
| Denoising, including pipeline preparation | 661.77 s |
| VAE decode and output postprocessing | 124.94 s |
| MP4 encoding and worker decode check | 1.57 s |
| **Total worker time** | **1,242.66 s (20 min 43 s)** |

The worker verified PyTorch `EFFICIENT_ATTENTION` for self- and cross-attention with 14,040 video tokens and selected it for the Wan transformer. A dense FP32 self-attention scores tensor alone would be about 8.8 GiB at that shape. All 50 steps ran. The FP32 latent ranges at steps 1, 25 and 50 were respectively [−4.50, 4.85], [−3.79, 3.78] and [−3.83, 4.53]. The FP16 transformer used one of the two T4s, with the same CUDA and Python ML versions as v3. Peak worker RSS was **15.74 GiB**, with **3.34 GiB** CUDA allocated and **3.87 GiB** reserved on the selected device.

The first status check saw `RUNNING` within 28 s of local job creation, which bounds queue and submission time together. FoxVid observed `COMPLETE` within 24 min 34 s of local creation. Counting both cards across that full interval gives an upper bound of about **49.1 device-minutes** for the observed job. The provider execution cap was 25 minutes, or 50 device-minutes across the two cards. Kaggle's displayed GPU quota went from **29.91 h to 29.56 h** remaining, a **0.35 h** charge at its reporting precision. TPU quota stayed unchanged. The managed notebook was ready to reuse afterward.

## Private image transport

FV-012 ran on 12 December 2026 using a 64 × 48 synthetic geometric PNG, not artwork. The laptop's normalized frame hashed to `f6c2e00c…3b69` (301 bytes), the same as a Linux build of the same commit, so normalization is reproducible across machines.

| Attempt | Observed result |
| --- | --- |
| 1 (`d3a0172`) | `datasets create` returned "Please select a valid license" for `copyright-authors`. No dataset was listed and no job was pushed. The status of the unused slug returned 403. |
| 2 (`be0b5ed`) | Dataset ID 14304207 became ready and verified at version 1 within the 180 s bound, with private, owner, inventory and hashes all checked. Notebook v8 ran on CPU with no accelerator or internet. The worker logged "Verified 2 mounted input files" at 1.6 s, with the mount at `foxvid-input-<id>`. The push took 30 s and fetch completed 25 s later. The pulled v8 metadata lists `dataset_sources` without `/1`. Cleanup previewed, deleted, and on repeat returned `already_deleted`. After deletion, status returned 403 and `datasets list --mine` did not list the dataset. GPU and TPU quota stayed at 0.00 h used. |

The OAuth login renewed at 14:39 IST was valid for both attempts. The previous login stopped working within about three hours, not 12.

## First LTX image-to-video clip

FV-014, managed notebook version 12, 12 December 2026, `NvidiaTeslaT4` (two Tesla T4, compute capability 7.5), PyTorch 2.11.0+cu130. Input: a disposable synthetic flat anime-style 576 × 384 keyframe drawn by script, carried through a private per-job dataset and verified by SHA-256 in the worker. Prompt: "The anime girl blinks slowly and smiles softly while her long purple hair sways gently in a light breeze, subtle breathing, static camera". Seed 42, native distilled two-pass recipe, 49 frames at 24 fps.

| Stage | Seconds |
| --- | --- |
| Mount resolution and input verification | 8.5 |
| Dependencies (worker venv) | 18.0 |
| T5 load on `cuda:1` (FP16, parallel with render load) | 124.0 |
| Render model load on `cuda:0` (FP32) | 80.2 |
| Model loading wall time | 153.6 |
| Prompt encoding (`cuda:1`) | 1.3 |
| First pass, 7 steps at 352 × 224 | 8.5 |
| Upsample and second pass, 3 steps at 704 × 448 | 8.2 |
| VAE decoding | 14.0 |
| Export and verification | 1.3 |
| Worker total | 212.1 |

Kaggle showed RUNNING 21 s after the push and COMPLETE about 7.7 minutes later. Submit to retrieved MP4 took about 8.1 minutes. Peak CUDA allocation was 12.78 GiB on `cuda:0` and 10.99 GiB on `cuda:1`; peak worker RSS 11.94 GiB. GPU quota went from 0.13 h to 0.19 h used (about 3.6 minutes). FV-014 used 0.19 h in total over three GPU runs, and no TPU.

The retrieved MP4 is H.264 High, yuv420p, 576 × 384, 24 fps, 2.04 s, 49 decoded frames, 581,844 bytes. Visual review of frames 0 to 48: the same character throughout, with no warping or flicker and an unchanged composition. Frame 0 differs from the keyframe by 3.8/255 on average, mostly slight softening of lines and flat fills, and mean colour drifts by under 2/255. Motion is clearly visible: the mouth opens into a repeated happy smile, the side locks sway, and there is a brief squint near frames 13 to 15. Gaps: no full blink, a livelier mouth than "smiles softly", and eye details (lid thickness, highlights) are subtly redrawn from about frame 16.

Earlier attempts: v10 failed at the second pass because upstream `offload_to_cpu` moved sampling to the CPU. v11 completed all 10 steps and ran out of memory in VAE decoding, about 230 MiB short. Each used about 4 minutes of GPU time.

## Keyframe control and warm batch

FV-016, managed notebook version 13, 12 December 2026, two Tesla T4, commit `b2b4377`, job submitted once. Input: three owner-approved, non-production anime stills of one character (start, eyes closed, closed-lip smile), 1672 × 941, explicitly padded to 1679 × 949 with `645060` (3-4 px per side) to reach the 736 × 416 output aspect, then Lanczos-resampled remotely. One identical prompt and seed 42 for all clips, 49 frames at 24 fps, native distilled recipe. All four input files were verified by SHA-256 in the worker.

| Clip | Conditioning | Result after review of frames 0/12/24/36/48 and face crops |
| --- | --- | --- |
| 1 | start only | Clear motion but off-model: the head turns frontal, the face becomes generic with heavy blush and a third bow appears. Eyes close near frame 12; the asked-for smile never comes. Unusable. |
| 2 | start + end (48) | On-model; both endpoints match the art. Between frames 16 and 32 it invents a bright open-mouth smile that is in neither keyframe, and the eyes never close. |
| 3 | start + closed eyes (24) + end (48) | Best. On-model with stable colours and background; eyes close at the middle and open into the end smile. Around frame 16 the closing eye reads as a cross-fade (faint iris under the lid), and hair and ribbons barely move. Not yet production quality. |

| Stage | Seconds |
| --- | --- |
| Input mount and verification | 12.2 |
| Dependencies | 20.5 |
| T5 load on `cuda:1` (parallel) / render models on `cuda:0` | 110.4 / 76.6 |
| Model loading wall time (cold, once) | 141.6 |
| Prompt encoding, 1 prompt + negative | 1.3 |

| Per clip (01 / 02 / 03) | Seconds |
| --- | --- |
| Host-to-device restore of transformer and upsampler | 0 / 2.2 / 2.1 |
| Conditioning preparation | 0.6–0.8 |
| Denoising, both passes (second pass 960 × 512) | 24.7 / 25.5 / 32.0 |
| Device-to-host park before decoding | 7.3 / 7.2 / 5.9 |
| VAE decoding | 10.5 / 10.8 / 10.9 |
| Export | 2.1 / 1.4 / 1.4 |
| Clip total | 45.4 / 47.7 / 53.2 |

The worker took 320.6 s for three clips (about 107 s per clip, against 212.1 s for FV-014's single clip at 576 × 384). Warm clips averaged 50.4 s; of that, about 55 % is denoising and about 40 % decoding and host transfers. Peak CUDA allocation was 14.23 GiB on `cuda:0` (14.43 GiB reserved of 15.6) and 11.80 GiB on `cuda:1`; peak host RSS 15.59 GiB. GPU quota went from 0.19 h to 0.28 h used. Submit-to-fetch time was not observed: the Kaggle OAuth login expired while waiting and Kaggle showed COMPLETE after renewal. Cleanup deleted `foxvid-input-fd37f2fe…` with evidence `provider_delete_then_denied_read_and_owner_inventory_absent`, and `datasets list --mine` listed none.

Observations for optimization: the device-to-host park (6–7 s) costs more than the restore (about 2 s); decoding on the second T4 after T5 is freed would remove both. `cuda:0` headroom is about 1.2 GiB at this size, so larger frames or resolutions need that change first.

## LTX package CPU preflight

FV-014, managed notebook version 9, 12 December 2026, Kaggle CPU, PyTorch 2.11.0+cpu. Package `dhruvxkaggle/foxvid-ltx-video-2b-0-9-8-distilled/pytorch/native-safetensors/1` (public, 15 files, 25,895,900,973 bytes). All 10 serving files matched `foxvid-publication.json` and the pinned upstream SHA-256 in [Models](MODELS.md). The mount was offline from the Hub. BF16 T5 encoding, FP32→BF16 loading of the 1,923,385,472-parameter transformer, VAE and upsampler, and conditioning preprocessing passed.

| Stage | Seconds |
| --- | --- |
| Dependencies (worker venv) | 27.6 |
| SHA-256 of all files | 160.0 |
| T5 load (CPU, BF16) | 15.3 |
| Prompt encoding (CPU, BF16) | 229.8 |
| Render model loading (CPU) | 31.6 |
| Total worker | 507.9 |

Peak worker RSS was 19,804,807,168 bytes (18.4 GiB). GPU and TPU quota stayed at 0.00 h used. CPU prompt encoding is why the GPU adapter encodes on the second T4.

## Allocation evidence

Read-only review of three completed private Kaggle **script** runs. Worker times cover inventory only.

| Run | Request evidence | Worker time | Result |
| --- | --- | ---: | --- |
| Managed v5 | Explicit shape, no pin policy | 0.095 s | CPU only |
| Managed v6 | Explicit shape, latest policy | 0.117 s | CPU only |
| Temporary v1 | Original flags unconfirmed | 0.096 s | CPU only |

All three stored configurations report TPU enabled, GPU disabled, `TpuV5E8` and the same standard Python image digest (prefix `7de5e1496c56`). Reports show four CPU cores, CPU PyTorch, no libtpu or visible accelerator devices, empty stages and `no_tpu_allocated`. No hardware benchmark ran. Both managed reports matched their saved hashes on retrieval.

Offline interception of the installed Kaggle CLI 2.2.5 / SDK 0.1.39 save request reconstructed from managed job files showed private scripts with TPU enabled, GPU disabled, `TpuV5E8`, internet enabled, 600 seconds and no explicit Docker image. Neither script carries notebook metadata. The client lacks [PR 1219](https://github.com/Kaggle/kaggle-cli/pull/1219/files), but neither reconstruction contains the stale selectors it removes. The stored digest does not establish the cause. [Issue 1197](https://github.com/Kaggle/kaggle-cli/issues/1197) describes a related failure. [Kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md) distinguishes script and notebook formats. Notebook-format execution remains untested.

### Interactive control

On 12 December 2026, the Kaggle editor showed TPU v5e-8 selected before the single FV-007 run. After startup the draft session showed **No Accelerator**. Preinstalled JAX 0.11.1 saw only `cpu:0` and reported that `libtpu.so` could not be opened. The [diagnostic cell](../maintainers/tpu_editor_probe.py) stopped before BF16 multiplication or the collective. There are no accelerator timings. This establishes CPU execution for that session. Account-wide TPU access remains undetermined.

The editor showed **Draft Session off** after Run → Stop session, about 42 seconds after requesting the run. Displayed quota before and after was 30.00 GPU hours and 20.00 TPU hours remaining. The interactive result and prior batch output were archived locally before deleting the temporary notebook.

## Artwork acceptance target

Use private artwork and a stationary shot with a blink, breathing and slight hair movement. Reject drift in face, costume, linework, palette, light, background or framing, broken motion and clips needing repair. Count accepted shots per provider hour including failures. Separate queue, startup, component load, text/image encoding, compilation, denoising, decoding, retrieval, warm reuse, memory peaks and quota.

### FV-008 read-only comparison

The signed-in editor states that TPUs require identity verification. Verify eligibility separately from quota. Its only TPU choice during review was v5e-8. [Kaggle CLI 2.2.5](https://pypi.org/project/kaggle/2.2.5/) predates [the upstream fix](https://github.com/Kaggle/kaggle-cli/pull/1219). [SDK 0.1.39](https://pypi.org/project/kagglesdk/0.1.39/) does not replace the CLI serializer.

[Public notebook v13](https://www.kaggle.com/code/stpeteishii/initialize-tpu-v5e-8-keras-over-jax-approach/log) requested TpuV5E8 and logged eight TpuDevice IDs from 0 through 7. [Public script v3](https://www.kaggle.com/code/maximmarkovbb/frida-tpu-embed-cache-human/log) also requested that shape and produced JAX TPU initialization warnings. Those warnings alone cannot establish computation. Neither run establishes current capacity. Ask [Kaggle support](https://www.kaggle.com/contact) to confirm eligibility and placement before another allocation.

### Post-verification scheduled control

On 12 December 2026, Kaggle account settings confirmed identity verification. The official CLI accepted one new version, v7, of the existing private notebook. An intercepted dry request and provider readback confirmed notebook format, TpuV5E8, no GPU or internet, and no Docker image override. The request carried no inputs, no embedded Kaggle image metadata, and a 300-second provider execution limit. The remote cell matched the retained source.

The job stayed queued for about 15 minutes. The worker produced no logs or artifacts. We cancelled the queued version through Kaggle, which returned CANCEL_ACKNOWLEDGED and “Canceled by request.” No devices, computation, timings or memory measurements were observed. The displayed quota was 30.00 GPU and 20.00 TPU hours remaining both before submission and after cancellation. FoxVid confirmed the same notebook ready for reuse. The previous GPU version was still readable.

The queue result leaves TPU entitlement and scheduler capacity unconfirmed. Send the version and submission window to [Kaggle Support](https://www.kaggle.com/contact) for placement investigation before spending another diagnostic run.

## LTX 2B upstream

Vidax measured the exact 0.9.8 distilled 2B variant for single-scale **text-to-video** on Cloud TPU v4-8, with tensor parallelism 4, BF16 weights and I/O, no offload, 1216 × 704, 121 frames and eight steps. It reported **83.5 s compile, 47.3 s generation, 5.9 s per step, and 8.8 GB peak HBM per chip**. This measurement leaves Kaggle v5e-8, I2V, multiscale generation and startup or attachment costs unmeasured. No comparable upstream T4 measurement for the exact checkpoint and native recipe was found. The frequently cited 15× speedup is labeled 0.9.6 distilled in the upstream table. [Pinned Vidax benchmark](https://github.com/FlyingGiraffe/vidax/blob/3f03da2a41b03dad47064674b68cc2b2ede21912/docs/benchmarking.md) · [Lightricks model table](https://github.com/Lightricks/LTX-Video#models)

Measure 576 × 384 × 49 on each approved backend. Separate file loading, text and image encoding, compile, warm denoising, upscaling, decoding, peak host/device memory and billed time. Use the same supplied artwork, output duration and acceptance criteria. Compare first-frame runs across backends before comparing endpoint and interior-anchor quality on native CUDA.

## H3 dual-T4 proposal

Historical feasibility proposal. The external timings below are third-party results. FoxVid did not run this benchmark.

Third-party measurements bound expectations. MrKK4 reports 104.5 to 58.8 s per step at 0.7 MP for split versus TP2, and roughly 208 to 81 s for 124-frame video VAE encode/decode. Its reported 544 × 960 T2VA six-step example took 212 s warm. Chinokikiss reports an eight-step 1216 × 704 ten-second Ref2VA job at 1,639.16 s foreground plus 365.36 s offline bake. Quifox reports 670.12 s of stage time for 832 × 480 FL2VA on a single T4 at eight steps, and 227.18 s for four with conditioning cached. These runs differ in model, encoder, resolution, steps and timing boundary. [MrKK4 results](https://github.com/MrKK4/ComfyUI-MultiGPU-Kaggle/tree/844bbb503e7f80f8d50500f66fb6492a96f898cc#measured-on-kaggle-2-t4) · [Chinokikiss report](https://github.com/chinokikiss/minimax-h3-2xt4/blob/35b830b3c68aa5da0428daf5b9e7811b41664023/docs/reports/H3_TURBO_085MP_10S_E2E_20261030.md) · [Quifox results](https://huggingface.co/quifox/H3-Turbo-Runtime)

After licence, package and runtime qualification, request approval for **one managed notebook version on two T4s with a 1,500 s provider execution cap**, up to 50 device-minutes. Use a locked 832 × 480 FL2VA graph, 124 native frames at 24 fps, seed 42, two synthetic endpoint PNGs, original 32B encoder architecture with the pinned INT8 checkpoint, and the eight-step LightX2V recipe. Use Euler/simple, guidance 1, and video/audio shifts 12/3 as the initial runtime recipe to confirm against the pinned adapter. No auto-retry or warm clip if the cold clip fails. If at least eight minutes remain on the execution clock after cold export, run one first-frame clip in the same process with seed 43 to ensure sampler execution. Keep intermediate renders private. Record dequeue, attach, imports, conditioning, load and placement, both GPUs' kernel activity/peak memory, communication, denoise, decode, MP4 retrieval, RSS and charged quota. Require a complete decodable 24 fps clip with audio, actual endpoint adherence and stable character lines and palette across the sequence. Use the same fixtures, encoder, timing and frame grid for owner quality comparisons with unmodified H3 and the later six- or four-step adapters. Expose warm speed only after checking a fresh sampler run. [LightX2V recipe in Quifox](https://github.com/quifox/H3-Turbo-Runtime/blob/ab2fb40e7a6e4ac5b12c3f7bfc8c5459e505f1be/runtime/models/recipes.json)
