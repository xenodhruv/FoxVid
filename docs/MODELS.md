# Models

## Registry and adapter contract

The bundled JSON in `models/` identifies each model and its task, licence, and adapter profiles. A runnable profile declares the adapter, accelerator preset, upstream source and revision, and an exact public `kaggle_model` handle in the form `owner/model/framework/variation/version`. A null handle blocks generation. The current CLI bundles one model registry entry.

An adapter consumes a mounted package in its expected layout. Wan Diffusers validates pipeline configuration, model dimensions, shard indexes and safetensor metadata before loading with `local_files_only`. CPU onboarding hashes the serving files and records the versions of key dependencies. Promotion requires a successful CPU report, an independently verified upstream file inventory, and permission to redistribute every included component. Ordinary users select the registered model ID.

## Remote publishing policy

Weights must travel directly from the upstream host to a remote Kaggle CPU publishing environment and then to public Kaggle Models. An officially supported server-side import is also acceptable. All heavyweight downloads, validation, packaging, conversion and uploading occur remotely. The laptop only handles source, metadata and small reports.

Use a dedicated private publishing session, or an approved server-side import. Publishing credentials must enter the session through Kaggle Secrets or the remote runtime's secret manager. Keep credentials out of notebook source and saved state, logs, command arguments, and the staged model directory. Inference jobs never receive publisher credentials.

## First package candidate

Use the Wan-AI Wan 2.1 T2V 1.3B Diffusers release at revision `0fad780a534b6463e45facd96134c9f345acfa5b`. Its card lists Apache-2.0 and the pinned repository shows about 28.9 GB including auxiliary files. Preserve the official formats. The package includes `model_index.json` and the full `scheduler/`, `tokenizer/`, `text_encoder/`, `transformer/`, and `vae/` directories. Exclude demo assets and caches. Include source attribution, the license text, any applicable notices, and the pinned revision. Review component-specific notices and Kaggle's terms before publishing. [Pinned upstream repository](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b) · [Wan license](https://github.com/Wan-Video/Wan2.1/blob/main/LICENSE.txt) · [Kaggle terms](https://www.kaggle.com/terms)

FoxVid's independent public redistribution passed mounted CPU verification and is registered at its exact version. The upstream-linked Kaggle page and the community ComfyUI checkpoint are separate packages. [Registered public model](https://www.kaggle.com/models/dhruvxkaggle/foxvid-wan2-1-t2v-1-3b) · [CPU benchmark](BENCHMARKS.md)

## Publishing routes

| Route | What is verified |
| --- | --- |
| Model UI, Link | Kaggle documents creating a model from a remote URL, GitHub, or a Cloud Storage bucket. Use a signed-in account with permission to publish the model. Preservation of the nested Hugging Face tree and support for all large file redirects remain unverified. |
| Model UI, Notebook output | The uploader has a Notebook output option. It requires access to the saved output and destination. The upstream tree is around 28.9 GB and Kaggle documents up to 20 GB of notebook output. Full-checkpoint staging should use session scratch disk. |
| KaggleHub, Kaggle CPU | `model_upload` reads a directory on the machine running Python and streams its files to Kaggle before creating a variation or version. It takes an unversioned model handle. The runtime needs outbound access, scratch storage, and a Kaggle API token authorized for that namespace. In an interactive Kaggle notebook, use a Kaggle Secret via `UserSecretsClient().get_secret(...)` and set `KAGGLE_API_TOKEN` in process. This repository has not tested account-specific upload privileges or scheduled notebook secret delivery. |

[Kaggle model docs](https://www.kaggle.com/docs/models) · [Model import badge](https://www.kaggle.com/progression/badges) · [Model uploader screens](https://static1.squarespace.com/static/5c736666e5ceec0ea04a4f48/t/69ef433e236f0579504639dab31af40ea061/1777287998722/The%2BKaggle%2BBook%2B-%2BBojan.pdf) · [Notebook output limits](https://www.kaggle.com/docs/notebooks) · [KaggleHub auth and uploading](https://github.com/Kaggle/kagglehub) · [Kaggle notebook secrets](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)

Kaggle announces a 200 GB public upload limit and a separate 200 GB private-model allowance. KaggleHub creates a missing model container as private, so pre-create the public destination and verify its visibility before transferring weights. Check account private-model usage before and after publication if the account displays it. No live quota comparison has been run. [Kaggle announcement](https://www.kaggle.com/product-announcements/512322) · [KaggleHub creation source](https://github.com/Kaggle/kagglehub/blob/main/src/kagglehub/models_helpers.py)

## First publication

The approved first variation is `<owner>/foxvid-wan2-1-t2v-1-3b/pytorch/diffusers`. The title and card must identify FoxVid as an independent redistribution. The upstream Wan release and Google's UMT5-XXL component are both marked Apache-2.0. Preserve notices, the licence, and the source attribution. [Official Wan model](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) · [Google UMT5-XXL](https://huggingface.co/google/umt5-xxl)

Create a metadata-only public container with a signed-in owner using Kaggle's model UI or `uvx --with six kaggle models create -p <metadata-dir>`. Set `ownerSlug`, `slug`, `title`, `description`, and `isPrivate: false` in `model-metadata.json`. Verify that the destination is visible in a signed-out browser before any weight transfer. If visibility cannot be confirmed, stop. Capture the account's private-model usage if it is displayed. [Kaggle model CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/models.md)

To create the container from PowerShell, set `FOXVID_OWNER` to the approved Kaggle owner. Use an existing Kaggle CLI login or run `uvx --with six kaggle auth login` once. This command sends metadata only.

```powershell
$metadataDir = Join-Path ([IO.Path]::GetTempPath()) ('foxvid-model-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $metadataDir | Out-Null
$metadata = @{
    ownerSlug = $env:FOXVID_OWNER
    slug = 'foxvid-wan2-1-t2v-1-3b'
    title = 'Wan 2.1 T2V 1.3B Diffusers - FoxVid redistribution'
    description = 'Original model by Wan-AI (Alibaba Wan Team). This is an independent FoxVid redistribution of the upstream Apache-2.0 checkpoint, revision 0fad780a534b6463e45facd96134c9f345acfa5b. Source: https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers'
    isPrivate = $false
} | ConvertTo-Json
$metadataFile = Join-Path $metadataDir 'model-metadata.json'
[IO.File]::WriteAllText($metadataFile, $metadata)
uvx --with six kaggle models create -p $metadataDir
Remove-Item -LiteralPath $metadataFile
Remove-Item -LiteralPath $metadataDir
```

Open a single temporary private interactive Kaggle notebook with **Accelerator set to None** and Internet enabled. Generate an API token in Kaggle account Settings and attach it only to this notebook as the Kaggle Secret `FOXVID_PUBLISH_TOKEN`. Fetch the small [maintainer script](../maintainers/publish_wan.py) into `/kaggle/temp/publish_wan.py` from a reviewed GitHub commit. In that notebook:

```python
!python /kaggle/temp/publish_wan.py check --owner <owner>
# After the public check passes and existing_version is null:
!python /kaggle/temp/publish_wan.py publish --owner <owner> --public-confirmed
```

`check` reads the exact Kaggle destination and upstream metadata. The publisher rejects a missing or private destination and a pre-existing variation. It verifies original Git/LFS fingerprints, saves SHA-256 for each serving file, and calls KaggleHub with `license_name="Apache 2.0"`. It deletes its temporary weights and cache at exit. Upload acknowledgment does not establish processing completion. If the upload fails or is interrupted, inspect the variation before any repeat.

After processing, check the exact five-part version handle, file inventory, licence and signed-out accessibility. Download only the small `foxvid-publication.json` from notebook output. Stop the CPU session, detach and revoke the temporary token, and remove the disposable notebook after retaining the report.

Submit `foxvid preflight --model wan-2.1-1.3b --weights <versioned-handle>` and fetch the completed report. Compare it with the retained publication manifest using `python maintainers/publish_wan.py compare <manifest> <preflight.json>`. This reads two JSON files and requires the exact inventory and an offline managed mount, CPU prompt encoding, render model loading, and a decoded 17-frame synthetic MP4. Afterward, a CPU smoke can verify notebook reuse and prior-version fetches without rereading the weights. Promote `profiles.gpu.kaggle_model` only after the host and CPU checks pass. GPU and TPU stay idle during publication and CPU verification.

## T4 memory plan

The package contains 28.93 GB of serving files, including a 22.72 GB FP32 text encoder in five shards. Kaggle advertises two T4s with 16 GB each. FoxVid targets one device, `cuda:0`.

The worker loads UMT5 on CPU in BF16 and checks that both prompt embeddings are finite at render precision. The encoder is released before the transformer and VAE are loaded. T4 uses an FP16 transformer because it lacks native BF16. The VAE uses FP32 and tiled decoding. Model CPU offload moves the transformer and VAE onto the selected T4 as needed. Only the small prompt embeddings go to CUDA from the text stage.

The worker uses Wan Diffusers' 512-token conditioning, UniPC flow shift 3 from the pinned scheduler, and guidance 5. On T4 it disables reduced-precision FP16 matmul reductions. The request-sized CUDA probe requires PyTorch's efficient attention for Wan's transformer. Denoising checks FP32 latent ranges at the first, middle and final samples.

The encoder's 16-bit weights are approximately 11.36 GB before temporary shard reads, CPU activations, and runtime overhead. The 832 × 480, 33-frame T4 baseline measured 15.74 GiB peak host RSS and 3.87 GiB peak CUDA reservation. Longer sequences need separate measurements. [Benchmark](BENCHMARKS.md) · [Kaggle T4 memory](https://www.kaggle.com/product-announcements/735239) · [NVIDIA T4 compute capability](https://developer.nvidia.com/cuda/gpus/legacy) · [Diffusers model CPU offload](https://huggingface.co/docs/diffusers/optimization/memory)

## Accelerator compatibility

GPU uses PyTorch/Diffusers. TorchTPU could reuse the Diffusers files if its Wan operators, precision and Kaggle runtime are validated. Vidax's Wan 2.1 example expects the native DiT safetensors and separate VAE/T5 PyTorch checkpoints. Sharing the Diffusers package would need a verified reader or mapping. TPU remains unavailable. [TorchTPU](https://github.com/google-pytorch/torch_tpu) · [Vidax Wan interface](https://github.com/FlyingGiraffe/vidax/blob/main/docs/models/wan2_1.md)

## Image conditioning candidate

Start with **LTX-Video 2B 0.9.8 distilled on the native Lightricks CUDA pipeline** at commit `50f0aef1297574a4b29acbdb874e3a363a6d5f2e`. The pinned inference code accepts ordered stills, zero-based target frames and strengths in [0, 1]. Frame zero is blended into the initial latents through a mask. Later stills are encoded as extra tokens at their target coordinates, including the last output frame. The multiple-of-eight assertion in the non-first sequence helper applies to multi-frame conditioning media. Support in source covers first-frame, first/last and interior anchors. Output fidelity and T4 runtime remain to be measured. [Native inference](https://github.com/Lightricks/LTX-Video/blob/50f0aef1297574a4b29acbdb874e3a363a6d5f2e/ltx_video/inference.py) · [Conditioning implementation](https://github.com/Lightricks/LTX-Video/blob/50f0aef1297574a4b29acbdb874e3a363a6d5f2e/ltx_video/pipelines/pipeline_ltx_video.py)

| Adapter | Evidence and trade-off |
| --- | --- |
| Native CUDA | Exact upstream recipe and native files. Python ≥3.10, Torch ≥2.1, Diffusers ≥0.28.2, Transformers ≥4.47.2 and <4.52, SentencePiece ≥0.1.96, HF Hub ~0.30, einops and timm. The inference extra adds imageio with FFmpeg, PyAV and torchvision. Pin a resolved remote lock after CPU import and offline loading checks. Isolate the worker environment from Wan. [Dependencies](https://github.com/Lightricks/LTX-Video/blob/50f0aef1297574a4b29acbdb874e3a363a6d5f2e/pyproject.toml) |
| Diffusers CUDA | LTXConditionPipeline has timed image conditions. The documented example uses 0.9.5. Loading and scheduler, conditioning and multiscale parity for this exact 2B 0.9.8 checkpoint need independent verification. Avoid persisting a second converted weight layout. [Diffusers LTX documentation](https://huggingface.co/docs/diffusers/en/api/pipelines/ltx_video) |
| Vidax TPU | Commit `3f03da2a41b03dad47064674b68cc2b2ede21912` reads the same flat DiT/VAE and PixArt T5 shards, translating in memory. Its LTX example takes one image and masks latent frame zero only. First/last, multiple anchors and native multiscale parity require separate work. It needs JAX with TPU runtime, Flax, NumPy, Safetensors, Torch, Transformers, SentencePiece, Pillow and imageio/FFmpeg. Tensor parallel size must divide device and model head counts. Validate placement on actual v5e hardware. [Vidax guide](https://github.com/FlyingGiraffe/vidax/blob/3f03da2a41b03dad47064674b68cc2b2ede21912/docs/models/ltx_video.md) · [Dependencies](https://github.com/FlyingGiraffe/vidax/blob/3f03da2a41b03dad47064674b68cc2b2ede21912/pyproject.toml) |

Use one native weight package for both selected backends. The native GPU recipe consumes the upscaler and Vidax can leave it unused. GPU baseline proposal is 576 × 384, 49 frames at 24 fps, seed fixed, strength 1.0. Both full and two-thirds spatial dimensions align to 32 and the frame count follows 8n+1. Test anchors at [0], then [0,48], then [0,24,48]. The upstream BF16 recipe uses checkpoint scheduling, guidance 1, STG 0, no stochastic sampling, decode timestep 0.05 and decode noise 0.025. Its two timestep lists are [1.0, 0.9937, 0.9875, 0.9812, 0.9750, 0.9094, 0.7250] and [0.9094, 0.7250, 0.4219]. Disable prompt enhancement and force local paths. Vidax uses an eight-step single-scale baseline with guidance 1 and LinearQuadratic scheduling. Set its decode noise explicitly when comparing. [Pinned native recipe](https://github.com/Lightricks/LTX-Video/blob/50f0aef1297574a4b29acbdb874e3a363a6d5f2e/configs/ltxv-2b-0.9.8-distilled.yaml)

The official T5 shards are 19.05 GB on disk, roughly 9.52 GB of weights at 16-bit. The native DiT/VAE and upscaler files total 6.85 GB. Stage text encoding separately and free its weights before video rendering. On T4 verify FP16 transformer execution and keep numerically sensitive operations in FP32 as needed. Evaluate efficient attention and VAE memory separately. The reference GPU worker hard-codes BF16 in parts of its pipeline, so a T4 port needs a dtype audit and finite-activation checks. [Measured upstream results](BENCHMARKS.md#ltx-2b-upstream)

### FV-014 native T4 adapter

Adapter `ltx-native` installs the pinned code revision (`50f0aef`) with Transformers 4.51.3, Diffusers 0.33.1 and Hugging Face Hub 0.30.2 in the isolated worker venv. Weights come only from the attached package in the layout below; the worker checks the four large files' exact sizes on every run, and the CPU preflight hashes every file against the pinned SHA-256.

- **Recipe.** The distilled YAML is embedded: multiscale with downscale 0.6666666, first pass `[1.0, 0.9937, 0.9875, 0.9812, 0.975, 0.9094, 0.725]`, second pass `[0.9094, 0.725, 0.4219]`, guidance 1, STG 0, decode timestep 0.05, decode noise 0.025, no stochastic sampling, prompt enhancement off, 256 text tokens, the upstream negative prompt, image conditioning noise 0.15, strength 1.0 at frame 0. At 576 × 384 the passes run at 352 × 224 and 704 × 448 pixels and are resized to 576 × 384, as upstream does.
- **Conditioning.** The private keyframe goes through upstream's `load_image_to_tensor_with_resize_and_crop` (crop-to-aspect, blur, CRF compression). FoxVid requires the keyframe to have the output aspect ratio, so the crop removes nothing.
- **BF16 audit.** Upstream casts the transformer, VAE and T5 to BF16 and has an optional BF16 autocast. T4 (sm 7.5) has no BF16 tensor cores. The worker uses FP16 T5 on `cuda:1` and an FP32 transformer, VAE and upsampler on `cuda:0`, with mixed precision off. A forward hook fails the job on any non-finite transformer output, and output pixels are checked. On BF16-capable GPUs both stages use BF16.
- **Memory estimate (not yet measured).** `cuda:1`: about 9.5 GB of FP16 T5. `cuda:0`: about 7.5 GB FP32 transformer, 1.7 GB VAE and the upsampler, plus decode activations. A CPU run of the full-size VAE at 576 × 384 × 49 peaked at 5.3 GiB RSS. Upstream `offload_to_cpu` must stay off: in notebook v10 it moved the transformer to the CPU after the first pass, the second pass followed it to the CPU, and the CUDA generator then failed. The renderer stays resident on `cuda:0` through both passes. In notebook v11 VAE decoding of 49 frames at the 704 × 448 second-pass size then ran out of memory (14.17 GiB allocated) with the FP32 transformer and upsampler still resident. After the last denoising step the worker now moves both to host RAM and empties the CUDA cache, which frees about 8 GB before upstream decoding starts. Measured: T5 FP16 peak 11.8 GB on `cuda:1`; loading about 2 to 2.5 minutes wall; both passes about 19 s.
- **Offline evidence.** `maintainers/test_ltx_pipeline.py` builds a tiny random-weight package in this layout and runs the worker's own adapter through the pinned pipeline on CPU, producing a verified MP4. It ran at the default 576 × 384 × 49 shape. It proves wiring, not quality.

### Publication contract for Neon

**Hold public publication.** [LTX Open Weights 0.X](https://huggingface.co/Lightricks/LTX-Video/blob/8984fa25007f376c1a299016d0957a37a2f797bb/LTX-Video-Open-Weights-License-0.X.txt) covers both Lightricks files and permits conditional redistribution. Carry the full agreement, notices and enforceable downstream use terms, including review of the commercial threshold at $10M annual revenue. The [pinned PixArt model card](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS/blob/b89adadeccd9ead2adcb9fa2825d3fabec48d404/README.md) identifies OpenRAIL++ for the source repository. Confirm the governing terms and notices for its exact T5/tokenizer subset. Confirm with Kaggle that the approved terms can govern both direct downloads and notebook attachment, and verify current package size and visibility rules. Kaggle documents agreement-required access for selected models. A description-only licence setting provides no verified acceptance mechanism. If enforceability or component coverage cannot be confirmed, keep public publication blocked. [Kaggle Models documentation](https://www.kaggle.com/docs/models)

**FV-012 licensing review: still blocked.** Kaggle's [model metadata reference](https://github.com/Kaggle/kaggle-api/blob/main/docs/models_metadata.md) lists only standard `licenseName` values and has no custom-licence or gating field. The only gated flow found is a partner arrangement, where Meta approves [Llama access](https://dev.meta.ai/llama/docs/getting-the-models/kaggle). The PixArt card at the pinned revision states only OpenRAIL++ and links DeepFloyd's T5. Its encoder [config](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS/raw/b89adadeccd9ead2adcb9fa2825d3fabec48d404/text_encoder/config.json) is a T5 v1.1 XXL-shaped FP32 encoder. [Google's T5 v1.1 XXL](https://huggingface.co/google/t5-v1_1-xxl) is Apache-2.0, but it ships only a 44.5 GB encoder-decoder `pytorch_model.bin` and a TF file. Its same-size `spiece.model` has a different Git blob ID from PixArt's, so metadata cannot establish equivalence. No official Lightricks package was found on Kaggle, and that search has low confidence. Before any upload, confirm with Kaggle that ordinary publishers can enforce custom terms. Then establish the T5 subset's terms, or verify tensor equivalence remotely against Google's Apache-2.0 checkpoint.

The signed-in Kaggle API returned one READY file under `marcelolmesilva/ltxv-2b-0.9.8-distilled.safetensors/pytorch/default/1`. The filename and 6,340,744,492-byte size match upstream. No checksum, notices, encoder or upscaler appeared in its file inventory. It uses the ungated “Other” licence setting and the model description is empty. A second exact-name model returned no variations. Searches for the exact upscaler and PixArt bundle returned no models. No complete compatible and license-verified public package was found. [Public candidate](https://www.kaggle.com/models/marcelolmesilva/ltxv-2b-0.9.8-distilled.safetensors)

Once cleared and explicitly authorized, use a bounded remote CPU publisher with official KaggleHub tooling and temporary secret access. Proposed model slug `foxvid-ltx-video-2b-0-9-8-distilled`, framework `pytorch`, variation `native-safetensors`. Preserve upstream file names and bytes. The payload is **10 serving files, 25,895,876,318 bytes** before recipe, notices and manifest. Use this allowlist.

| Source revision | Serving files |
| --- | --- |
| [Lightricks at 8984fa2](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb) | `ltxv-2b-0.9.8-distilled.safetensors` (6,340,744,492 B, SHA-256 `76aa8c4786af752fa6f951947129d5290c3c6c0b2fadcadea6b5e114ae2cad8f`) · `ltxv-spatial-upscaler-0.9.8.safetensors` (505,024,432 B, SHA-256 `5b076031c6f860db9037a54f3bb819f10bfb5532ea26a6d30062292428a0c208`) |
| [PixArt at b89adad](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS/tree/b89adadeccd9ead2adcb9fa2825d3fabec48d404) | `text_encoder/config.json`, `text_encoder/model.safetensors.index.json`, and `text_encoder/model-{00001,00002}-of-00002.safetensors` (9,989,150,328 B and 9,060,119,392 B, SHA-256 `eb529f693f4b17773a24e787fcba29486d5e1700dadcc20bb91e4c8b00212d08` and `58f33f4acba7a5502b6b3e4cb7863f8fd503d5012016428099bb460c98e2fe77`). Include `tokenizer/added_tokens.json`, `tokenizer/special_tokens_map.json`, `tokenizer/spiece.model`, `tokenizer/tokenizer_config.json` |

Upload `LICENSE-LTX.txt`, the confirmed PixArt/T5 terms and notices, `ATTRIBUTION.md`, `ltxv-2b-0.9.8-distilled.yaml` with documented local-path adjustments, and `foxvid-publication.json` with source revisions and every serving file's relative path, byte count and SHA-256. Verify LFS SHA-256 and small-file Git blob IDs against Hub metadata before upload. Exclude prompt enhancers, temporal upscaler, FP8 alternatives, PixArt transformer/VAE and private input. Verify the approved access terms before transfer. Publish once with KaggleHub `model_upload` and return the immutable versioned handle and manifest. Verify visibility and any required agreement on a separate eligible account through supported Kaggle interfaces. On a separately authorized CPU preflight, verify the mounted file inventory and hashes, local tokenizer and encoder loading, and absence of Hub fetches. Revoke temporary credentials and clean staging. Register only a version that passes. Ordinary inference uses mounted files exclusively.

Apache-2.0 alternatives have different trade-offs. [Wan 2.2 TI2V 5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) offers a simpler first-frame path, with a heavier 50-step guided reference and no demonstrated arbitrary keyframe control here. [Wan FLF2V 14B](https://huggingface.co/Wan-AI/Wan2.1-FLF2V-14B-720P) targets endpoints but requires roughly 28 GB for 16-bit transformer weights alone. [Wan VACE 1.3B](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers) supports reference and masked controls with extra conditioning logic. None has verified FoxVid GPU or TPU support.

Prior research identified [LTX revision 8984fa2](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb) and [Wan TI2V revision b8fff73](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635) for evaluation. Check the separate LTX T5 encoder and upscaler. For Wan, check expanded timesteps, the single transformer and compressed VAE. Budget roughly 10 GB for 16-bit Wan transformer weights alone. Verify encoder placement, FP16 stability and native versus Diffusers layouts before adapter selection.
