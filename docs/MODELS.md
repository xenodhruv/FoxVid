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

Evaluate **[LTX-Video 2B 0.9.8 distilled](https://github.com/Lightricks/LTX-Video)** first. Its pipeline accepts timed images including start, middle and end anchors. A short distilled schedule with guidance 1 makes it attractive for iteration. Anchor fidelity and anime line stability remain unmeasured. The [reference recipe](https://github.com/Lightricks/LTX-Video/blob/main/configs/ltxv-2b-0.9.8-distilled.yaml) uses two passes, spatial upscaling, a separate text encoder and BF16. Disable optional prompt enhancement and prove offline loading. T4 needs a validated precision and memory plan. [Vidax](https://github.com/FlyingGiraffe/vidax/blob/main/docs/benchmarking.md) reports v4-8 text generation, which leaves Kaggle v5e-8 image conditioning unverified.

Distribution is gated. Check the [version-specific licence](https://huggingface.co/Lightricks/LTX-Video) and [0.X terms](https://static.lightricks.com/legal/LTX-Video-Open-Weights-License-0.X.pdf), including enforceable downstream use restrictions, notices, agreement copies and commercial terms at $10M annual revenue. Verify every component and Kaggle's ability to carry the terms before considering public redistribution. No approval, package or registry entry exists for this candidate in FoxVid.

Apache-2.0 alternatives have different trade-offs. [Wan 2.2 TI2V 5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) offers a simpler first-frame path, with a heavier 50-step guided reference and no demonstrated arbitrary keyframe control here. [Wan FLF2V 14B](https://huggingface.co/Wan-AI/Wan2.1-FLF2V-14B-720P) targets endpoints but requires roughly 28 GB for 16-bit transformer weights alone. [Wan VACE 1.3B](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers) supports reference and masked controls with extra conditioning logic. None has verified FoxVid GPU or TPU support.

Prior research identified [LTX revision 8984fa2](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb) and [Wan TI2V revision b8fff73](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635) for evaluation. Check the separate LTX T5 encoder and upscaler. For Wan, check expanded timesteps, the single transformer and compressed VAE. Budget roughly 10 GB for 16-bit Wan transformer weights alone. Verify encoder placement, FP16 stability and native versus Diffusers layouts before adapter selection.
