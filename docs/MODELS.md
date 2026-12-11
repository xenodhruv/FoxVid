# Models

## Registry and adapter contract

The bundled JSON in `models/` identifies each model and its task, licence, and adapter profiles. A runnable profile declares the adapter, accelerator preset, upstream source and revision, and an exact public `kaggle_model` handle in the form `owner/model/framework/variation/version`. A null handle blocks generation. The current CLI bundles one model registry entry.

An adapter consumes a mounted package in its expected layout. Wan Diffusers validates pipeline configuration, model dimensions, shard indexes and safetensor metadata before loading with `local_files_only`. CPU onboarding hashes the serving files and records the versions of key dependencies. Promotion requires a successful CPU report, an independently verified upstream file inventory, and permission to redistribute every included component. Ordinary users select the registered model ID.

## Remote publishing policy

Weights must travel directly from the upstream host to a remote Kaggle CPU publishing environment and then to public Kaggle Models. An officially supported server-side import is also acceptable. All heavyweight downloads, validation, packaging, conversion and uploading occur remotely. The laptop only handles source, metadata and small reports.

Use a dedicated private publishing session, or an approved server-side import. Publishing credentials must enter the session through Kaggle Secrets or the remote runtime's secret manager. Keep credentials out of notebook source and saved state, logs, command arguments, and the staged model directory. Inference jobs never receive publisher credentials.

## First package candidate

Use the Wan-AI Wan 2.1 T2V 1.3B Diffusers release at revision `0fad780a534b6463e45facd96134c9f345acfa5b`. Its card lists Apache-2.0 and the pinned repository shows about 28.9 GB including auxiliary files. Preserve the official formats. The package includes `model_index.json` and the full `scheduler/`, `tokenizer/`, `text_encoder/`, `transformer/`, and `vae/` directories. Exclude demo assets and caches. Include source attribution, the license text, any applicable notices, and the pinned revision. Review component-specific notices and Kaggle's terms before publishing. [Pinned upstream repository](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b) · [Wan license](https://github.com/Wan-Video/Wan2.1/blob/main/LICENSE.txt) · [Kaggle terms](https://www.kaggle.com/terms)

No compatible native package has been verified. The Kaggle Wan-AI page is a linked Hugging Face listing with no confirmed native versioned handle. The community Wan package previously tested is used as a ComfyUI checkpoint. Neither is registered. [Linked upstream listing](https://www.kaggle.com/refs/hf-model/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/code) · [Community model usage](https://www.kaggle.com/code/pengcanlyu/wan2-1-i2v-comfyui/input)

## Publishing routes

| Route | What is verified |
| --- | --- |
| Model UI, Link | Kaggle documents creating a model from a remote URL, GitHub, or a Cloud Storage bucket. Use a signed-in account with permission to publish the model. Preservation of the nested Hugging Face tree and support for all large file redirects remain unverified. |
| Model UI, Notebook output | The uploader has a Notebook output option. It requires access to the saved output and destination. The upstream tree is around 28.9 GB and Kaggle documents up to 20 GB of notebook output. Full-checkpoint staging should use session scratch disk. |
| KaggleHub, Kaggle CPU | `model_upload` reads a directory on the machine running Python and streams its files to Kaggle before creating a variation or version. It takes an unversioned model handle. The runtime needs outbound access, scratch storage, and a Kaggle API token authorized for that namespace. In an interactive Kaggle notebook, use a Kaggle Secret via `UserSecretsClient().get_secret(...)` and set `KAGGLE_API_TOKEN` in process. This repository has not tested account-specific upload privileges or scheduled notebook secret delivery. |

[Kaggle model docs](https://www.kaggle.com/docs/models) · [Model import badge](https://www.kaggle.com/progression/badges) · [Model uploader screens](https://static1.squarespace.com/static/5c736666e5ceec0ea04a4f48/t/69ef433e236f0579504639dab31af40ea061/1777287998722/The%2BKaggle%2BBook%2B-%2BBojan.pdf) · [Notebook output limits](https://www.kaggle.com/docs/notebooks) · [KaggleHub auth and uploading](https://github.com/Kaggle/kagglehub) · [Kaggle notebook secrets](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)

Kaggle announces a 200 GB public upload limit and a separate 200 GB private-model allowance. KaggleHub creates a missing model container as private, so pre-create the public destination and verify its visibility before transferring weights. Check account private-model usage before and after publication if the account displays it. No live quota comparison has been run. [Kaggle announcement](https://www.kaggle.com/product-announcements/512322) · [KaggleHub creation source](https://github.com/Kaggle/kagglehub/blob/main/src/kagglehub/models_helpers.py)

## Proposed publication, pending approval

1. Agree on the namespace and slug `<owner>/wan2-1-t2v-1-3b-diffusers/pytorch/official`. Check publisher access and the licence and notices. Use Kaggle's model UI or `kaggle models create -p <metadata-dir>` with `model-metadata.json` containing `ownerSlug`, `slug`, `title`, `description` and `isPrivate: false`. Verify that the destination is public before staging weights. Stop if it requires a private weight upload first. [Kaggle model CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/models.md)
2. In an internet-enabled remote CPU session with enough scratch disk, fetch official serving files once from the pinned revision. Verify sizes and SHA-256. Use pinned upstream LFS SHA-256 for large files and pinned Git blobs for small files. Preserve the directory layout and record checksums. Keep all weights outside saved notebook outputs and leave credentials and caches out of the upload directory.
3. In that session, call `kagglehub.model_upload(handle, staged_directory, license_name="Apache 2.0")` with the four-part handle. After processing, verify visibility from a signed-out browser, inspect the file inventory and licence/card, and record the five-part versioned handle. Leave the dedicated publication runtime out of the generation notebook lifecycle.
4. Submit one CPU-only `foxvid preflight --model wan-2.1-1.3b --weights <versioned-handle>`. Fetch its small report and compare every serving-file digest against the verified source inventory. The report checks adapter layout, loading, dependencies, and a local MP4 encode/decode. Its expected upstream revision is a claim until the hashes match. Only then write the verified handle to `profiles.gpu.kaggle_model` and seek approval for the first GPU proof.

## Accelerator compatibility

GPU uses PyTorch/Diffusers. TorchTPU could reuse the Diffusers files if its Wan operators, precision and Kaggle runtime are validated. Vidax's Wan 2.1 example expects the native DiT safetensors and separate VAE/T5 PyTorch checkpoints. Sharing the Diffusers package would need a verified reader or mapping. TPU remains unavailable. [TorchTPU](https://github.com/google-pytorch/torch_tpu) · [Vidax Wan interface](https://github.com/FlyingGiraffe/vidax/blob/main/docs/models/wan2_1.md)
