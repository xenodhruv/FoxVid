# FoxVid

FoxVid is a headless CLI for running video inference on Kaggle. The Rust executable submits jobs and retrieves results. Model weights, ML dependencies, and inference stay remote.

## Current status

Kaggle CPU transport and deletion of a legacy smoke notebook have passed live tests. The earlier model preflight failed on an undeclared model attachment. The public-package flow has passed offline checks. A compatible native public package, its CPU preflight, and the first GPU render are still pending. TPU and image-to-video are research work.

## Setup

Install Rust to build from source. Use Kaggle's CLI for authentication.

```powershell
cargo build --locked
uvx --with six kaggle auth login
$env:FOXVID_OWNER = 'your-kaggle-username'
.\target\debug\foxvid.exe doctor
.\target\debug\foxvid.exe models
```

`doctor` checks quota. FoxVid uses `uvx --with six kaggle` by default. Set `FOXVID_KAGGLE` to an existing Kaggle executable if you have one. Kaggle credentials stay with the official client.

## Generation

After maintainers onboard a package, users select it by model ID.

```powershell
$run = .\target\debug\foxvid.exe generate --model wan-2.1-1.3b --prompt "A cat walking through a garden" --width 256 --height 160 --frames 17 --steps 12 | ConvertFrom-Json
.\target\debug\foxvid.exe fetch $run.job_id --wait --output garden.mp4
```

Today the GPU request returns `model_not_onboarded` before contacting Kaggle. An unsupported device is rejected locally too. Once registered, the pinned package goes into `model_sources` at submission. The worker requires the shared Kaggle model mount and loads it with offline model settings. Internet access is used for remote Python dependencies. Generation never downloads upstream weights or uses private bundles. Each run has a ten-minute limit and requests one render.

[Maintainer onboarding and first publication plan](docs/model-onboarding.md)

## Jobs and cleanup

FoxVid manages one private notebook, `<owner>/foxvid`. Each local job ID records a Kaggle version. Use the same `.foxvid` directory for all clients managing that account. FoxVid locks across discovery and submission, refuses overlapping runs, and can reconcile an interrupted push with `status <job-id>`. Avoid editing the managed notebook from another client. Kaggle's CLI exposes no conditional version update.

`status`, `logs`, and `fetch` use the recorded version. `fetch --wait` polls for up to 20 minutes. Set `--timeout-seconds` to change this limit. Pending jobs return `artifacts_not_ready` with exit code 3. Commands emit JSON and submission dry runs use no Kaggle compute.

Kaggle stores outputs by version while it retains them. Its CLI deletes whole notebooks, so FoxVid preserves the managed notebook history. Fetch important outputs promptly. `cleanup <legacy-job-id>` previews legacy removal. It checks ownership, terminal status, and whether output is still needed. Use `--confirm` after review. Legacy bundles also require `--discard-bundle`.

A recorded deletion or a Kaggle 404 reports `already_absent`. Kaggle 403 can also mean an access problem, so FoxVid reports `notebook_absence_unverified`. After checking deletion in the owner's browser, use `cleanup <legacy-job-id> --acknowledge-absent` to record it locally. This sends no deletion request.

[Kaggle kernel CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) · [Kaggle notebooks](https://www.kaggle.com/docs/notebooks)
