# FoxVid

FoxVid is a headless CLI for running video inference on Kaggle. The Rust executable submits jobs and retrieves results. Model weights, ML dependencies, and inference stay remote.

## Current status

CPU transport has passed live testing. The first public model package is published. Its mounted CPU preflight and the first GPU render are pending. TPU and image-to-video are research work. See the [roadmap](docs/ROADMAP.md) for evidence and blockers.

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

Today the request returns `model_not_onboarded` before contacting Kaggle. Generation requires an existing pinned public Kaggle package and uses one remote job per render. The GPU runtime limit is ten minutes.

## Jobs

Keep the same `.foxvid` state directory when using `status`, `logs`, or `fetch` with a job ID. `fetch --wait` polls for up to 20 minutes by default. Submission dry runs use no Kaggle compute. See [Architecture](docs/ARCHITECTURE.md) for error codes, notebook reuse, and cleanup.

Before the first submission, run `foxvid notebook-check`. If both `foxvid` and `foxvid-video` are absent from your Kaggle work, including drafts, pass `--confirm-new-notebook` on that first submission. The check itself never starts compute.

## Project docs

[Vision](docs/VISION.md) · [Architecture](docs/ARCHITECTURE.md) · [Decisions](docs/DECISIONS.md) · [Models and publishing](docs/MODELS.md) · [Benchmarks](docs/BENCHMARKS.md) · [Roadmap](docs/ROADMAP.md)

[Kaggle kernel CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) · [Kaggle notebooks](https://www.kaggle.com/docs/notebooks)
