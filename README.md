# FoxVid

FoxVid is a headless CLI for running video inference on Kaggle. The Rust executable submits jobs and retrieves results. Model weights, ML dependencies, and inference stay remote.

## Current status

MiniMax H3 is the primary production target. The dual-T4 route has an offline prototype and awaits licensing and live qualification. Wan 1.3B and LTX 2B are verified historical baselines. See the [H3 deployment plan](docs/MODELS.md#minimax-h3-production-target).

CPU transport, mounted model preflight, and GPU text-to-video have passed live testing. Wan produced one recognizable 480p clip on T4. Faithful animation of supplied artwork is the [product goal](docs/VISION.md). Private image transport passed a live CPU test with a synthetic image. The LTX-Video 2B distilled image-to-video adapter is implemented and passes offline checks, and produced its first live clip on two T4s from a synthetic keyframe: coherent, on-model motion in about 3.5 minutes of worker time. FV-016 added end-frame and intermediate keyframes and warm multi-clip batches: with keyframes, owner-approved anime stills stay on-model, though in-betweens can read as cross-fades. TPU allocation is a critical unresolved blocker. See the [benchmarks](docs/BENCHMARKS.md).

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

If a Windows workspace sandbox blocks writes to uv's default directories, set `UV_CACHE_DIR` and `UV_TOOL_DIR` to writable directories such as `.uv-cache` and `.uv-tools` inside the workspace. This leaves the Kaggle login in its existing location.

## Generation

After maintainers onboard a package, users select it by model ID.

```powershell
$run = .\target\debug\foxvid.exe generate --model wan-2.1-1.3b --prompt "A cat walking through a garden" --width 832 --height 480 --frames 33 --steps 50 --seed 42 --timeout-seconds 1500 | ConvertFrom-Json
.\target\debug\foxvid.exe fetch $run.job_id --wait --timeout-seconds 3600 --output garden.mp4
```

Image-to-video uses a keyframe PNG with the output's aspect ratio (3:2 for the default 576 × 384). Pad it with `--pad-to WxH --background RRGGBB` if needed; FoxVid never crops artwork. The keyframe travels through a temporary private dataset, as in the transport test, and the worker checks its SHA-256 before rendering.

```powershell
$run = .\target\debug\foxvid.exe generate --model ltx-video-2b-distilled --image keyframe.png --prompt "She blinks slowly and her hair sways" --timeout-seconds 900 | ConvertFrom-Json
.\target\debug\foxvid.exe fetch $run.job_id --wait --timeout-seconds 3600 --output shot.mp4
.\target\debug\foxvid.exe cleanup $run.job_id --confirm
```

LTX uses its fixed distilled schedule, so it takes no `--steps`. Defaults are 576 × 384, 49 frames, 24 fps and seed 42. Add `--end end.png` to anchor the last frame and `--keyframe 24=middle.png` (repeatable) for intermediate frames. All keyframes need the output aspect ratio and the same size; nothing is cropped.

To render several clips with one model load, describe them in a JSON file and run `foxvid batch clips.json`:

```json
{"width": 736, "height": 416, "pad_to": "1679x949", "background": "645060",
 "clips": [
  {"prompt": "She smiles", "seed": 42, "image": "start.png"},
  {"prompt": "She smiles", "seed": 42, "image": "start.png", "end": "end.png"},
  {"prompt": "She smiles", "seed": 42, "image": "start.png", "keyframes": {"24": "middle.png"}, "end": "end.png"}
 ]}
```

`fetch` returns each clip, and recovers the finished ones if a later clip fails. See [keyframes and batches](docs/ARCHITECTURE.md#keyframe-conditioning-and-warm-batches).

Generation requires a pinned Kaggle package and uses one remote job per render. `generate --timeout-seconds` sets Kaggle's execution cap and defaults to 600 seconds. The example sets a longer cap for the measured 480p profile. `generate --dry-run` shows the exact request, accelerator and cap before submission.

## Jobs

Keep the same `.foxvid` state directory when using `status`, `logs`, or `fetch` with a job ID. `fetch --wait` polls for up to 20 minutes by default. Submission dry runs use no Kaggle compute. See [Architecture](docs/ARCHITECTURE.md) for error codes, notebook reuse, and cleanup.

`fetch --output garden.mp4` delivers the video directly to the chosen path. Use `--keep-diagnostics` on first retrieval to retain the provider log and submission metadata. Preview local cleanup with `foxvid prune <job-id>` and add `--confirm` to apply it. Clients running from different folders must share the same absolute `FOXVID_STATE_DIR` to coordinate.

Before the first submission, run `foxvid notebook-check`. If both `foxvid` and `foxvid-video` are absent from your Kaggle work, including drafts, pass `--confirm-new-notebook` on that first submission. The check itself never starts compute.

## Private image transport test

`smoke --image frame.png` normalizes one PNG locally, uploads it to a new private per-job dataset, and has a CPU run verify the mounted SHA-256. Add `--dry-run` to validate the image and see the plan without contacting Kaggle. After `fetch`, run `foxvid cleanup <job-id>` to preview deletion of the temporary dataset and add `--confirm` to delete it. Your source file is never modified. See [private image input](docs/ARCHITECTURE.md#private-image-input).

## Project docs

[Vision](docs/VISION.md) · [Architecture](docs/ARCHITECTURE.md) · [Decisions](docs/DECISIONS.md) · [Models and publishing](docs/MODELS.md) · [Benchmarks](docs/BENCHMARKS.md) · [Roadmap](docs/ROADMAP.md)

[Kaggle kernel CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) · [Kaggle notebooks](https://www.kaggle.com/docs/notebooks)
