# FoxVid

FoxVid submits private video jobs to Kaggle using your own account. The Rust CLI packages jobs and retrieves artifacts. A Python worker handles inference on the remote machine. The first model is Wan 2.1 1.3B for text-to-video.

The local runtime needs the FoxVid executable and Kaggle authentication tooling. Rust is only needed to build from source. Model weights, ML dependencies, model loading, compilation, and inference belong in the remote runtime. Local registry entries contain metadata and source references. The CLI downloads only the selected reports, logs and rendered output.

## Quick start

Install Rust and `uv`. From this folder, build the CLI and authenticate once using Kaggle's browser flow.

```powershell
cargo build --locked
uvx --with six kaggle auth login
$env:FOXVID_OWNER = 'your-kaggle-username'
.\target\debug\foxvid.exe doctor
.\target\debug\foxvid.exe models
```

`doctor` checks quota without starting a runtime. FoxVid uses `uvx --with six kaggle` by default. To use an existing Kaggle executable, point `FOXVID_KAGGLE` at it. Kaggle credentials stay with the official client.

## Run a smoke test

```powershell
$run = .\target\debug\foxvid.exe smoke | ConvertFrom-Json
.\target\debug\foxvid.exe status $run.job_id
```

Fetch `smoke.json` as soon as the run completes.

```powershell
.\target\debug\foxvid.exe fetch $run.job_id --wait
```

This uses a private CPU run with a 120-second runtime limit. Add `--dry-run` to inspect the local request without submitting it.

## Generate an MP4

Kaggle CPU transport and deletion of a completed legacy smoke notebook have been verified live. The first model preflight failed because Kaggle refused an attachment requested after a scheduled run had started. The revised flow declares public models as pinned inputs at submission. The revised CPU preflight, current notebook reuse, and GPU inference still need live verification.

Use `preflight --weights owner/model/framework/variation/version` with a public Wan 2.1 T2V 1.3B Diffusers package in Kaggle Models. FoxVid resolves the mounted package with KaggleHub and checks its layout before installing the inference dependencies. There is currently no verified compatible native Kaggle package in the registry. The candidate from the failed run was published as a ComfyUI checkpoint.

Use `--upstream` to test the pinned public Diffusers checkpoint from Hugging Face. It downloads the checkpoint to temporary Kaggle storage on each upstream run. The public paths save a small preflight report and do not publish a private model package. Diffusers dependencies install in a temporary remote environment that uses Kaggle's existing PyTorch.

```powershell
.\target\debug\foxvid.exe preflight --upstream --dry-run
$prep = .\target\debug\foxvid.exe preflight --upstream | ConvertFrom-Json
.\target\debug\foxvid.exe fetch $prep.job_id --wait
```

After a successful CPU preflight, use the same job ID to validate a small GPU request. Submit it only when ready to spend accelerator quota.

```powershell
$renderArgs = @('generate', '--prepared', $prep.job_id, '--device', 'gpu', '--prompt', 'A cat walking through a garden', '--width', '256', '--height', '160', '--frames', '17', '--steps', '12')
.\target\debug\foxvid.exe @renderArgs --dry-run
$run = .\target\debug\foxvid.exe @renderArgs | ConvertFrom-Json
```

After completion:

```powershell
.\target\debug\foxvid.exe fetch $run.job_id --wait --output garden.mp4
```

The proof request is 17 frames at 16 fps. The GPU worker targets a T4 runtime, decodes the finished MP4 to verify it, and exits after a single render. The limit is ten minutes with no automatic resubmission.

For an explicitly offline GPU run, opt in with `preflight --private-bundle`. Use the completed version's Output view to create one private Kaggle dataset containing `preflight.json`, `wheels/`, and `weights/`. Pass `--bundle owner/dataset` with that preflight's job ID. Keep the dataset unchanged while jobs depend on it and remove it from Kaggle when it is no longer needed.

The TPU worker is experimental. Use `--device tpu --vidax-revision <full-commit-hash>` to opt in. It verifies that Kaggle exposed eight TPU devices before downloading fallback weights. It runs the Vidax JAX adapter with four-way tensor and two-way sequence parallelism. TorchTPU and image conditioning are future adapter work.

## Job contract

FoxVid uses one private Kaggle notebook, `<owner>/foxvid`. Each submission adds a version and gets a distinct local job ID in `.foxvid/`. Preserve this state directory and use the same one for each CLI process managing that account. FoxVid checks ownership and refuses a new submission while the notebook has an active run. It uses a local lock across discovery and submission. Avoid submitting versions of this managed notebook through Kaggle's UI, another machine, or an independent state directory. The Kaggle CLI exposes no conditional version update.

`status`, `logs`, and `fetch` address the recorded Kaggle version. Kaggle saves code, logs and outputs per version, with up to 20 GB of saved output per notebook run. Kaggle staff say notebook outputs do not count against private-data quota unless published as a dataset. Kaggle's CLI can list and download files by version, but deletion applies to an entire notebook. FoxVid keeps the managed notebook and limits saved artifacts to the requested video and small reports by default. Fetch important outputs while Kaggle still serves them. [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks) · [Kaggle staff quota discussion](https://www.kaggle.com/discussions/product-feedback/531750) · [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)

`fetch` returns `artifacts_not_ready` with exit code 3 if the job is queued or running. Add `--wait` to poll at five-second intervals for up to 20 minutes. Set `--timeout-seconds` to change that limit. The wait only monitors the run. Successful commands emit JSON on stdout and errors emit JSON on stderr.

After an interrupted push, run `status <job-id>` to recover a submission by comparing the exact Kaggle version's source with the saved request. FoxVid blocks another submission while an earlier push is unconfirmed. If the job ID was never printed, inspect the latest `job-*` directory in `.foxvid`. Use `cleanup <job-id>` to preview recovery. Confirm abandonment only after checking in Kaggle that the interrupted request ended without creating a run.

## Legacy notebook cleanup

Existing timestamp-named jobs still work through their original IDs. A completed legacy preflight can still be passed to `generate --prepared <job-id>` without a dataset. FoxVid checks that the source notebook still matches the completed preflight before attaching it.

```powershell
.\target\debug\foxvid.exe cleanup <legacy-job-id>
.\target\debug\foxvid.exe cleanup <legacy-job-id> --confirm
```

Cleanup previews by default. It checks the saved code against Kaggle, verifies that execution has stopped, and requires the result to be saved locally for completed runs. Legacy preflights also require `--discard-bundle` to confirm their weights and wheels are no longer needed. FoxVid checks known jobs that reference the bundle and blocks deletion while they may still be active. If a prior exact-name `foxvid-video` notebook exists, FoxVid blocks creation of `foxvid` until you resolve the old notebook in Kaggle. Its recorded jobs remain accessible by version while Kaggle retains them.

Dry runs inspect submission metadata without creating a local job or contacting Kaggle. Live verification of the reusable notebook and both accelerator profiles is still pending.

[Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) · [Kaggle terms](https://www.kaggle.com/terms) · [Wan GPU model](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) · [Vidax Wan TPU adapter](https://github.com/FlyingGiraffe/vidax/blob/main/docs/models/wan2_1.md)
