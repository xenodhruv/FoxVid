# Architecture

| Component | Responsibility |
| --- | --- |
| `src/main.rs` | Parse requests, validate model and device metadata, invoke the official Kaggle CLI, and emit results or errors. |
| `src/lifecycle.rs` | Own submission state, serialize writes per account and state directory, correlate job IDs with Kaggle versions, fetch artifacts, and guard cleanup. |
| `models/` | Store bundled model metadata and exact public package handles. |
| `worker/run.py` | Resolve an attached model, run CPU preflight or GPU inference, and record output and timings on Kaggle. |

## Execution

1. `generate` resolves the model profile and rejects an unavailable device or missing package before contacting Kaggle. Dry runs return the job specification, notebook metadata and provider execution limit without saving a job or calling Kaggle.
2. The CLI writes a local submission intent and pushes a version of the private `<owner>/foxvid` notebook. A model input is pinned through `model_sources`. The CLI records Kaggle's acknowledged version. It rejects overlap and does not retry a push automatically.
3. The worker loads from Kaggle's shared mount with offline model settings. Remote internet access is available for Python dependencies. On CUDA, the worker checks the requested attention dimensions before loading weights and uses that backend for Wan's transformer. It writes a single MP4 and a manifest with denoising step count, sampled latent ranges, software versions, separate encoder load and forward timings, and peak process and CUDA memory. Maintainer preflight writes a small CPU verification report.
4. `status`, `logs`, and `fetch` use the exact recorded version. Fetch keeps data isolated by job and checks the expected artifact files.

The Wan worker creates a temporary environment with system packages and without `ensurepip`. Kaggle's base pip targets the worker interpreter with `--python`, keeping dependency changes isolated while reusing Kaggle's installed PyTorch. [pip interpreter targeting](https://pip.pypa.io/en/stable/topics/python-option/)

## CLI and lifecycle contracts

- Operational success returns JSON on stdout. Operational failures return JSON on stderr with an error code and nonzero exit status. Standard CLI parser diagnostics retain their native format. Pending output uses `artifacts_not_ready` and exit code 3.
- Preserve the default `.foxvid` directory or use one shared `--state-dir` per account. The local lock cannot order writes from independent machines or the Kaggle UI.
- `status` can reconcile an interrupted push only by matching the recorded source at the exact expected version. A denied version read never proves absence. Unconfirmed submissions block another push until reconciled or explicitly abandoned. Where both reads are unavailable, abandoning the intent requires an authenticated inventory without an exact match and a manual check of the notebook.
- `cleanup <legacy-job-id>` previews removal. `--confirm` deletes only a verified, terminal legacy notebook with required artifacts saved. Legacy bundles also require `--discard-bundle`. An exact inventory match with a denied read blocks cleanup. An unlisted legacy notebook with a 403 requires browser verification and `--acknowledge-absent` to record absence locally. A recorded deletion, or a 404 corroborated by the authenticated inventory, returns `already_absent`. A denied next-version read blocks deletion.

### Notebook discovery

`notebook-check` checks the Kaggle CLI identity, notebook access, and local ownership without submitting work. On a direct 403 or 404, FoxVid requires an authenticated owner's `kernels list --mine`, follows page tokens, and matches exact references. A normal 401, owner mismatch, denied listing, or malformed pagination stops the operation. A missing listing entry cannot rule out an unsaved draft. On first creation, verify both `foxvid` and the retired `foxvid-video` slug in Kaggle's **Your Work**, then use `--confirm-new-notebook`. A recorded history under an inaccessible slug also blocks recreation.

Reuse requires the authenticated owner, a private notebook with matching managed source, its numeric notebook ID, and an idle run. The submitted version comes from Kaggle's push response. Reuse does not query the speculative next version because that read can be denied even when there is no such version. The local lock and manual draft check cannot guard against changes made concurrently outside FoxVid.

The local runtime has no model weights or ML stack. The publication and adapter contracts are in [Models](MODELS.md). [Kaggle CLI kernel operations](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)

Explicit credential failures take precedence over ambiguous 403s during discovery. Renew a stale session through `uvx --with six kaggle auth login --force`, then reconcile any pending intent. Never replay a push on an authentication error.

For historical TPU jobs, `fetch` reads the exact notebook/version and checks the report format, kind, job ID and requested accelerator before saving. Read `probe_status` separately from provider completion. A copied script can repeat a job marker across notebooks. Keep external evidence separate by provider ID and version. For missing history, recover only against matching ownership, original intent and exact source. Block on conflicts.

## Private image input

`smoke --image frame.png` carries one still to a CPU run and verifies its bytes there. `generate --model ltx-video-2b-distilled --image frame.png` uses the same dataset lifecycle: the worker verifies the mounted SHA-256 before rendering, writes the verification into `manifest.json`, and `fetch` checks it against the job before `cleanup` may delete the input. Image-to-video is implemented but not yet live verified.

**Local normalization** (`src/image.rs`) happens before any Kaggle call. The source file is only read. FoxVid accepts one PNG up to 32 MiB, 4096 per side and 3840 × 2160 decoded pixels. It rejects truncated or corrupt data, animated PNG, non-sRGB gamma, and an ICC or chromaticity profile without an sRGB declaration. Output is a new 8-bit RGB PNG with no ancillary chunks, so text, EXIF and color metadata are removed. Palette, grayscale, low or 16-bit depth and opaque alpha are converted and listed in `transforms`. Transparent pixels need `--background`. `--pad-to WxH` centers the image on that background. FoxVid never crops or scales.

**Dataset lifecycle** (`src/input.rs`). Each job gets a new private dataset `<owner>/foxvid-input-<random>` holding only `frame-000000.png` and `foxvid-input.json`, which records the nonce, dimensions, transforms and SHA-256. The job spec in notebook source holds only the dataset reference, nonce, sizes and hashes.

1. After notebook discovery verifies the owner and an idle notebook, the CLI writes `job.json` and `dataset-intent`, then runs `datasets create` with licence `unknown`, which grants no rights. The first live attempt was refused with "Please select a valid license" for the documented `copyright-authors`. It accepts only a private acknowledgement at the requested address. A collision or a different address quarantines the job.
2. It polls for up to 180 s until status is `ready` at version 1. It then requires matching owner, slug, numeric ID and privacy, downloads exactly version 1, and compares the inventory and every SHA-256 with the plan. `dataset.json` records the binding.
3. The push requests `<owner>/<slug>/1`. Kaggle documents only `owner/slug` for `dataset_sources`. Live, it accepted the pinned form, but the pulled version metadata lists the unversioned reference. Kaggle therefore does not demonstrate exact version binding. FoxVid never creates a second version, and the worker's nonce and SHA-256 check is the binding: different bytes fail the run. Kaggle returning "not valid dataset sources" is reported as `input_not_attached`. The worker locates the mount by nonce, requires the exact file set, and checks sizes and SHA-256 before writing `smoke.json`. `fetch` compares that report with the job and records `input-verified`.
4. `cleanup JOB` previews deletion. `--confirm` deletes only after the exact version has ended and its verified report was fetched. A failed, abandoned or never-submitted job needs `--discard-input`. An abandoned push is first recovered by exact source, and the notebook must be idle. Cleanup re-reads owner, ID, version, inventory and hashes before `datasets delete`, then records deletion only after it has absence evidence. A public dataset with matching identity can be deleted. The local staging copy is then removed, and the receipt and hashes stay.

A 403 alone never counts as absence or deletion. Live Kaggle answered 403 both for a private slug that was never created and after a successful delete. Absence therefore needs a status 404, a `deleted` status, or a denied read plus a complete authenticated `datasets list --mine` inventory without the exact reference. A 404 on a follow-up read after a `ready` status does not count. An interrupted create is recovered by nonce and hashes. A 404 within ten minutes of the intent blocks cleanup. Deletion is not erasure. Kaggle's [privacy page](https://www.kaggle.com/privacy) could not be read for retention terms. Google's [general retention policy](https://policies.google.com/technologies/retention) describes about two months for full deletion and up to six months in backups. Whether it applies to Kaggle datasets is unverified. Earlier notebook versions keep their attachment metadata. Confirm retention with Kaggle before submitting real artwork.

Later modes add timed frames to the manifest's `frames` list. First/last and multi-keyframe input are not implemented.

## Workspace retention

State defaults to `.foxvid` under the current directory. Scratch directories are unique per operation and removed on normal return, including handled failures. A hard kill may leave scratch behind. Inspect stale directories before removing them. Set one absolute `FOXVID_STATE_DIR` for all clients of one account. Locks coordinate only processes sharing that directory. Serialize other writers externally, especially during first creation.

Fetch validates required files and applicable job IDs before publishing. A custom output replaces the default artifact destination for that retrieval. Identical files support replay. Different existing files block publication. Keep the manifest with the job. Successful retrieval normally drops managed submission metadata and scratch logs. Use `--keep-diagnostics` to retain those files. Failed submissions retain intent and source.

`prune JOB` previews local retirement of superseded worker source and metadata. Confirmation requires a matching version receipt, local default artifacts, idle verified current notebook, complete historical status and matching numeric ID and historical source. Custom-only outputs and unresolved jobs stay protected. Job records, requested outputs and latest source survive. Legacy remote cleanup is separate.

A maintainer TPU diagnostic can submit a private, single-cell notebook to the already verified notebook ID. It uses the same lock, intent, version receipt and exact-source recovery as script jobs. FoxVid compares the complete code cell on pull and accepts either notebook source representation used by Kaggle. A later GPU request still prepares a Python script with its registered model configuration. The diagnostic never creates a notebook and uses a fixed 300-second provider execution cap.
