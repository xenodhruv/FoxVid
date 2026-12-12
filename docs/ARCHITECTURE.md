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

## Proposed private image input

Start with one optional PNG at frame zero plus prompt in the native LTX worker. Keep the job-ID and version receipt interfaces. Normalize one bounded still locally with a lightweight PNG codec, applying an explicit resize/pad policy and re-encoding RGB without metadata. Reject invalid dimensions, excessive decoded pixels, alpha without a specified background, and unsupported controls before upload. The attachment contains only `frame-000000.png` and a small manifest with size, frame index, strength and SHA-256. Keep the codec outside the Wan worker.

Use a CPU-only synthetic PNG to prove dataset attachment, exact mounted hash, privacy, and error recovery before exposing new options or using real artwork. Keep dataset identity in job state. Model files and private job inputs use separate attachments. Add repeatable timed anchors only after the first-frame job works. Reject unavailable modes explicitly, including nonzero anchor indices on the current Vidax adapter.

- Validate dimensions, decoded size, model-specific frame grid and ordered unique frame indices. Frame zero is the first image. The last timestamp is (frames − 1) / fps. Record normalized image hashes, transforms, indices and strengths. Never silently crop.
- Persist creation intent and a random resource nonce before upload. Use a new private per-job dataset with sanitized filenames and stripped metadata. Never reuse a colliding slug. Bind authenticated owner, provider ID, version and inventory to the job. Require bounded readiness and private visibility before submission. Verify the mounted bytes before inference. Reject unverified attachment semantics.
- Keep artwork, paths and secrets out of source, logs, public packages and output manifests. Check provider retention and prior-version exposure before accepting real artwork. Private deletion cannot guarantee historical erasure.
- On interruption reconcile by recorded identity and inventory. Quarantine ambiguous creates. Retain inputs through active runs and recovery. After verified retrieval or explicit discard of a failed or abandoned job, recheck ownership, privacy, version and dependencies. Preview deletion, require confirmation, and record the outcome. A denied read cannot prove deletion.

## Workspace retention

State defaults to `.foxvid` under the current directory. Scratch directories are unique per operation and removed on normal return, including handled failures. A hard kill may leave scratch behind. Inspect stale directories before removing them. Set one absolute `FOXVID_STATE_DIR` for all clients of one account. Locks coordinate only processes sharing that directory. Serialize other writers externally, especially during first creation.

Fetch validates required files and applicable job IDs before publishing. A custom output replaces the default artifact destination for that retrieval. Identical files support replay. Different existing files block publication. Keep the manifest with the job. Successful retrieval normally drops managed submission metadata and scratch logs. Use `--keep-diagnostics` to retain those files. Failed submissions retain intent and source.

`prune JOB` previews local retirement of superseded worker source and metadata. Confirmation requires a matching version receipt, local default artifacts, idle verified current notebook, complete historical status and matching numeric ID and historical source. Custom-only outputs and unresolved jobs stay protected. Job records, requested outputs and latest source survive. Legacy remote cleanup is separate.

A maintainer TPU diagnostic can submit a private, single-cell notebook to the already verified notebook ID. It uses the same lock, intent, version receipt and exact-source recovery as script jobs. FoxVid compares the complete code cell on pull and accepts either notebook source representation used by Kaggle. A later GPU request still prepares a Python script with its registered model configuration. The diagnostic never creates a notebook and uses a fixed 300-second provider execution cap.
