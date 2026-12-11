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
