# Architecture

| Component | Responsibility |
| --- | --- |
| `src/main.rs` | Parse requests, validate model and device metadata, invoke the official Kaggle CLI, and emit results or errors. |
| `src/lifecycle.rs` | Own submission state, serialize writes per account and state directory, correlate job IDs with Kaggle versions, fetch artifacts, and guard cleanup. |
| `models/` | Store bundled model metadata and exact public package handles. |
| `worker/run.py` | Resolve an attached model, run CPU preflight or GPU inference, and record output and timings on Kaggle. |

## Execution

1. `generate` resolves the model profile and rejects an unavailable device or missing package before contacting Kaggle. Dry runs return planned metadata without saving a job or calling Kaggle.
2. The CLI writes a local submission intent and pushes a version of the private `<owner>/foxvid` notebook. A model input is pinned through `model_sources`. The CLI records Kaggle's acknowledged version. It rejects overlap and does not retry a push automatically.
3. The worker loads from Kaggle's shared mount with offline model settings. Remote internet access is available for Python dependencies. It writes a single MP4 and timing manifest, or a small CPU preflight report when requested by a maintainer.
4. `status`, `logs`, and `fetch` use the exact recorded version. Fetch keeps data isolated by job and checks the expected artifact files.

## CLI and lifecycle contracts

- Operational success returns JSON on stdout. Operational failures return JSON on stderr with an error code and nonzero exit status. Standard CLI parser diagnostics retain their native format. Pending output uses `artifacts_not_ready` and exit code 3.
- Preserve the default `.foxvid` directory or use one shared `--state-dir` per account. The local lock cannot order writes from independent machines or the Kaggle UI.
- `status` can reconcile an interrupted push by matching the recorded source against the expected provider version. Unconfirmed submissions block another push until reconciled or explicitly abandoned.
- `cleanup <legacy-job-id>` previews removal. `--confirm` deletes only a verified, terminal legacy notebook with required artifacts saved. Legacy bundles also require `--discard-bundle`. A 403 returns `notebook_absence_unverified`. After verifying deletion in Kaggle, `--acknowledge-absent` records absence locally. A previously recorded deletion or provider 404 returns `already_absent`. The managed notebook and its history are preserved.

The local runtime has no model weights or ML stack. The publication and adapter contracts are in [Models](MODELS.md). [Kaggle CLI kernel operations](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
