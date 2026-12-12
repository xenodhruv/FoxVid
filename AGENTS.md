# Working on FoxVid

GitHub is the source of truth. Work in small, independently testable changes. Read [VISION](docs/VISION.md) and the relevant contract before editing.

- Work sequentially on `main`, the sole permanent branch. Use temporary branches only when necessary. Verify integration and preserve unique work before removing them. Never force-push.
- Default to workspace-local state and scratch. Use one shared absolute state directory for concurrent clients of the same account. Independent directories and machines cannot coordinate through local locks.
- Preserve original artwork, requested outputs, active intents and current ownership evidence. Prefer a single delivered render. Retain diagnostics explicitly. Inventory disk usage and preview historical cleanup before removing verified disposable files. Keep caches, credentials and local state out of Git.

- Keep the local CLI lightweight. Prefer idiomatic Rust and the standard library. Document why any new direct dependency is needed.
- Keep CLI outputs machine-readable and preserve job ownership, exact provider versions, and replay safety. Cover changed behavior with unit or integration tests that run without Kaggle.
- Keep weights and heavyweight ML tooling remote. Publishing is a separately approved maintainer activity. Keep secrets out of source, notebook content, logs, artifacts, and packages.
- Update affected documentation in the same commit. Record significant decisions in [DECISIONS](docs/DECISIONS.md). Use [ROADMAP](docs/ROADMAP.md) for status and [BENCHMARKS](docs/BENCHMARKS.md) for measured results.
- Before publishing changes, run formatting, tests, Clippy, and the relevant worker checks. Review the staged files for personal identifiers, credentials, local state, caches, and generated output.

## End-to-end verification

1. Implement the change, build the CLI, and run the offline checks.
2. Run the actual CLI against Kaggle using its existing authentication. Retrieve the exact job version's status, logs, and required artifacts yourself.
3. Diagnose failures from the observed evidence. Fix the cause, then run a bounded retest on the existing managed notebook. Start with read-only checks and CPU when permitted. Require owner approval before allocating GPU or TPU resources. Never retry a failed job blindly or stage model weights locally.
4. Verify the actual acceptance criteria and record measured results. Update the relevant docs and benchmarks, then commit and publish verified changes. Mocked tests are regression evidence only. Mark blocked or unverified live work explicitly.

Use supported permission requests when the execution environment blocks a required live check. Explain the exact policy or connection failure if an authorized path remains unavailable. Request owner intervention only for the steps that require it. Keep credentials under the official client or provider secret manager.

```text
cargo fmt --check
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
```
