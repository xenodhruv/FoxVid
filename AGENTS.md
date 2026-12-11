# Working on FoxVid

GitHub is the source of truth. Work in small, independently testable changes. Read [VISION](docs/VISION.md) and the relevant contract before editing.

- Keep the local CLI lightweight. Prefer idiomatic Rust and the standard library. Document why any new direct dependency is needed.
- Keep CLI outputs machine-readable and preserve job ownership, exact provider versions, and replay safety. Cover changed behavior with unit or integration tests that run without Kaggle.
- Keep weights and heavyweight ML tooling remote. Publishing is a separately approved maintainer activity. Keep secrets out of source, notebook content, logs, artifacts, and packages.
- Update affected documentation in the same commit. Record significant decisions in [DECISIONS](docs/DECISIONS.md). Use [ROADMAP](docs/ROADMAP.md) for status and [BENCHMARKS](docs/BENCHMARKS.md) for measured results.
- Before publishing changes, run formatting, tests, Clippy, and the relevant worker checks. Review the staged files for personal identifiers, credentials, local state, caches, and generated output.

```text
cargo fmt --check
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
```
