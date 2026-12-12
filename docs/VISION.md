# Original vision

FoxVid is now a portfolio archive. These were its development goals. See the [closure record](ROADMAP.md) for outcomes.

FoxVid gives people and AI agents a headless command for generating short shots on remote hardware. The priority is faithful motion from supplied artwork, especially anime. Preserve identity, linework, costume, lighting and composition. Story, layout, keyframe creation, editing and sound stay in other tools.

Aim for editable short shots, eventually at 720p or above. Measure [accepted shots per provider hour](BENCHMARKS.md#artwork-acceptance-target). MiniMax H3 was the final model investigated. Wan 1.3B and LTX 2B remain verified historical baselines.

## Goals

- Keep the laptop a control plane. The executable submits work, tracks jobs, and retrieves small reports and requested renders.
- Publish or register each model version once. Ordinary jobs reuse the public package through Kaggle's managed input mount.
- Make job ownership, accelerator use, failures, and output locations predictable for automation.
- Introduce each model or accelerator only after its compatibility and resource requirements can be reproduced.

## Non-goals

- Hosting a long-lived inference service or adding a UI.
- Running inference, staging model weights, or installing heavy ML dependencies on the user's laptop.
- A generic workflow engine, a ComfyUI dependency, or accelerator support inferred from a model's name.

## Engineering principles

Prefer small Rust components, explicit contracts, few dependencies, and tests that run without credentials. Keep cloud execution bounded and failures visible. Keep credentials in provider authentication tooling or runtime secrets, and disclose public publishing for approval before transferring artifacts.

Use [Architecture](ARCHITECTURE.md) for current contracts, [Decisions](DECISIONS.md) for rationale, and [Roadmap](ROADMAP.md) for proof status.
