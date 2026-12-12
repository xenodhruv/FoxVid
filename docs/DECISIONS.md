# Decisions

| Decision | Reason and trade-off |
| --- | --- |
| Use a thin Rust CLI with the official Kaggle client and a remote Python worker. | Provider auth and ML dependencies have their own lifecycles. This avoids a local ML stack and a long-lived service, while making the CLI dependent on supported Kaggle client behavior. |
| Reuse a single private notebook and track explicit Kaggle versions. | Timestamp-based notebooks clutter the account and make recovery harder. Reuse trades parallel submissions for a predictable footprint and imposes a shared-state requirement. Version-level output deletion is unavailable through the current CLI. |
| Serve pinned native public Kaggle Models. | Public mounts avoid repeated upstream transfers and per-user private bundles. Direct upstream downloads during inference and private-bundle fallback were removed. Maintainers must onboard and verify compatible packages before users can render. |
| Gate each model and hardware pair in the registry. | A working CPU load does not establish accelerator compatibility. GPU and TPU can share weights where formats and operators allow it, with separate adapters and independent evidence. |
| Keep publication out of the inference CLI. | Public visibility, redistribution terms, and write credentials need review. A separate remote CPU publishing session avoids sending weights or publisher credentials through ordinary generation. |
| Keep allocation diagnostics separate from inference. | Retain versioned report reads. Defer probe submission and framework benchmarking until hardware is available. Any future maintainer probe needs a hard deadline, bounded output, process-tree teardown, sanitized inventory and verified results from every device. |
| Keep the Wan Diffusers checkpoint's schedule and probe efficient attention at the requested shape. | The 480p token count makes dense attention a memory risk. The worker rejects an unavailable backend before loading the checkpoint. Using the pinned schedule and reference prompt conditioning gives quality experiments a consistent starting point. |
| Carry private stills in a new private per-job dataset, normalized locally with `png` and `sha2`. | A dataset is Kaggle's supported private input attachment and is separate from public model packages. The per-job dataset can be checked at its single version and deleted after the job. `png` (pure Rust, image-rs project) decodes and re-encodes safely within allocation limits. `sha2` (RustCrypto) avoids custom hashing code. Python imaging stays off the laptop. Kaggle drops the dataset version pin from stored notebook metadata, so the worker's mounted-hash check is the binding evidence. |

See [Architecture](ARCHITECTURE.md) for runtime behavior and [Models](MODELS.md) for the publication workflow.
