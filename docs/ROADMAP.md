# Roadmap

| Mission | Status | Evidence or acceptance |
| --- | --- | --- |
| CPU transport and legacy cleanup | Live verified | Retrieved the transport result. The owner verified that the legacy notebooks were removed. |
| Single-notebook lifecycle and public package wiring | Offline verified | The first live discovery hit a 403 before submission. Offline regression tests cover authenticated paginated discovery, initial creation, reuse, and cleanup denials. Live discovery and reuse are pending. |
| Publish the first compatible public package | Published, owner verified | The owner confirmed signed-out access, Apache-2.0 attribution, and cleanup of the publishing session and token. Local inspection confirmed 19 publication manifest entries and 28,928,887,859 serving bytes. |
| Verify the mounted public package and promote it | Awaiting live CPU preflight | Match mounted files against the verified publication manifest and require CPU prompt encoding, render model loading, and MP4 decoding. Confirm that a subsequent CPU smoke reuses the notebook and the previous report remains fetchable by version. |
| Retrieve the first GPU render | Pending | Run one approved small GPU job after onboarding. Retrieve and decode the MP4, then record timings and quota. |
| TPU and image-to-video | Research | Evaluate after the first GPU proof. Keep experimental hardware and input modes out of ordinary generation until verified. |

[Publication plan](MODELS.md) · [Benchmark record](BENCHMARKS.md)
