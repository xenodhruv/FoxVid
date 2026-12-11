# Roadmap

| Mission | Status | Evidence or acceptance |
| --- | --- | --- |
| CPU transport and legacy cleanup | Live verified | Retrieved the transport result. The owner verified that the legacy notebooks were removed. |
| Single-notebook lifecycle and public package wiring | Offline verified | Local tests cover pinned submission metadata, early failures, and the generation gate. Mocked provider checks covered versioned fetches and cleanup ambiguity. Live reuse is still pending. |
| Publish or register the first compatible public package | Approved, awaiting account setup | The remote publisher is prepared. Verify the empty public destination and a CPU session with its temporary secret, then verify the uploaded files and mounted CPU preflight before registry promotion. |
| Retrieve the first GPU render | Pending | Run one approved small GPU job after onboarding. Retrieve and decode the MP4, then record timings and quota. |
| TPU and image-to-video | Research | Evaluate after the first GPU proof. Keep experimental hardware and input modes out of ordinary generation until verified. |

[Publication plan](MODELS.md) · [Benchmark record](BENCHMARKS.md)
