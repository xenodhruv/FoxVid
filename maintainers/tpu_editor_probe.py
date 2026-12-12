"""Check actual TPU hardware with Kaggle's preinstalled runtime."""

import json
from pathlib import Path
from time import perf_counter


def diagnose(emit):
    import jax
    import jax.numpy as jnp
    import numpy as np

    try:
        devices = jax.local_devices(backend="tpu")
    except RuntimeError as error:
        emit(status="tpu_backend_unavailable", jax=jax.__version__,
             error=str(error), visible=[str(d) for d in jax.local_devices()])
        return
    ids = [d.id for d in devices]
    kinds = [d.device_kind for d in devices]
    topology = [{"id": d.id, "coords": list(d.coords), "core_on_chip": d.core_on_chip,
                 "process_index": d.process_index} for d in devices]
    emit(status="inventory", jax=jax.__version__, platforms=[d.platform for d in devices],
         ids=ids, kinds=kinds, topology=topology)
    if (len(devices) != 8 or len(set(ids)) != 8 or any(d.platform != "tpu" for d in devices)
            or any("v5e" not in kind.lower() and "v5 lite" not in kind.lower() for kind in kinds)):
        emit(status="unexpected_device_inventory")
        return

    def compute(x, y):
        product = x.astype(jnp.bfloat16) @ y.astype(jnp.bfloat16)
        total = jax.lax.psum(product.astype(jnp.float32), "devices")
        return product, total

    mapped = jax.pmap(compute, axis_name="devices", devices=devices)
    rank = np.arange(1, 9, dtype=np.float32)[:, None, None]
    x = np.ones((8, 32, 32), dtype=np.float32) * rank
    y = np.ones_like(x)
    start = perf_counter()
    executable = mapped.lower(x, y).compile()
    emit(phase="lower_and_compile", seconds=round(perf_counter() - start, 6))
    expected = (x @ y)
    for phase in ("first_execution", "warm_execution"):
        start = perf_counter()
        product, total = jax.block_until_ready(executable(x, y))
        elapsed = perf_counter() - start
        product_ok = str(product.dtype) == "bfloat16" and np.array_equal(np.asarray(product), expected)
        total_ok = np.all(np.asarray(total) == expected.sum(axis=0))
        expected_devices = set(devices)
        sharded = all({shard.device for shard in result.addressable_shards} == expected_devices
                      and len(result.addressable_shards) == 8
                      and not result.is_fully_replicated for result in (product, total))
        emit(phase=phase, seconds=round(elapsed, 6), product_ok=bool(product_ok),
             collective_ok=bool(total_ok), sharded_across_eight=sharded)
        if not (product_ok and total_ok and sharded):
            emit(status="incorrect_result")
            return
    memory = {}
    for device in devices:
        try:
            stats = device.memory_stats() or {}
            memory[str(device.id)] = {key: stats[key] for key in
                                      ("bytes_limit", "bytes_in_use", "peak_bytes_in_use") if key in stats}
        except (RuntimeError, NotImplementedError):
            memory[str(device.id)] = {}
    emit(status="passed", memory=memory)


if __name__ == "__main__":
    events = []

    def emit(**fields):
        events.append(fields)
        print(json.dumps(fields), flush=True)

    try:
        diagnose(emit)
    except Exception as error:
        emit(status="runtime_error", error=f"{type(error).__name__}: {error}")
    if "DIAGNOSTIC_JOB" in globals():
        report = {"format": 1, "kind": "tpu_diagnostic", "job_id": globals()["DIAGNOSTIC_JOB"],
                  "requested": "TpuV5E8", "status": events[-1]["status"], "events": events}
        Path("/kaggle/working/probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
