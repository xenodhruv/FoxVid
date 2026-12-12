"""Paste into a private Kaggle editor session with preinstalled JAX."""

import json
from time import perf_counter


def diagnose():
    import jax
    import jax.numpy as jnp
    import numpy as np

    def emit(**fields):
        print(json.dumps(fields), flush=True)

    try:
        devices = jax.local_devices(backend="tpu")
    except RuntimeError as error:
        emit(status="tpu_backend_unavailable", jax=jax.__version__,
             error=str(error), visible=[str(d) for d in jax.local_devices()])
        return
    ids = [d.id for d in devices]
    kinds = [d.device_kind for d in devices]
    emit(status="inventory", jax=jax.__version__, platforms=[d.platform for d in devices],
         ids=ids, kinds=kinds)
    if len(devices) != 8 or len(set(ids)) != 8 or any(d.platform != "tpu" for d in devices):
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
    for phase in ("first_call", "warm_call"):
        start = perf_counter()
        product, total = jax.block_until_ready(mapped(x, y))
        elapsed = perf_counter() - start
        product_ok = str(product.dtype) == "bfloat16" and np.all(np.asarray(product) == 32 * rank)
        total_ok = np.all(np.asarray(total) == 1152)
        emit(phase=phase, seconds=round(elapsed, 6), product_ok=bool(product_ok),
             collective_ok=bool(total_ok))
        if not (product_ok and total_ok):
            emit(status="incorrect_result")
            return
    emit(status="passed")


if __name__ == "__main__":
    diagnose()
