"""FV-017 review prototype. Run with small synthetic files only."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def prepare_t5_shard(source, destination, expected_keys, *, limit_bytes=16 << 20):
    """Prototype the FP16 execution format while keeping T5 wo weights in FP32."""
    source, destination = Path(source), Path(destination)
    if source.stat().st_size > limit_bytes:
        raise ValueError("Synthetic fixture exceeds the review prototype limit")
    if destination.exists():
        raise FileExistsError(destination)
    with safe_open(source, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        if keys != set(expected_keys):
            raise ValueError("Tensor names differ from the index")
        converted = {}
        for name in sorted(keys):
            tensor = handle.get_tensor(name)
            if tensor.is_floating_point() and tensor.dtype != torch.float32:
                raise ValueError(f"Expected FP32 source tensor {name}")
            target = torch.float32 if "wo" in name.split(".") else torch.float16
            result = tensor.to(target) if tensor.is_floating_point() else tensor
            if result.is_floating_point() and not torch.isfinite(result).all():
                raise ValueError(f"Non-finite T5 value in {name}")
            converted[name] = result
        metadata = dict(handle.metadata() or {}, format="pt")
        save_file(converted, destination, metadata=metadata)
    return sum(value.numel() * value.element_size() for value in converted.values())


def load_renderer(checkpoint, vae_cls, dit_cls, scheduler_cls, device, dtype, *,
                  open_checkpoint=safe_open):
    """Drop-in candidate for the three native .from_pretrained calls.

    Retain the native key transforms, config creation and VAE copy semantics.
    The caller still owns the ordinary upsampler and pipeline construction.
    """
    with open_checkpoint(checkpoint, framework="pt", device="cpu") as handle:
        configs = json.loads(handle.metadata()["config"])
        vae_keys, dit_keys = [], []
        for key in handle.keys():
            if key.startswith("vae."):
                vae_keys.append(key)
            elif key.startswith("model.diffusion_model."):
                dit_keys.append(key)
            else:
                raise ValueError(f"Unclassified tensor {key}")
        if not vae_keys or not dit_keys:
            raise ValueError("Missing native checkpoint namespace")
        vae = vae_cls.from_config(configs["vae"])
        vae.load_state_dict({key: handle.get_tensor(key) for key in vae_keys}, strict=True)
        vae = vae.to(device=device, dtype=dtype).eval()
        with torch.device("meta"):
            dit = dit_cls.from_config(configs["transformer"])
        dit.load_state_dict({key: handle.get_tensor(key) for key in dit_keys}, assign=True, strict=True)
        dit = dit.to(device=device, dtype=dtype).eval()
    scheduler = scheduler_cls.from_config(configs["scheduler"])
    return vae, dit, scheduler, configs.get("allowed_inference_steps")
