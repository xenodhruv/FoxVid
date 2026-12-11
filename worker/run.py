"""Kaggle worker embedded by the FoxVid CLI."""

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import time

GPU_PACKAGES = (
    "diffusers==0.36.0", "transformers==4.57.3", "accelerate>=1.2,<2",
    "huggingface-hub>=0.34,<1", "Pillow>=10,<13", "sentencepiece", "ftfy", "imageio-ffmpeg",
)
MODEL_COMPONENTS = ("scheduler", "tokenizer", "text_encoder", "transformer", "vae")


def install(*packages):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
                    "--disable-pip-version-check", "--retries", "0", *packages], check=True)


def validate_model_layout(root):
    if not (root / "model_index.json").is_file():
        raise ValueError(f"Missing Diffusers model_index.json in {root}")
    index = json.loads((root / "model_index.json").read_text(encoding="utf-8"))
    if index["_class_name"] != "WanPipeline":
        raise ValueError("Expected a text-to-video WanPipeline")
    transformer = json.loads((root / "transformer/config.json").read_text(encoding="utf-8"))
    if (transformer["num_layers"], transformer["num_attention_heads"],
            transformer["attention_head_dim"]) != (30, 12, 128):
        raise ValueError("The attached model is not the Wan 2.1 1.3B transformer")


def validate_model(root):
    from safetensors import safe_open

    validate_model_layout(root)
    for subfolder in ("transformer", "text_encoder", "vae"):
        folder = root / subfolder
        if not (folder / "config.json").is_file():
            raise ValueError(f"Missing {subfolder} config")
        files = sorted(folder.glob("*.safetensors"))
        if not files:
            raise ValueError(f"Missing {subfolder} safetensors")
        for shard_index in folder.glob("*.safetensors.index.json"):
            shards = set(json.loads(shard_index.read_text(encoding="utf-8"))["weight_map"].values())
            if not shards <= {file.name for file in files}:
                raise ValueError(f"Missing checkpoint shards in {subfolder}")
        for file in files:
            with safe_open(str(file), framework="pt") as shard:
                if not shard.keys():
                    raise ValueError(f"Empty checkpoint shard: {file.name}")
    for path in ("tokenizer/tokenizer_config.json", "scheduler/scheduler_config.json"):
        if not (root / path).is_file():
            raise ValueError(f"Missing {path}")


def load_wan(root, precision):
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

    vae = AutoencoderKLWan.from_pretrained(root, subfolder="vae", torch_dtype=torch.float32,
                                         use_safetensors=True, local_files_only=True)
    pipe = WanPipeline.from_pretrained(root, vae=vae, torch_dtype=precision,
                                      use_safetensors=True, local_files_only=True)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=8.0)
    return pipe


def verify_mp4(path, expected_frames):
    from imageio_ffmpeg import get_ffmpeg_exe

    result = subprocess.run([
        get_ffmpeg_exe(), "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0",
        "-progress", "pipe:1", "-f", "null", "-",
    ], check=True, capture_output=True, text=True)
    counts = [int(line.split("=", 1)[1]) for line in result.stdout.splitlines()
              if line.startswith("frame=")]
    if not counts or counts[-1] != expected_frames:
        raise RuntimeError(f"MP4 decode expected {expected_frames} frames, got {counts[-1:]}")


def preflight(spec, work_dir):
    started = time.perf_counter()
    root = attached_model(spec["weights"])
    validate_model_layout(root)
    resolved = time.perf_counter()
    install(*GPU_PACKAGES)
    installed = time.perf_counter()
    validate_model(root)
    files = [root / "model_index.json"]
    for component in MODEL_COMPONENTS:
        files.extend(file for file in (root / component).rglob("*") if file.is_file())
    inventory = {}
    for file in sorted(files):
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        inventory[file.relative_to(root).as_posix()] = {"size": file.stat().st_size, "sha256": digest}
    verified = time.perf_counter()

    import torch
    from diffusers.utils import export_to_video
    from PIL import Image

    pipe = load_wan(root, torch.float16)
    del pipe
    loaded = time.perf_counter()
    probe = Path("/kaggle/temp/foxvid-cpu-probe.mp4")
    export_to_video([Image.new("RGB", (256, 160), (50, 70, n)) for n in range(17)],
                    str(probe), fps=16)
    verify_mp4(probe, 17)
    report = {
        "format": 2, "status": "ok", "model": spec["model"], "adapter": spec["adapter"],
        "job_id": spec["job_id"], "package": spec["weights"], "upstream_source": spec["source"],
        "expected_upstream_revision": spec["upstream_revision"], "files": inventory,
        "dependencies": {name: version(name) for name in (
            "kagglehub", "torch", "diffusers", "transformers", "accelerate",
            "huggingface-hub", "Pillow", "safetensors", "imageio-ffmpeg",
        )},
        "timings": {
            "mount_resolution_seconds": resolved - started,
            "dependencies_seconds": installed - resolved,
            "file_validation_seconds": verified - installed,
            "cpu_model_loading_seconds": loaded - verified,
            "total_seconds": time.perf_counter() - started,
        },
    }
    (work_dir / "preflight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


def attached_model(handle):
    import kagglehub
    from kagglehub.config import is_kaggle_cache_disabled
    from kagglehub.exceptions import BackendError
    from kagglesdk.kaggle_env import is_in_kaggle_notebook

    if not is_in_kaggle_notebook() or is_kaggle_cache_disabled():
        raise RuntimeError("FoxVid requires Kaggle's shared model mount")
    try:
        root = Path(kagglehub.model_download(handle)).resolve()
    except BackendError as error:
        raise RuntimeError(
            f"Kaggle could not resolve the pre-attached model {handle}. "
            "Check the exact version and model_sources in the submission."
        ) from error
    mount = Path(os.environ.get("KAGGLE_CACHE_MOUNT_FOLDER", "/kaggle/input")).resolve()
    if root == mount or not root.is_relative_to(mount) or not root.is_dir():
        raise RuntimeError(f"Kaggle model {handle} did not resolve to a managed input mount")
    return root


def render_gpu(spec, output):
    started = time.perf_counter()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle did not allocate a CUDA device")
    print(f"Using {torch.cuda.get_device_name(0)}", flush=True)
    root = attached_model(spec["weights"])
    validate_model_layout(root)
    resolved = time.perf_counter()
    install(*GPU_PACKAGES)
    installed = time.perf_counter()
    from diffusers.utils import export_to_video

    validate_model(root)
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    pipe = load_wan(root, precision)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    loaded = time.perf_counter()
    with torch.inference_mode():
        frames = pipe(
            prompt=spec["prompt"],
            negative_prompt="blurry, jitter, subtitles, distorted anatomy, unstable background",
            width=spec["width"], height=spec["height"], num_frames=spec["frames"],
            num_inference_steps=spec["steps"], guidance_scale=6.0,
            generator=torch.Generator(device="cuda").manual_seed(spec["seed"]),
        ).frames[0]
    if len(frames) != spec["frames"]:
        raise RuntimeError(f"Expected {spec['frames']} frames, got {len(frames)}")
    rendered = time.perf_counter()
    export_to_video(frames, str(output), fps=16)
    exported = time.perf_counter()
    verify_mp4(output, spec["frames"])
    return {"dependencies_seconds": installed - resolved,
            "mount_resolution_seconds": resolved - started,
            "model_validation_and_loading_seconds": loaded - installed,
            "sample_and_decode_seconds": rendered - loaded,
            "export_seconds": exported - rendered,
            "verification_seconds": time.perf_counter() - exported}


def main(spec, work_dir):
    work_dir.mkdir(parents=True, exist_ok=True)
    if spec["kind"] == "smoke":
        (work_dir / "smoke.json").write_text(
            json.dumps({"status": "ok", "kind": "cpu-transport"}), encoding="utf-8"
        )
        print("FoxVid transport smoke passed.", flush=True)
        return

    if spec["kind"] == "preflight":
        preflight(spec, work_dir)
        return

    adapters = {"wan-diffusers": render_gpu}
    started = time.perf_counter()
    output = work_dir / "video.mp4"
    timings = adapters[spec["adapter"]](spec, output)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("The renderer did not produce an MP4")
    timings["worker_seconds"] = time.perf_counter() - started
    (work_dir / "manifest.json").write_text(json.dumps({
        "job": spec, "timings": timings, "fps": 16, "output": output.name,
    }, indent=2), encoding="utf-8")
    print(json.dumps(timings), flush=True)


if __name__ == "__main__":
    spec = json.loads(JOB_SPEC_JSON)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    if (spec["kind"] == "preflight" or spec.get("adapter") == "wan-diffusers") and not os.environ.get("FOXVID_WORKER_VENV"):
        environment = Path("/kaggle/temp/foxvid-venv")
        environment.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(environment)], check=True)
        result = subprocess.run([str(environment / "bin/python"), __file__],
                                env=dict(os.environ, FOXVID_WORKER_VENV="1"))
        sys.exit(result.returncode)
    main(spec, Path("/kaggle/working"))
