"""Kaggle worker embedded by the FoxVid CLI."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

WAN_REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
LEGACY_GPU_PACKAGES = (
    "diffusers==0.36.0", "transformers==4.57.3", "accelerate>=1.2,<2",
    "sentencepiece", "ftfy", "imageio-ffmpeg",
)
GPU_PACKAGES = LEGACY_GPU_PACKAGES + ("huggingface-hub>=0.34,<1", "Pillow>=10,<13")
WAN_PATTERNS = [
    "model_index.json", "scheduler/*", "tokenizer/*",
    "text_encoder/*.json", "text_encoder/*.safetensors",
    "transformer/*.json", "transformer/*.safetensors",
    "vae/*.json", "vae/*.safetensors",
]


def install(*packages):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
                    "--disable-pip-version-check", "--retries", "0", *packages], check=True)


def stage_wheels(directory):
    directory.mkdir(parents=True)
    report = Path("/kaggle/temp/foxvid-pip-report.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    pip = [sys.executable, "-m", "pip"]
    subprocess.run(pip + ["install", "--dry-run", "--report", str(report), "--quiet",
                          "--only-binary=:all:", *GPU_PACKAGES], check=True)
    resolved = json.loads(report.read_text(encoding="utf-8"))["install"]
    needed = [f"{row['metadata']['name']}=={row['metadata']['version']}" for row in resolved]
    subprocess.run(pip + ["download", "--quiet", "--only-binary=:all:", "--no-deps",
                          "--dest", str(directory), *GPU_PACKAGES, *needed], check=True)
    install_wheels(directory)


def install_wheels(directory, packages=GPU_PACKAGES):
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-index",
                    "--retries", "0", "--disable-pip-version-check",
                    "--find-links", str(directory), *packages], check=True)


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


def compact_model(source, destination):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    # Make the pinned fallback fit within Kaggle's saved-output storage limit.
    for file in source.rglob("*"):
        relative = file.relative_to(source)
        if not file.is_file() or ".cache" in relative.parts:
            continue
        output = destination / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        if file.suffix == ".safetensors" and relative.parts[0] in ("transformer", "text_encoder"):
            with safe_open(str(file), framework="pt") as shard:
                weights = {}
                for key in shard.keys():
                    weight = shard.get_tensor(key)
                    weights[key] = weight.to(torch.bfloat16) if weight.dtype == torch.float32 else weight
                save_file(weights, str(output), metadata={"format": "pt"})
                del weights
        else:
            shutil.copyfile(file, output)
    for index in destination.glob("*/*.safetensors.index.json"):
        manifest = json.loads(index.read_text(encoding="utf-8"))
        manifest.setdefault("metadata", {})["total_size"] = sum(
            (index.parent / name).stat().st_size for name in set(manifest["weight_map"].values())
        )
        index.write_text(json.dumps(manifest), encoding="utf-8")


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
    distribution = spec["distribution"]
    if spec["weights"]:
        root = attached_model(spec["weights"])
        validate_model_layout(root)
    if distribution == "private":
        stage_wheels(work_dir / "wheels")
    else:
        install(*GPU_PACKAGES)
    installed = time.perf_counter()

    if not spec["weights"]:
        root = weights(spec, revision=WAN_REVISION, patterns=WAN_PATTERNS)
    validate_model(root)
    if distribution == "private":
        compact_model(root, work_dir / "weights")
        root = work_dir / "weights"
        validate_model(root)
    resolved = time.perf_counter()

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
        "format": spec["format"], "status": "ok", "model_source": spec["source"],
        "job_id": spec["job_id"],
        "model_revision": WAN_REVISION, "weights": spec["weights"], "distribution": distribution,
        "timings": {
            "dependencies_seconds": installed - started,
            "weight_resolution_seconds": resolved - installed,
            "cpu_model_loading_seconds": loaded - resolved,
            "total_seconds": time.perf_counter() - started,
        },
    }
    (work_dir / "preflight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


def attached_model(handle):
    import kagglehub
    from kagglehub.exceptions import BackendError

    try:
        return Path(kagglehub.model_download(handle))
    except BackendError as error:
        raise RuntimeError(
            f"Kaggle could not resolve the pre-attached model {handle}. "
            "Check the exact version and model_sources in the submission."
        ) from error


def weights(spec, *, revision, patterns):
    if spec["weights"]:
        return attached_model(spec["weights"])

    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=spec["source"], revision=revision, allow_patterns=patterns,
        local_dir="/kaggle/temp/foxvid-weights",
    ))


def private_bundle(spec):
    source = spec["prepared_dataset"] or spec["prepared_kernel"]
    markers = [file for file in Path("/kaggle/input").rglob("preflight.json")
               if source.split("/", 1)[1] in file.parts]
    if len(markers) != 1:
        raise RuntimeError(f"Expected one attached CPU preflight, found {markers}")
    report = json.loads(markers[0].read_text(encoding="utf-8"))
    if (report["status"] != "ok" or report["format"] != spec["preflight_format"]
            or report["model_source"] != spec["source"] or report["weights"] != spec["weights"]
            or report["model_revision"] != WAN_REVISION
            or (spec["prepared_dataset"] and report.get("job_id") != spec["prepared_job_id"])):
        raise RuntimeError("The attached CPU preflight differs from the submitted GPU job")
    packages = GPU_PACKAGES if report.get("distribution") else LEGACY_GPU_PACKAGES
    return markers[0].parent, packages


def render_gpu(spec, output):
    started = time.perf_counter()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle did not allocate a CUDA device")
    print(f"Using {torch.cuda.get_device_name(0)}", flush=True)
    if spec["distribution"] == "private":
        bundle, packages = private_bundle(spec)
        install_wheels(bundle / "wheels", packages)
    else:
        install(*GPU_PACKAGES)
    installed = time.perf_counter()
    from diffusers.utils import export_to_video

    if spec["distribution"] == "private" and not spec["weights"]:
        root = bundle / "weights"
    else:
        root = weights(spec, revision=WAN_REVISION, patterns=WAN_PATTERNS)
    validate_model(root)
    resolved = time.perf_counter()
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
    return {"dependencies_seconds": installed - started,
            "weight_resolution_seconds": resolved - installed,
            "model_loading_seconds": loaded - resolved,
            "sample_and_decode_seconds": rendered - loaded,
            "export_seconds": exported - rendered,
            "verification_seconds": time.perf_counter() - exported}


def render_tpu(spec, output):
    repo = Path("/kaggle/temp/foxvid-vidax")
    repo.parent.mkdir(parents=True, exist_ok=True)
    revision = spec["vidax_revision"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "fetch", "--depth=1",
                    "https://github.com/FlyingGiraffe/vidax.git", revision], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "--detach", "FETCH_HEAD"], check=True)
    install(f"{repo}[tpu]", "imageio-ffmpeg")
    env = dict(os.environ, JAX_PLATFORMS="tpu")
    subprocess.run([sys.executable, "-c",
                    "import jax; n = len(jax.devices('tpu')); print(n); "
                    "assert n == 8, f'Expected 8 TPU devices, got {n}'"],
                   env=env, check=True)
    root = weights(spec, revision="37ec512", patterns=[
        "Wan2.1_VAE.pth", "diffusion_pytorch_model.safetensors",
        "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/*",
    ])
    started = time.perf_counter()
    subprocess.run([
        sys.executable, str(repo / "examples/generate_wan2_1_t2v.py"),
        "--model_size", "1.3B",
        "--dit_checkpoint_path", str(root / "diffusion_pytorch_model.safetensors"),
        "--vae_checkpoint_path", str(root / "Wan2.1_VAE.pth"),
        "--t5_checkpoint_path", str(root / "models_t5_umt5-xxl-enc-bf16.pth"),
        "--tensor_parallel_size", "4", "--sequence_parallel_size", "2",
        "--width", str(spec["width"]), "--height", str(spec["height"]),
        "--num_frames", str(spec["frames"]), "--num_steps", str(spec["steps"]),
        "--seed", str(spec["seed"]), "--guide_scale", "6.0", "--shift", "8.0",
        "--output_path", str(output), "--prompt=" + spec["prompt"],
    ], env=env, check=True)
    return {"vidax_load_compile_render_export_seconds": time.perf_counter() - started,
            "vidax_revision": revision}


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

    adapters = {"wan-diffusers": render_gpu, "wan-vidax": render_tpu}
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
    if (spec["kind"] == "preflight" or spec.get("adapter") == "wan-diffusers") and not os.environ.get("FOXVID_WORKER_VENV"):
        environment = Path("/kaggle/temp/foxvid-venv")
        environment.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(environment)], check=True)
        result = subprocess.run([str(environment / "bin/python"), __file__],
                                env=dict(os.environ, FOXVID_WORKER_VENV="1"))
        sys.exit(result.returncode)
    main(spec, Path("/kaggle/working"))
