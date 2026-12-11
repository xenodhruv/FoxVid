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
NEGATIVE_PROMPT = "blurry, jitter, subtitles, distorted anatomy, unstable background"


def install(*packages):
    base_python = os.environ["FOXVID_BASE_PYTHON"]
    subprocess.run([base_python, "-m", "pip", "--python", sys.executable, "install", "-q", "--no-cache-dir",
                    "--disable-pip-version-check", "--retries", "0", *packages], check=True)


def run_in_worker_environment(script):
    environment = Path("/kaggle/temp/foxvid-venv")
    environment.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages",
                    str(environment)], check=True)
    result = subprocess.run([str(environment / "bin/python"), script],
                            env=dict(os.environ, FOXVID_BASE_PYTHON=sys.executable))
    return result.returncode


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


def encode_wan_prompts(root, prompt, precision):
    import torch
    from diffusers import WanPipeline
    from transformers import AutoTokenizer, UMT5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    # UMT5 stays on CPU and keeps BF16's wider exponent range. Only its embeddings
    # survive this stage, so the encoder never shares memory with the render models.
    encoder = UMT5EncoderModel.from_pretrained(
        root / "text_encoder", dtype=torch.bfloat16, use_safetensors=True, local_files_only=True,
    )
    text_pipeline = WanPipeline(tokenizer=tokenizer, text_encoder=encoder, vae=None, scheduler=None)
    with torch.inference_mode():
        embeddings = text_pipeline.encode_prompt(prompt, negative_prompt=NEGATIVE_PROMPT,
                                                 device=torch.device("cpu"))
        embeddings = tuple(tensor.to(dtype=precision) for tensor in embeddings)
        if not all(torch.isfinite(tensor).all().item() for tensor in embeddings):
            raise RuntimeError("Wan prompt encoding produced non-finite embeddings at render precision")
    return embeddings


def load_wan_renderer(root, precision):
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel

    vae = AutoencoderKLWan.from_pretrained(
        root / "vae", torch_dtype=torch.float32, low_cpu_mem_usage=True,
        use_safetensors=True, local_files_only=True,
    )
    transformer = WanTransformer3DModel.from_pretrained(
        root / "transformer", torch_dtype=precision, low_cpu_mem_usage=True,
        use_safetensors=True, local_files_only=True,
    )
    config = UniPCMultistepScheduler.load_config(root / "scheduler", local_files_only=True)
    scheduler = UniPCMultistepScheduler.from_config(config, flow_shift=8.0)
    return WanPipeline(tokenizer=None, text_encoder=None, vae=vae, transformer=transformer,
                       scheduler=scheduler)


def peak_host_rss_bytes():
    from resource import RUSAGE_SELF, getrusage

    return getrusage(RUSAGE_SELF).ru_maxrss * 1024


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

    if torch.cuda.is_available():
        raise RuntimeError("CPU preflight unexpectedly received a CUDA accelerator")
    encode_wan_prompts(root, "Clouds drift over a quiet lake.", torch.float16)
    encoded = time.perf_counter()
    pipe = load_wan_renderer(root, torch.float16)
    del pipe
    loaded = time.perf_counter()
    probe = Path("/kaggle/temp/foxvid-cpu-probe.mp4")
    export_to_video([Image.new("RGB", (256, 160), (50, 70, n)) for n in range(17)],
                    str(probe), fps=16)
    verify_mp4(probe, 17)
    report = {
        "format": 3, "status": "ok", "model": spec["model"], "adapter": spec["adapter"],
        "job_id": spec["job_id"], "package": spec["weights"], "upstream_source": spec["source"],
        "expected_upstream_revision": spec["upstream_revision"], "files": inventory,
        "checks": {"model_access": "kaggle_managed_mount",
                   "model_hub_offline": os.environ.get("HF_HUB_OFFLINE") == "1",
                   "cpu_prompt_encoding": "bfloat16", "cpu_render_models_loaded": True,
                   "mp4_frames_decoded": 17},
        "peak_host_rss_bytes": peak_host_rss_bytes(),
        "dependencies": {name: version(name) for name in (
            "kagglehub", "torch", "diffusers", "transformers", "accelerate",
            "huggingface-hub", "Pillow", "safetensors", "imageio-ffmpeg",
        )},
        "timings": {
            "mount_resolution_seconds": resolved - started,
            "dependencies_seconds": installed - resolved,
            "file_validation_seconds": verified - installed,
            "cpu_prompt_load_and_encode_seconds": encoded - verified,
            "cpu_render_model_loading_seconds": loaded - encoded,
            "mp4_probe_seconds": time.perf_counter() - loaded,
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
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    print(f"Using {properties.name} on {device}", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    root = attached_model(spec["weights"])
    validate_model_layout(root)
    resolved = time.perf_counter()
    install(*GPU_PACKAGES)
    installed = time.perf_counter()
    from diffusers.utils import export_to_video

    validate_model(root)
    validated = time.perf_counter()
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    prompt_embeds, negative_prompt_embeds = (tensor.to(device) for tensor in
                                             encode_wan_prompts(root, spec["prompt"], precision))
    encoded = time.perf_counter()
    print(f"CPU prompt encoding finished in {encoded - validated:.1f}s", flush=True)
    pipe = load_wan_renderer(root, precision)
    pipe.enable_model_cpu_offload(gpu_id=0)
    pipe.vae.enable_tiling()
    loaded = time.perf_counter()
    print(f"Render models loaded in {loaded - encoded:.1f}s ({precision})", flush=True)
    steps_completed = 0
    denoised = None

    def record_step(_pipeline, _step, _timestep, tensors):
        nonlocal steps_completed, denoised
        steps_completed += 1
        if steps_completed == spec["steps"]:
            torch.cuda.synchronize(device)
            denoised = time.perf_counter()
        return tensors

    with torch.inference_mode():
        frames = pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            width=spec["width"], height=spec["height"], num_frames=spec["frames"],
            num_inference_steps=spec["steps"], guidance_scale=6.0,
            generator=torch.Generator(device=device).manual_seed(spec["seed"]),
            callback_on_step_end=record_step, callback_on_step_end_tensor_inputs=[],
        ).frames[0]
    if steps_completed != spec["steps"] or denoised is None:
        raise RuntimeError(f"Expected {spec['steps']} denoising steps, got {steps_completed}")
    if len(frames) != spec["frames"]:
        raise RuntimeError(f"Expected {spec['frames']} frames, got {len(frames)}")
    rendered = time.perf_counter()
    export_to_video(frames, str(output), fps=16)
    exported = time.perf_counter()
    verify_mp4(output, spec["frames"])
    timings = {"dependencies_seconds": installed - resolved,
            "mount_resolution_seconds": resolved - started,
            "file_validation_seconds": validated - installed,
            "cpu_prompt_load_and_encode_seconds": encoded - validated,
            "render_model_loading_seconds": loaded - encoded,
            "denoising_seconds": denoised - loaded,
            "decode_and_postprocess_seconds": rendered - denoised,
            "sample_and_decode_seconds": rendered - loaded,
            "export_seconds": exported - rendered,
            "verification_seconds": time.perf_counter() - exported}
    memory = {"device": properties.name, "device_memory_bytes": properties.total_memory,
              "compute_capability": list(torch.cuda.get_device_capability(device)),
              "visible_cuda_devices": torch.cuda.device_count(), "render_dtype": str(precision),
              "peak_host_rss_bytes": peak_host_rss_bytes(),
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
              "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    runtime = {"steps_completed": steps_completed, "torch": str(torch.__version__),
               "cuda": torch.version.cuda, "diffusers": version("diffusers"),
               "transformers": version("transformers"), "accelerate": version("accelerate")}
    return timings, memory, runtime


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
    timings, memory, runtime = adapters[spec["adapter"]](spec, output)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("The renderer did not produce an MP4")
    timings["worker_seconds"] = time.perf_counter() - started
    (work_dir / "manifest.json").write_text(json.dumps({
        "job": spec, "timings": timings, "memory": memory, "runtime": runtime,
        "fps": 16, "output": output.name,
    }, indent=2), encoding="utf-8")
    print(json.dumps(timings), flush=True)


if __name__ == "__main__":
    spec = json.loads(JOB_SPEC_JSON)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_ENABLE_PARALLEL_LOADING="false")
    needs_environment = spec["kind"] == "preflight" or spec.get("adapter") == "wan-diffusers"
    if needs_environment and not os.environ.get("FOXVID_BASE_PYTHON"):
        sys.exit(run_in_worker_environment(__file__))
    main(spec, Path("/kaggle/working"))
