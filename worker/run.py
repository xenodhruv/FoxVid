"""Kaggle worker embedded by the FoxVid CLI."""

import hashlib
from importlib.metadata import version
import json
import math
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
NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, "
    "static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
    "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, "
    "fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"
)
WAN_TEXT_LENGTH = 512

# LTX-Video 2B 0.9.8 distilled on the pinned native Lightricks pipeline (FV-011).
LTX_CODE = "https://github.com/Lightricks/LTX-Video/archive/{revision}.zip"
LTX_PACKAGES = (
    "transformers==4.51.3", "diffusers==0.33.1", "huggingface-hub==0.30.2", "accelerate>=1.2,<2",
    "sentencepiece", "einops", "timm", "av", "imageio", "imageio-ffmpeg", "PyYAML",
)
# Serving files of the reviewed package layout (docs/MODELS.md). Sizes are checked on
# every run; full SHA-256 runs in the CPU preflight.
LTX_FILES = {
    "ltxv-2b-0.9.8-distilled.safetensors": (
        6340744492, "76aa8c4786af752fa6f951947129d5290c3c6c0b2fadcadea6b5e114ae2cad8f"),
    "ltxv-spatial-upscaler-0.9.8.safetensors": (
        505024432, "5b076031c6f860db9037a54f3bb819f10bfb5532ea26a6d30062292428a0c208"),
    "text_encoder/model-00001-of-00002.safetensors": (
        9989150328, "eb529f693f4b17773a24e787fcba29486d5e1700dadcc20bb91e4c8b00212d08"),
    "text_encoder/model-00002-of-00002.safetensors": (
        9060119392, "58f33f4acba7a5502b6b3e4cb7863f8fd503d5012016428099bb460c98e2fe77"),
}
LTX_SMALL_FILES = (
    "text_encoder/config.json", "text_encoder/model.safetensors.index.json",
    "tokenizer/spiece.model", "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json", "tokenizer/added_tokens.json",
)
# configs/ltxv-2b-0.9.8-distilled.yaml at the pinned code revision.
LTX_RECIPE = {
    "downscale_factor": 0.6666666,
    "decode_timestep": 0.05,
    "decode_noise_scale": 0.025,
    "stochastic_sampling": False,
    "first_pass": {"timesteps": [1.0000, 0.9937, 0.9875, 0.9812, 0.9750, 0.9094, 0.7250],
                   "guidance_scale": 1, "stg_scale": 0, "rescaling_scale": 1, "skip_block_list": [42]},
    "second_pass": {"timesteps": [0.9094, 0.7250, 0.4219],
                    "guidance_scale": 1, "stg_scale": 0, "rescaling_scale": 1, "skip_block_list": [42]},
}
LTX_NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"
LTX_TEXT_LENGTH = 256
LTX_IMAGE_NOISE = 0.15
LTX_MAX_CLIPS = 4
LTX_CONDITIONING_MODES = ("first", "first-last", "keyframes")


def install(*packages, deps=True):
    base_python = os.environ["FOXVID_BASE_PYTHON"]
    subprocess.run([base_python, "-m", "pip", "--python", sys.executable, "install", "-q", "--no-cache-dir",
                    "--disable-pip-version-check", "--retries", "0", *([] if deps else ["--no-deps"]),
                    *packages], check=True)


def install_ltx(spec):
    install(*LTX_PACKAGES)
    install(f"ltx-video @ {LTX_CODE.format(revision=spec['code_revision'])}", deps=False)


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
    from transformers import T5TokenizerFast, UMT5EncoderModel

    tokenizer = T5TokenizerFast.from_pretrained(root / "tokenizer", local_files_only=True)
    # UMT5 stays on CPU and keeps BF16's wider exponent range. Only its embeddings
    # survive this stage, so the encoder never shares memory with the render models.
    start = time.perf_counter()
    encoder = UMT5EncoderModel.from_pretrained(
        root / "text_encoder", dtype=torch.bfloat16, use_safetensors=True, local_files_only=True,
    )
    load_seconds = time.perf_counter() - start
    print(f"CPU encoder loaded in {load_seconds:.1f}s", flush=True)
    forwards = []

    def start_forward(_encoder, _args):
        forwards.append(time.perf_counter())

    def finish_forward(_encoder, _args, _output):
        forwards[-1] = time.perf_counter() - forwards[-1]

    encoder.register_forward_pre_hook(start_forward)
    encoder.register_forward_hook(finish_forward)
    text_pipeline = WanPipeline(tokenizer=tokenizer, text_encoder=encoder, vae=None, scheduler=None)
    with torch.inference_mode():
        embeddings = text_pipeline.encode_prompt(prompt, negative_prompt=NEGATIVE_PROMPT,
                                                 device=torch.device("cpu"),
                                                 max_sequence_length=WAN_TEXT_LENGTH)
        embeddings = tuple(tensor.to(dtype=precision) for tensor in embeddings)
        if len(forwards) != 2 or any(tensor.shape != (1, WAN_TEXT_LENGTH, 4096) for tensor in embeddings):
            raise RuntimeError("Wan reference conditioning did not return the expected embedding pair")
        if not all(torch.isfinite(tensor).all().item() for tensor in embeddings):
            raise RuntimeError("Wan prompt encoding produced non-finite embeddings at render precision")
    return embeddings, {"cpu_text_encoder_loading_seconds": load_seconds,
                        "cpu_text_encoder_forward_seconds": sum(forwards)}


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
    scheduler = UniPCMultistepScheduler.from_pretrained(root / "scheduler", local_files_only=True)
    return WanPipeline(tokenizer=None, text_encoder=None, vae=vae, transformer=transformer,
                       scheduler=scheduler)


def peak_host_rss_bytes():
    from resource import RUSAGE_SELF, getrusage

    return getrusage(RUSAGE_SELF).ru_maxrss * 1024


def verify_efficient_attention(device, dtype, spec):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    tokens = (spec["width"] // 16) * (spec["height"] // 16) * ((spec["frames"] - 1) // 4 + 1)
    started = time.perf_counter()
    # Check both Wan attention shapes on the allocated device before loading weights.
    # A single explicitly enabled backend prevents a dense fallback.
    with torch.inference_mode(), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        query = torch.zeros((1, 12, tokens, 128), device=device, dtype=dtype)
        key = torch.zeros_like(query)
        value = torch.zeros_like(query)
        scaled_dot_product_attention(query, key, value)
        context = torch.zeros((1, 12, WAN_TEXT_LENGTH, 128), device=device, dtype=dtype)
        scaled_dot_product_attention(query, context, context)
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    print(f"Verified EFFICIENT_ATTENTION at {tokens} video tokens in {elapsed:.2f}s", flush=True)
    return tokens, elapsed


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
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    if precision == torch.float16:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    video_tokens, attention_seconds = verify_efficient_attention(device, precision, spec)
    root = attached_model(spec["weights"])
    validate_model_layout(root)
    resolved = time.perf_counter()
    install(*GPU_PACKAGES)
    installed = time.perf_counter()
    from diffusers.utils import export_to_video

    validate_model(root)
    validated = time.perf_counter()
    embeddings, encoder_timings = encode_wan_prompts(root, spec["prompt"], precision)
    prompt_embeds, negative_prompt_embeds = (tensor.to(device) for tensor in embeddings)
    encoded = time.perf_counter()
    print(f"CPU prompt encoding finished in {encoded - validated:.1f}s", flush=True)
    pipe = load_wan_renderer(root, precision)
    if not pipe.scheduler.config.use_flow_sigmas or pipe.scheduler.config.flow_shift != spec["flow_shift"]:
        raise RuntimeError("Wan scheduler does not match the pinned flow schedule")
    pipe.transformer.set_attention_backend("_native_efficient")
    pipe.enable_model_cpu_offload(gpu_id=0)
    pipe.vae.enable_tiling()
    loaded = time.perf_counter()
    print(f"Render models loaded in {loaded - encoded:.1f}s ({precision})", flush=True)
    steps_completed = 0
    denoised = None
    latent_diagnostics = []

    def record_step(_pipeline, _step, _timestep, tensors):
        nonlocal steps_completed, denoised
        steps_completed += 1
        if steps_completed in (1, (spec["steps"] + 1) // 2, spec["steps"]):
            latents = tensors["latents"]
            low, high = (bound.item() for bound in torch.aminmax(latents))
            if latents.dtype != torch.float32 or not (math.isfinite(low) and math.isfinite(high)):
                raise RuntimeError(f"Invalid Wan latents at denoising step {steps_completed}: "
                                   f"{latents.dtype}, range [{low}, {high}]")
            sample = {"step": steps_completed, "dtype": str(latents.dtype), "min": low, "max": high}
            latent_diagnostics.append(sample)
            print(f"Wan latent check {json.dumps(sample)}", flush=True)
        if steps_completed == spec["steps"]:
            torch.cuda.synchronize(device)
            denoised = time.perf_counter()
        return tensors

    with torch.inference_mode():
        frames = pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            width=spec["width"], height=spec["height"], num_frames=spec["frames"],
            num_inference_steps=spec["steps"], guidance_scale=spec["guidance"],
            generator=torch.Generator(device=device).manual_seed(spec["seed"]),
            callback_on_step_end=record_step, callback_on_step_end_tensor_inputs=["latents"],
        ).frames[0]
    if steps_completed != spec["steps"] or denoised is None:
        raise RuntimeError(f"Expected {spec['steps']} denoising steps, got {steps_completed}")
    if len(frames) != spec["frames"]:
        raise RuntimeError(f"Expected {spec['frames']} frames, got {len(frames)}")
    import numpy as np

    if not np.isfinite(frames).all():
        raise RuntimeError("Wan VAE produced non-finite pixels")
    rendered = time.perf_counter()
    export_to_video(frames, str(output), fps=16)
    exported = time.perf_counter()
    verify_mp4(output, spec["frames"])
    timings = {**encoder_timings, "dependencies_seconds": installed - resolved,
            "attention_probe_seconds": attention_seconds,
            "mount_resolution_seconds": resolved - started - attention_seconds,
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
               "attention_backend": "EFFICIENT_ATTENTION", "video_tokens": video_tokens,
               "prompt_sequence_length": WAN_TEXT_LENGTH, "latent_diagnostics": latent_diagnostics,
               "cuda": torch.version.cuda, "diffusers": version("diffusers"),
               "transformers": version("transformers"), "accelerate": version("accelerate")}
    return timings, memory, runtime


def ltx_layout(root):
    """Check the mounted LTX package layout and exact serving-file sizes."""
    missing = [name for name in (*LTX_FILES, *LTX_SMALL_FILES) if not (root / name).is_file()]
    if missing:
        raise ValueError(f"LTX package is missing {missing}")
    for name, (size, _digest) in LTX_FILES.items():
        if (root / name).stat().st_size != size:
            raise ValueError(f"LTX package file {name} has an unexpected size")
    index = json.loads((root / "text_encoder/model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    if shards != {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}:
        raise ValueError("LTX text encoder index does not name the two pinned shards")
    return {"checkpoint": root / "ltxv-2b-0.9.8-distilled.safetensors",
            "upscaler": root / "ltxv-spatial-upscaler-0.9.8.safetensors",
            "text_encoder": root / "text_encoder", "tokenizer": root / "tokenizer"}


def encode_ltx_prompts(files, prompts, device, dtype):
    """Load T5 once onto its own device, encode every distinct prompt and the shared
    negative prompt, return them on the host and free the encoder."""
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    started = time.perf_counter()
    tokenizer = T5Tokenizer.from_pretrained(files["tokenizer"], local_files_only=True)
    encoder = T5EncoderModel.from_pretrained(
        files["text_encoder"], torch_dtype=dtype, use_safetensors=True, local_files_only=True,
        low_cpu_mem_usage=True, device_map={"": str(device)},
    ).eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    loaded = time.perf_counter()
    distinct = list(dict.fromkeys(prompts))
    outputs = {}
    with torch.inference_mode():
        # Same tokenization as LTXVideoPipeline.encode_prompt: stripped text, 256 tokens.
        # Each prompt is encoded alone (batch 1), exactly as in a single-clip run.
        for text in (*distinct, LTX_NEGATIVE_PROMPT):
            if text in outputs:
                continue
            tokens = tokenizer([text.strip()], padding="max_length", max_length=LTX_TEXT_LENGTH,
                               truncation=True, add_special_tokens=True, return_tensors="pt")
            mask = tokens.attention_mask.to(device)
            hidden = encoder(tokens.input_ids.to(device), attention_mask=mask)[0]
            if not torch.isfinite(hidden).all().item():
                raise RuntimeError(f"T5 prompt encoding produced non-finite values in {dtype}")
            outputs[text] = (hidden.float().cpu(), mask.cpu())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    encoded = time.perf_counter()
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return outputs, {"text_encoder_loading_seconds": loaded - started,
                     "prompt_encoding_seconds": encoded - loaded,
                     "prompts_encoded": len(distinct) + 1,
                     "text_device": str(device), "text_dtype": str(dtype),
                     "text_device_peak_allocated_bytes": peak}


def load_ltx_renderer(files, device, dtype):
    """Build the native multiscale pipeline without a text encoder."""
    import torch
    from ltx_video.inference import create_latent_upsampler
    from ltx_video.models.autoencoders.causal_video_autoencoder import CausalVideoAutoencoder
    from ltx_video.models.transformers.symmetric_patchifier import SymmetricPatchifier
    from ltx_video.models.transformers.transformer3d import Transformer3DModel
    from ltx_video.pipelines.pipeline_ltx_video import LTXMultiScalePipeline, LTXVideoPipeline
    from ltx_video.schedulers.rf import RectifiedFlowScheduler
    from safetensors import safe_open

    checkpoint = str(files["checkpoint"])
    with safe_open(checkpoint, framework="pt") as handle:
        allowed = json.loads(handle.metadata()["config"]).get("allowed_inference_steps")
    vae = CausalVideoAutoencoder.from_pretrained(checkpoint).to(device=device, dtype=dtype).eval()
    transformer = Transformer3DModel.from_pretrained(checkpoint).to(device=device, dtype=dtype).eval()
    scheduler = RectifiedFlowScheduler.from_pretrained(checkpoint)
    pipeline = LTXVideoPipeline(
        transformer=transformer, patchifier=SymmetricPatchifier(patch_size=1), text_encoder=None,
        tokenizer=None, scheduler=scheduler, vae=vae, prompt_enhancer_image_caption_model=None,
        prompt_enhancer_image_caption_processor=None, prompt_enhancer_llm_model=None,
        prompt_enhancer_llm_tokenizer=None, allowed_inference_steps=allowed,
    )
    upsampler = create_latent_upsampler(str(files["upscaler"]), device).to(dtype=dtype)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return LTXMultiScalePipeline(pipeline, latent_upsampler=upsampler), pipeline


def ltx_clips(spec, images):
    """Validate every clip's conditioning against the job and the verified input images.

    `images` maps image index to (path, width, height, sha256). Returns, per clip, the
    list of (path, frame, strength) in frame order."""
    frames, width, height = spec["frames"], spec["width"], spec["height"]
    clips = spec.get("clips") or []
    if not clips or len(clips) > LTX_MAX_CLIPS:
        raise ValueError(f"A job holds 1 to {LTX_MAX_CLIPS} clips")
    if len({clip["output"] for clip in clips}) != len(clips):
        raise ValueError("Clip outputs must be distinct")
    resolved = []
    for number, clip in enumerate(clips, 1):
        items = clip["conditioning"]
        placed = [item["frame"] for item in items]
        if not items or placed[0] != 0 or placed != sorted(set(placed)) or placed[-1] > frames - 1:
            raise ValueError(f"Clip {number} conditioning frames must start at 0 and strictly "
                             f"increase within the {frames} frames")
        if clip.get("mode") not in LTX_CONDITIONING_MODES:
            raise ValueError(f"Clip {number} has unsupported conditioning mode {clip.get('mode')}")
        entries = []
        for item in items:
            path, w, h, digest = images[item["image"]]
            if item["sha256"] != digest:
                raise ValueError(f"Clip {number} frame {item['frame']} does not match its verified image")
            if w * height != h * width:
                raise ValueError(f"Clip {number} image aspect differs from {width}x{height}")
            if not 0 < item["strength"] <= 1:
                raise ValueError(f"Clip {number} conditioning strength must be in (0, 1]")
            entries.append((path, item["frame"], float(item["strength"])))
        resolved.append(entries)
    return resolved


def ltx_conditioning_media(path, width, height):
    """Resample a verified keyframe to the output size, then apply upstream preprocessing.

    The image already has the output aspect ratio, so this is a pure resample: upstream's
    crop is a no-op, which the shape check confirms. Upstream would otherwise shrink a
    full-size drawing to each pass with unfiltered bilinear interpolation, which aliases
    thin linework; Lanczos keeps it clean."""
    from ltx_video.inference import load_image_to_tensor_with_resize_and_crop
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.size[0] * height != image.size[1] * width:
        raise ValueError(f"Keyframe aspect differs from {width}x{height}")
    if image.size != (width, height):
        image = image.resize((width, height), Image.LANCZOS)
    media = load_image_to_tensor_with_resize_and_crop(image, height, width, just_crop=True)
    if tuple(media.shape) != (1, 3, 1, height, width):
        raise RuntimeError(f"Conditioning preprocessing changed the frame to {tuple(media.shape)}")
    return media


def load_ltx(spec, files, prompts, render_device, text_device, render_dtype, text_dtype):
    """Cold start: encode every prompt on text_device while the renderer loads on
    render_device. This is the FV-014 loader, kept unchanged as the baseline."""
    from concurrent.futures import ThreadPoolExecutor

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        text_job = pool.submit(encode_ltx_prompts, files, prompts, text_device, text_dtype)
        if text_device == render_device:
            text_job.result()
        multiscale, pipeline = load_ltx_renderer(files, render_device, render_dtype)
        render_loaded = time.perf_counter()
        print(f"Render models loaded in {render_loaded - started:.1f}s ({render_dtype})", flush=True)
        embeddings, text_timings = text_job.result()
    encoded = time.perf_counter()
    print(f"Text ready after {encoded - started:.1f}s: {json.dumps(text_timings)}", flush=True)
    timings = {**text_timings, "render_model_loading_seconds": render_loaded - started,
               "model_loading_wall_seconds": encoded - started}
    return multiscale, pipeline, embeddings, timings


def render_ltx_clip(spec, clip, conditioning, multiscale, pipeline, embeddings, render_device,
                    render_dtype):
    """One warm clip: restore the renderer if it was parked, sample both passes, decode."""
    import torch
    from ltx_video.inference import seed_everething
    from ltx_video.pipelines.pipeline_ltx_video import ConditioningItem
    from ltx_video.utils.skip_layer_strategy import SkipLayerStrategy

    cuda = render_device.type == "cuda"

    def synchronize():
        if cuda:
            torch.cuda.synchronize(render_device)

    started = time.perf_counter()
    if cuda:
        torch.cuda.reset_peak_memory_stats(render_device)
    # The previous clip parked the transformer and upsampler in host RAM for decoding.
    parked = next(pipeline.transformer.parameters()).device != render_device
    if parked:
        pipeline.transformer.to(render_device)
        multiscale.latent_upsampler.to(render_device)
        synchronize()
    restored = time.perf_counter()
    # Seeds are set per clip, so a clip renders the same alone or in a batch.
    seed_everething(clip["seed"])
    height, width, frames = spec["height"], spec["width"], spec["frames"]
    items = [ConditioningItem(ltx_conditioning_media(path, width, height), frame, strength)
             for path, frame, strength in conditioning]
    positive, positive_mask = (t.to(render_device) for t in embeddings[clip["prompt"]])
    negative, negative_mask = (t.to(render_device) for t in embeddings[LTX_NEGATIVE_PROMPT])
    synchronize()
    prepared = time.perf_counter()
    steps = len(LTX_RECIPE["first_pass"]["timesteps"]) + len(LTX_RECIPE["second_pass"]["timesteps"])
    marks = []
    park = {}

    def record_step(_pipeline, _step, _timestep, _tensors):
        synchronize()
        marks.append(time.perf_counter())
        print(f"LTX step {len(marks)}/{steps} at {marks[-1] - prepared:.1f}s", flush=True)
        if len(marks) == steps and cuda:
            # FP32 VAE decoding of 49 frames ran out of memory beside the resident FP32
            # transformer and upsampler (FV-014 notebook v11). Neither runs again for this
            # clip, and upstream only reads the transformer's config after this, so park
            # both in host RAM. The next clip moves them back.
            pipeline.transformer.to("cpu")
            multiscale.latent_upsampler.to("cpu")
            torch.cuda.empty_cache()
            synchronize()
            park["seconds"] = time.perf_counter() - marks[-1]
            print(f"Freed render GPU for decoding: {torch.cuda.memory_allocated(render_device)} "
                  "bytes still allocated", flush=True)
        return {}

    def check_finite(_module, _inputs, result):
        sample = result[0] if isinstance(result, tuple) else result.sample
        if not torch.isfinite(sample).all().item():
            raise RuntimeError(f"LTX transformer produced non-finite output at step {len(marks) + 1} "
                               f"in {render_dtype}")

    hook = pipeline.transformer.register_forward_hook(check_finite)
    generator = torch.Generator(device=render_device).manual_seed(clip["seed"])
    recipe = json.loads(json.dumps(LTX_RECIPE))
    try:
        with torch.inference_mode():
            images = multiscale(
                **recipe, skip_layer_strategy=SkipLayerStrategy.AttentionValues, generator=generator,
                output_type="pt", callback_on_step_end=record_step, height=height, width=width,
                num_frames=frames, frame_rate=spec["fps"], prompt=None, negative_prompt=None,
                prompt_embeds=positive, prompt_attention_mask=positive_mask,
                negative_prompt_embeds=negative, negative_prompt_attention_mask=negative_mask,
                media_items=None, conditioning_items=items, is_video=True,
                vae_per_channel_normalize=True, image_cond_noise_scale=LTX_IMAGE_NOISE,
                # Upstream offload moves the transformer to the CPU after the first pass and
                # the second pass then follows it there (FV-014 notebook v10). T5 lives on the
                # other T4, so the FP32 renderer, VAE and upsampler stay resident on cuda:0.
                mixed_precision=False, offload_to_cpu=False, device=render_device,
                enhance_prompt=False,
            ).images
            synchronize()
    finally:
        hook.remove()
    decoded = time.perf_counter()
    if len(marks) != steps:
        raise RuntimeError(f"Expected {steps} denoising steps, got {len(marks)}")
    if tuple(images.shape) != (1, 3, frames, height, width):
        raise RuntimeError(f"Unexpected LTX output shape {tuple(images.shape)}")
    if not torch.isfinite(images).all().item():
        raise RuntimeError("LTX VAE produced non-finite pixels")
    first = len(LTX_RECIPE["first_pass"]["timesteps"])
    parked_seconds = park.get("seconds", 0.0)
    timings = {"host_to_device_seconds": restored - started if parked else 0.0,
               "conditioning_and_embedding_transfer_seconds": prepared - restored,
               "first_pass_denoising_seconds": marks[first - 1] - prepared,
               "upsample_and_second_pass_denoising_seconds": marks[-1] - marks[first - 1],
               "denoising_seconds": marks[-1] - prepared,
               "device_to_host_seconds": parked_seconds,
               "decoding_seconds": decoded - marks[-1] - parked_seconds}
    memory = None
    if cuda:
        memory = {"cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(render_device),
                  "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(render_device)}
    return images, timings, memory


def write_mp4(images, output, fps):
    import imageio
    import numpy as np

    video = (images[0].permute(1, 2, 3, 0).float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    with imageio.get_writer(str(output), fps=fps, codec="libx264", quality=9,
                            macro_block_size=16) as writer:
        for frame in video:
            writer.append_data(frame)


def render_ltx(spec, work_dir):
    """Image-to-video with the native distilled two-pass recipe: load once, then render
    each clip warm. A batch records every clip as it finishes, so one failed clip leaves
    the others recoverable; a single clip fails the job as before."""
    started = time.perf_counter()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle did not allocate a CUDA device")
    count = torch.cuda.device_count()
    render_device = torch.device("cuda:0")
    # Text encoding gets the second T4 so T5 never shares memory with the renderer and
    # loads while the render models load.
    text_device = torch.device("cuda:1" if count > 1 else "cuda:0")
    properties = torch.cuda.get_device_properties(render_device)
    print(f"Using {count}x {properties.name}: render {render_device}, text {text_device}", flush=True)
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    # T4 (sm75) has no BF16 tensor cores. T5 runs in FP16, whose overflow transformers clamps
    # for T5 and which is checked for finite output. The 2B renderer runs in FP32: the
    # multiscale token counts are small, so FP32 stays fast and avoids FP16 overflow.
    text_dtype = torch.bfloat16 if native_bf16 else torch.float16
    render_dtype = torch.bfloat16 if native_bf16 else torch.float32
    for index in range(count):
        torch.cuda.reset_peak_memory_stats(index)
    keyframe = verify_input(spec["input"])
    mount = Path("/kaggle/input") / keyframe["mount"]
    images = {frame["index"]: (mount / frame["file"], frame["width"], frame["height"], frame["sha256"])
              for frame in spec["input"]["frames"]}
    conditioning = ltx_clips(spec, images)
    root = attached_model(spec["weights"])
    files = ltx_layout(root)
    resolved = time.perf_counter()
    install_ltx(spec)
    installed = time.perf_counter()

    batch = bool(spec.get("batch"))
    clips = spec["clips"]
    manifest = {"job": spec, "input": keyframe, "fps": spec["fps"], "status": "loading",
                "output": None if batch else clips[0]["output"],
                "clips": [{"index": n, "output": c["output"], "mode": c["mode"], "seed": c["seed"],
                           "status": "pending"} for n, c in enumerate(clips, 1)]}
    timings = {"mount_resolution_and_input_verification_seconds": resolved - started,
               "dependencies_seconds": installed - resolved}

    def save():
        manifest["timings"] = timings
        (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    multiscale, pipeline, embeddings, load_timings = load_ltx(
        spec, files, [clip["prompt"] for clip in clips], render_device, text_device,
        render_dtype, text_dtype)
    timings.update({k: v for k, v in load_timings.items() if k.endswith("_seconds")})
    manifest["status"] = "rendering"
    save()
    for entry, clip, items in zip(manifest["clips"], clips, conditioning):
        clip_started = time.perf_counter()
        output = work_dir / clip["output"]
        try:
            video, clip_timings, clip_memory = render_ltx_clip(
                spec, clip, items, multiscale, pipeline, embeddings, render_device, render_dtype)
            exported = time.perf_counter()
            write_mp4(video, output, spec["fps"])
            del video
            written = time.perf_counter()
            verify_mp4(output, spec["frames"])
            with output.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            entry.update(status="ok", sha256=digest, bytes=output.stat().st_size,
                         memory=clip_memory,
                         timings={**clip_timings, "export_seconds": written - exported,
                                  "verification_seconds": time.perf_counter() - written,
                                  "clip_seconds": time.perf_counter() - clip_started})
            print(f"Clip {entry['index']} done: {json.dumps(entry['timings'])}", flush=True)
        except Exception as error:  # noqa: BLE001 - recorded per clip, re-raised when single
            if output.exists():
                output.unlink()
            entry.update(status="failed", error=f"{type(error).__name__}: {error}"[:2000],
                         timings={"clip_seconds": time.perf_counter() - clip_started})
            torch.cuda.empty_cache()
            print(f"Clip {entry['index']} failed: {entry['error']}", flush=True)
            if not batch:
                manifest["status"] = "failed"
                save()
                raise
        save()
    finished = [entry for entry in manifest["clips"] if entry["status"] == "ok"]
    manifest["status"] = "ok" if len(finished) == len(clips) else "partial"
    warm = [entry["timings"]["clip_seconds"] for entry in finished[1:]]
    timings["first_clip_seconds"] = finished[0]["timings"]["clip_seconds"] if finished else None
    timings["warm_clip_seconds_mean"] = sum(warm) / len(warm) if warm else None
    manifest["memory"] = {
        "device": properties.name, "device_memory_bytes": properties.total_memory,
        "compute_capability": list(torch.cuda.get_device_capability(render_device)),
        "visible_cuda_devices": count, "render_dtype": str(render_dtype),
        "text_dtype": str(text_dtype), "peak_host_rss_bytes": peak_host_rss_bytes(),
        "cuda_peak_allocated_bytes": {str(i): torch.cuda.max_memory_allocated(i) for i in range(count)},
        "cuda_peak_reserved_bytes": {str(i): torch.cuda.max_memory_reserved(i) for i in range(count)}}
    manifest["runtime"] = {
        "recipe": LTX_RECIPE, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "diffusers": version("diffusers"), "transformers": version("transformers"),
        "ltx_video_code": spec["code_revision"], "image_cond_noise_scale": LTX_IMAGE_NOISE,
        "conditioning_resample": "lanczos_to_output_size",
        "negative_prompt": LTX_NEGATIVE_PROMPT, "prompt_enhancement": False,
        "text_device": str(text_device), "render_device": str(render_device),
        "prompts_encoded": load_timings["prompts_encoded"]}
    timings["worker_seconds"] = time.perf_counter() - started
    save()
    print(json.dumps(timings), flush=True)
    if not finished:
        raise RuntimeError("No clip of the batch rendered")


def preflight_ltx(spec, work_dir):
    """CPU onboarding: hash every serving file, load each component offline, encode a prompt."""
    started = time.perf_counter()
    root = attached_model(spec["weights"])
    files = ltx_layout(root)
    install_ltx(spec)
    installed = time.perf_counter()
    inventory = {}
    for file in sorted(path for path in root.rglob("*") if path.is_file()):
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        inventory[file.relative_to(root).as_posix()] = {"size": file.stat().st_size, "sha256": digest}
    mismatched = [name for name, (size, digest) in LTX_FILES.items()
                  if inventory[name] != {"size": size, "sha256": digest}]
    if mismatched:
        raise RuntimeError(f"LTX serving files differ from the pinned upstream hashes: {mismatched}")
    hashed = time.perf_counter()

    import torch

    if torch.cuda.is_available():
        raise RuntimeError("CPU preflight unexpectedly received a CUDA accelerator")
    _outputs, text = encode_ltx_prompts(files, ["A girl blinks and her hair sways."],
                                        torch.device("cpu"), torch.bfloat16)
    encoded = time.perf_counter()
    multiscale, pipeline = load_ltx_renderer(files, torch.device("cpu"), torch.bfloat16)
    parameters = sum(p.numel() for p in pipeline.transformer.parameters())
    del multiscale, pipeline
    loaded = time.perf_counter()
    from ltx_video.inference import load_image_to_tensor_with_resize_and_crop
    from PIL import Image

    probe = Path("/kaggle/temp/foxvid-ltx-probe.png")
    Image.new("RGB", (576, 384), (200, 120, 90)).save(probe)
    media = load_image_to_tensor_with_resize_and_crop(str(probe), 384, 576, just_crop=True)
    if tuple(media.shape) != (1, 3, 1, 384, 576):
        raise RuntimeError(f"Unexpected conditioning tensor shape {tuple(media.shape)}")
    report = {
        "format": 3, "status": "ok", "model": spec["model"], "adapter": spec["adapter"],
        "job_id": spec["job_id"], "package": spec["weights"], "upstream_source": spec["source"],
        "expected_upstream_revision": spec["upstream_revision"], "code_revision": spec["code_revision"],
        "files": inventory,
        "checks": {"model_access": "kaggle_managed_mount",
                   "model_hub_offline": os.environ.get("HF_HUB_OFFLINE") == "1",
                   "pinned_serving_hashes": True, "cpu_prompt_encoding": "bfloat16",
                   "cpu_render_models_loaded": True, "transformer_parameters": parameters,
                   "conditioning_preprocessing": True},
        "peak_host_rss_bytes": peak_host_rss_bytes(),
        "dependencies": {name: version(name) for name in (
            "torch", "diffusers", "transformers", "accelerate", "huggingface-hub",
            "safetensors", "sentencepiece", "av", "imageio-ffmpeg", "ltx-video")},
        "timings": {"dependencies_seconds": installed - started,
                    "hashing_seconds": hashed - installed,
                    "cpu_text_encoder_loading_seconds": text["text_encoder_loading_seconds"],
                    "cpu_prompt_encoding_seconds": text["prompt_encoding_seconds"],
                    "cpu_render_model_loading_seconds": loaded - encoded,
                    "total_seconds": time.perf_counter() - started},
    }
    (work_dir / "preflight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "files"}), flush=True)


def verify_input(expected, root=Path("/kaggle/input")):
    """Find this job's private input mount by nonce and verify every byte."""
    candidates = []
    for directory, subdirectories, files in os.walk(root):
        if len(Path(directory).relative_to(root).parts) >= 4:
            subdirectories.clear()
        if "foxvid-input.json" in files:
            try:
                manifest = json.loads((Path(directory) / "foxvid-input.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if manifest.get("nonce") == expected["nonce"]:
                candidates.append(Path(directory))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one mounted FoxVid input, found {len(candidates)}")
    mount = candidates[0]
    wanted = {item["name"]: item for item in expected["files"]}
    present = sorted(entry.name for entry in mount.iterdir())
    if present != sorted(wanted):
        raise RuntimeError("Mounted input inventory differs from the job binding")
    verified = []
    for name, item in wanted.items():
        data = (mount / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if len(data) != item["bytes"] or digest != item["sha256"]:
            raise RuntimeError(f"Mounted input {name} does not match its recorded SHA-256")
        verified.append({"name": name, "bytes": len(data), "sha256": digest})
    print(f"Verified {len(verified)} mounted input files.", flush=True)
    return {"verified": True, "nonce": expected["nonce"], "mount": str(mount.relative_to(root)),
            "files": verified}


def main(spec, work_dir):
    work_dir.mkdir(parents=True, exist_ok=True)
    if spec["kind"] == "smoke":
        report = {"status": "ok", "kind": "cpu-transport"}
        if spec.get("input"):
            report["input"] = verify_input(spec["input"])
        (work_dir / "smoke.json").write_text(json.dumps(report), encoding="utf-8")
        print("FoxVid transport smoke passed.", flush=True)
        return

    if spec["kind"] == "preflight":
        (preflight_ltx if spec["adapter"] == "ltx-native" else preflight)(spec, work_dir)
        return

    if spec["adapter"] == "ltx-native":
        render_ltx(spec, work_dir)
        return

    started = time.perf_counter()
    output = work_dir / "video.mp4"
    timings, memory, runtime = render_gpu(spec, output)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("The renderer did not produce an MP4")
    timings["worker_seconds"] = time.perf_counter() - started
    manifest = {"job": spec, "timings": timings, "memory": memory, "runtime": runtime,
                "fps": spec.get("fps", 16), "output": output.name}
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(timings), flush=True)


if __name__ == "__main__":
    spec = json.loads(JOB_SPEC_JSON)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_ENABLE_PARALLEL_LOADING="false")
    if spec.get("adapter") == "ltx-native":
        # Limits allocator fragmentation when VAE decoding follows sampling on one T4.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    needs_environment = spec["kind"] == "preflight" or spec.get("adapter") in ("wan-diffusers", "ltx-native")
    if needs_environment and not os.environ.get("FOXVID_BASE_PYTHON"):
        sys.exit(run_in_worker_environment(__file__))
    main(spec, Path("/kaggle/working"))
