"""Runs the worker's LTX adapter through the real pinned pipeline with tiny random weights.

Needs torch, transformers 4.51, diffusers 0.33, sentencepiece, av, imageio-ffmpeg and the
pinned ltx-video package; skipped otherwise. No real weights are used or downloaded.
"""
import copy
import json
from pathlib import Path
import runpy
import tempfile
import unittest

try:
    import torch
    import ltx_video  # noqa: F401
except ImportError:  # pragma: no cover - optional heavyweight check
    torch = None

WORKER = Path(__file__).resolve().parents[1] / "worker/run.py"


def build_package(root):
    """Write a random-weight package in the reviewed native layout."""
    import sentencepiece
    from safetensors.torch import save_file
    from ltx_video.models.autoencoders.causal_video_autoencoder import CausalVideoAutoencoder
    from ltx_video.models.autoencoders.latent_upsampler import LatentUpsampler
    from ltx_video.models.transformers.transformer3d import Transformer3DModel
    from ltx_video.utils.diffusers_config_mapping import (
        OURS_SCHEDULER_CONFIG, OURS_TRANSFORMER_CONFIG, OURS_VAE_CONFIG)
    from transformers import T5Config, T5EncoderModel, T5Tokenizer

    torch.manual_seed(0)
    transformer = dict(OURS_TRANSFORMER_CONFIG, num_layers=1, num_attention_heads=2,
                       attention_head_dim=16, caption_channels=32, cross_attention_dim=32)
    vae = dict(copy.deepcopy(OURS_VAE_CONFIG), timestep_conditioning=True)
    weights = {f"model.diffusion_model.{k}": v.contiguous()
               for k, v in Transformer3DModel.from_config(transformer).state_dict().items()}
    weights.update({f"vae.{k}": v.contiguous()
                    for k, v in CausalVideoAutoencoder.from_config(vae).state_dict().items()})
    weights["vae.per_channel_statistics.std-of-means"] = torch.rand(128) + 0.5
    weights["vae.per_channel_statistics.mean-of-means"] = torch.randn(128) * 0.1
    config = {"transformer": transformer, "vae": vae, "scheduler": OURS_SCHEDULER_CONFIG,
              "allowed_inference_steps": [1.0, 0.9937, 0.9875, 0.9812, 0.975, 0.9094, 0.725, 0.4219]}
    save_file({k: v.to(torch.bfloat16) for k, v in weights.items()},
              str(root / "ltxv-2b-0.9.8-distilled.safetensors"), metadata={"config": json.dumps(config)})
    upsampler = {"in_channels": 128, "mid_channels": 64, "num_blocks_per_stage": 1, "dims": 3,
                 "spatial_upsample": True, "temporal_upsample": False}
    save_file({k: v.contiguous() for k, v in LatentUpsampler(**upsampler).state_dict().items()},
              str(root / "ltxv-spatial-upscaler-0.9.8.safetensors"), metadata={"config": json.dumps(upsampler)})
    tokenizer = root / "tokenizer"
    tokenizer.mkdir()
    corpus = root / "corpus.txt"
    corpus.write_text("\n".join(["a girl blinks and her hair sways in the wind",
                                 "worst quality inconsistent motion blurry jittery distorted"] * 50))
    sentencepiece.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(tokenizer / "spiece"),
                                             vocab_size=40, pad_id=0, eos_id=1, unk_id=2, bos_id=-1)
    corpus.unlink()
    (tokenizer / "spiece.vocab").unlink()
    T5Tokenizer(str(tokenizer / "spiece.model"), extra_ids=0).save_pretrained(str(tokenizer))
    if not (tokenizer / "added_tokens.json").exists():
        (tokenizer / "added_tokens.json").write_text("{}")
    encoder = T5EncoderModel(T5Config(vocab_size=64, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4))
    encoder.save_pretrained(str(root / "text_encoder"), max_shard_size="60KB", safe_serialization=True)


@unittest.skipIf(torch is None, "LTX pipeline dependencies are not installed")
class LtxPipelineTests(unittest.TestCase):
    def setUp(self):
        self.worker = runpy.run_path(str(WORKER))
        self.scratch = tempfile.TemporaryDirectory()
        root = Path(self.scratch.name) / "package"
        root.mkdir()
        build_package(root)
        # The fixture replaces the pinned production sizes; names and layout stay the same.
        self.worker["LTX_FILES"].clear()
        self.worker["LTX_FILES"].update({name: ((root / name).stat().st_size, "") for name in (
            "ltxv-2b-0.9.8-distilled.safetensors", "ltxv-spatial-upscaler-0.9.8.safetensors",
            "text_encoder/model-00001-of-00002.safetensors",
            "text_encoder/model-00002-of-00002.safetensors")})
        self.files = self.worker["ltx_layout"](root)

    def tearDown(self):
        self.scratch.cleanup()

    def keyframes(self):
        from PIL import Image

        paths = []
        for n, color in enumerate(((240, 200, 180), (60, 90, 200), (30, 160, 70))):
            path = Path(self.scratch.name) / f"key-{n}.png"
            Image.new("RGB", (432, 288), color).save(path)
            paths.append(path)
        return paths

    def test_warm_batch_renders_first_last_and_keyframe_clips_independently(self):
        from unittest.mock import patch
        from ltx_video.pipelines.pipeline_ltx_video import LTXMultiScalePipeline

        start, middle, end = self.keyframes()
        spec = {"width": 288, "height": 192, "frames": 17, "fps": 24}
        clips = [
            {"prompt": "A girl blinks.", "seed": 42, "conditioning": [(start, 0, 1.0)]},
            {"prompt": "A girl smiles.", "seed": 43, "conditioning": [(start, 0, 1.0), (end, 16, 1.0)]},
            {"prompt": "A girl blinks.", "seed": 44,
             "conditioning": [(start, 0, 1.0), (middle, 8, 1.0), (end, 16, 1.0)]},
        ]
        cpu = torch.device("cpu")
        calls = []
        original = LTXMultiScalePipeline.__call__

        def spy(pipeline, *args, **kwargs):
            calls.append(kwargs)
            return original(pipeline, *args, **kwargs)

        multiscale, pipeline, embeddings, timings = self.worker["load_ltx"](
            spec, self.files, [c["prompt"] for c in clips], cpu, cpu, torch.float32, torch.bfloat16)
        # Two distinct prompts plus the shared negative prompt, encoded once each.
        self.assertEqual(timings["prompts_encoded"], 3)
        self.assertEqual(len(embeddings), 3)
        outputs = []
        with patch.object(LTXMultiScalePipeline, "__call__", spy):
            for clip in clips:
                images, clip_timings, _memory = self.worker["render_ltx_clip"](
                    spec, clip, clip["conditioning"], multiscale, pipeline, embeddings, cpu,
                    torch.float32)
                self.assertEqual(tuple(images.shape), (1, 3, 17, 192, 288))
                self.assertGreater(clip_timings["denoising_seconds"], 0)
                outputs.append(images)
            # Rendering clip 2 alone again gives the same pixels: seeds and inputs are per clip.
            again, _timings, _memory = self.worker["render_ltx_clip"](
                spec, clips[1], clips[1]["conditioning"], multiscale, pipeline, embeddings, cpu,
                torch.float32)
        self.assertTrue(torch.equal(again, outputs[1]))
        self.assertFalse(torch.equal(outputs[0], outputs[1]))
        # Upstream offload moves the second pass off the GPU (notebook v10 failure).
        self.assertTrue(all(call["offload_to_cpu"] is False for call in calls))
        self.assertTrue(all(call["enhance_prompt"] is False for call in calls))
        frames = [[item.media_frame_number for item in call["conditioning_items"]] for call in calls]
        self.assertEqual(frames[:3], [[0], [0, 16], [0, 8, 16]])
        for call in calls:
            for item in call["conditioning_items"]:
                self.assertEqual(tuple(item.media_item.shape), (1, 3, 1, 192, 288))
        output = Path(self.scratch.name) / "clip-03.mp4"
        self.worker["write_mp4"](outputs[2], output, 24)
        self.worker["verify_mp4"](output, 17)

    def test_clip_validation_rejects_bad_frames_hashes_and_aspect(self):
        start, middle, end = self.keyframes()
        images = {0: (start, 432, 288, "a"), 1: (end, 432, 288, "b"), 2: (middle, 400, 288, "c")}
        spec = {"width": 288, "height": 192, "frames": 17}

        def clip(*items, mode="keyframes"):
            return {"output": "clip-01.mp4", "mode": mode, "conditioning": [
                {"frame": f, "image": i, "sha256": h, "strength": 1.0} for f, i, h in items]}

        ok = clip((0, 0, "a"), (16, 1, "b"), mode="first-last")
        self.assertEqual(self.worker["ltx_clips"](dict(spec, clips=[ok]), images),
                         [[(start, 0, 1.0), (end, 16, 1.0)]])
        for bad, message in (
                (clip((8, 0, "a")), "start at 0"),
                (clip((0, 0, "a"), (17, 1, "b")), "strictly"),
                (clip((0, 0, "a"), (8, 1, "b"), (8, 1, "b")), "strictly"),
                (clip((0, 0, "a"), (16, 1, "x")), "verified image"),
                (clip((0, 0, "a"), (8, 2, "c")), "aspect")):
            with self.assertRaisesRegex(ValueError, message):
                self.worker["ltx_clips"](dict(spec, clips=[bad]), images)

    def test_layout_rejects_a_wrong_size(self):
        worker = self.worker
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            for name in (*worker["LTX_FILES"], *worker["LTX_SMALL_FILES"]):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "unexpected size"):
                worker["ltx_layout"](root)


if __name__ == "__main__":
    unittest.main()
