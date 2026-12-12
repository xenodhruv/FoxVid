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
    def test_first_frame_two_pass_render_writes_a_verified_mp4(self):
        from PIL import Image

        worker = runpy.run_path(str(WORKER))
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "package"
            root.mkdir()
            build_package(root)
            # The fixture replaces the pinned production sizes; names and layout stay the same.
            worker["LTX_FILES"].clear()
            worker["LTX_FILES"].update({name: ((root / name).stat().st_size, "") for name in (
                "ltxv-2b-0.9.8-distilled.safetensors", "ltxv-spatial-upscaler-0.9.8.safetensors",
                "text_encoder/model-00001-of-00002.safetensors",
                "text_encoder/model-00002-of-00002.safetensors")})
            files = worker["ltx_layout"](root)
            keyframe = Path(scratch) / "keyframe.png"
            Image.new("RGB", (384, 256), (240, 200, 180)).save(keyframe)
            spec = {"prompt": "A girl blinks.", "seed": 42, "width": 288, "height": 192,
                    "frames": 17, "fps": 24}
            cpu = torch.device("cpu")
            from unittest.mock import patch
            from ltx_video.pipelines.pipeline_ltx_video import LTXMultiScalePipeline

            calls = []
            original = LTXMultiScalePipeline.__call__

            def spy(pipeline, *args, **kwargs):
                calls.append(kwargs)
                return original(pipeline, *args, **kwargs)

            with patch.object(LTXMultiScalePipeline, "__call__", spy):
                images, marks, text, _stages = worker["run_ltx"](
                    spec, files, keyframe, cpu, cpu, torch.float32, torch.bfloat16)
            # Upstream offload moves the second pass off the GPU (notebook v10 failure).
            self.assertIs(calls[0]["offload_to_cpu"], False)
            self.assertIs(calls[0]["enhance_prompt"], False)
            self.assertEqual(len(calls), 1)
            self.assertEqual(tuple(images.shape), (1, 3, 17, 192, 288))
            self.assertEqual(len(marks), 10)
            self.assertEqual(text["text_dtype"], "torch.bfloat16")
            output = Path(scratch) / "video.mp4"
            worker["write_mp4"](images, output, 24)
            worker["verify_mp4"](output, 17)

    def test_layout_rejects_a_wrong_size(self):
        worker = runpy.run_path(str(WORKER))
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            for name in (*worker["LTX_FILES"], *worker["LTX_SMALL_FILES"]):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "unexpected size"):
                worker["ltx_layout"](root)


if __name__ == "__main__":
    unittest.main()
