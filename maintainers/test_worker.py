from contextlib import nullcontext
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import Mock, patch


class WanMemoryTests(unittest.TestCase):
    def test_text_and_renderer_load_separately_with_the_expected_dtypes(self):
        worker = runpy.run_path(str(Path(__file__).resolve().parents[1] / "worker/run.py"))
        torch = Mock(bfloat16="bf16", float16="fp16", float32="fp32")
        torch.inference_mode.side_effect = nullcontext
        torch.device.side_effect = str
        torch.isfinite.return_value.all.return_value.item.return_value = True
        transformers = Mock()
        diffusers = Mock()
        positive, negative = Mock(), Mock()
        diffusers.WanPipeline.return_value.encode_prompt.return_value = (positive, negative)
        root = Path("managed-mount")

        with patch.dict(sys.modules, torch=torch, transformers=transformers, diffusers=diffusers):
            embeddings = worker["encode_wan_prompts"](root, "Rain", torch.float16)
            worker["load_wan_renderer"](root, torch.float16)

        transformers.UMT5EncoderModel.from_pretrained.assert_called_once_with(
            root / "text_encoder", dtype="bf16", use_safetensors=True, local_files_only=True,
        )
        self.assertEqual(embeddings, (positive.to.return_value, negative.to.return_value))
        positive.to.assert_called_once_with(dtype="fp16")
        negative.to.assert_called_once_with(dtype="fp16")
        self.assertEqual(diffusers.WanPipeline.call_args_list[0].kwargs["vae"], None)
        self.assertIsNone(diffusers.WanPipeline.call_args.kwargs["text_encoder"])
        self.assertIsNone(diffusers.WanPipeline.call_args.kwargs["tokenizer"])
        self.assertEqual(diffusers.AutoencoderKLWan.from_pretrained.call_args.kwargs["torch_dtype"], "fp32")
        self.assertEqual(diffusers.WanTransformer3DModel.from_pretrained.call_args.kwargs["torch_dtype"], "fp16")
