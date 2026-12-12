from contextlib import nullcontext
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import Mock, patch


class WorkerEnvironmentTests(unittest.TestCase):
    def test_remote_environment_skips_ensurepip_and_targets_its_interpreter(self):
        worker = runpy.run_path(str(Path(__file__).resolve().parents[1] / "worker/run.py"))
        with patch.object(Path, "mkdir"), patch("subprocess.run") as run:
            run.return_value.returncode = 17
            self.assertEqual(worker["run_in_worker_environment"]("worker.py"), 17)
        self.assertEqual(run.call_args_list[0].args[0][1:5],
                         ["-m", "venv", "--without-pip", "--system-site-packages"])
        child = run.call_args_list[1]
        self.assertEqual(child.kwargs["env"]["FOXVID_BASE_PYTHON"], sys.executable)
        with patch.dict(os.environ, FOXVID_BASE_PYTHON="base-python"), patch("subprocess.run") as run:
            worker["install"]("fixture")
        self.assertEqual(run.call_args.args[0][:6],
                         ["base-python", "-m", "pip", "--python", sys.executable, "install"])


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
        for embedding in (positive, negative):
            embedding.to.return_value.shape = (1, 512, 4096)
        encoder = transformers.UMT5EncoderModel.from_pretrained.return_value

        def reference_encode(*_args, **_kwargs):
            for _ in range(2):
                encoder.register_forward_pre_hook.call_args.args[0](encoder, ())
                encoder.register_forward_hook.call_args.args[0](encoder, (), None)
            return positive, negative

        diffusers.WanPipeline.return_value.encode_prompt.side_effect = reference_encode
        root = Path("managed-mount")

        with patch.dict(sys.modules, torch=torch, transformers=transformers, diffusers=diffusers):
            embeddings, timings = worker["encode_wan_prompts"](root, "Rain", torch.float16)
            worker["load_wan_renderer"](root, torch.float16)

        transformers.UMT5EncoderModel.from_pretrained.assert_called_once_with(
            root / "text_encoder", dtype="bf16", use_safetensors=True, local_files_only=True,
        )
        self.assertEqual(embeddings, (positive.to.return_value, negative.to.return_value))
        self.assertEqual(diffusers.WanPipeline.return_value.encode_prompt.call_args.kwargs,
                         {"negative_prompt": worker["NEGATIVE_PROMPT"], "device": "cpu",
                          "max_sequence_length": 512})
        self.assertGreaterEqual(timings["cpu_text_encoder_loading_seconds"], 0)
        self.assertGreaterEqual(timings["cpu_text_encoder_forward_seconds"], 0)
        diffusers.UniPCMultistepScheduler.from_pretrained.assert_called_once_with(
            root / "scheduler", local_files_only=True,
        )
        positive.to.assert_called_once_with(dtype="fp16")
        negative.to.assert_called_once_with(dtype="fp16")
        self.assertEqual(diffusers.WanPipeline.call_args_list[0].kwargs["vae"], None)
        self.assertIsNone(diffusers.WanPipeline.call_args.kwargs["text_encoder"])
        self.assertIsNone(diffusers.WanPipeline.call_args.kwargs["tokenizer"])
        self.assertEqual(diffusers.AutoencoderKLWan.from_pretrained.call_args.kwargs["torch_dtype"], "fp32")
        self.assertEqual(diffusers.WanTransformer3DModel.from_pretrained.call_args.kwargs["torch_dtype"], "fp16")


class InputVerificationTests(unittest.TestCase):
    def setUp(self):
        import hashlib
        import json
        import tempfile
        self.worker = runpy.run_path(str(Path(__file__).resolve().parents[1] / "worker/run.py"))
        self.root = Path(tempfile.mkdtemp())
        mount = self.root / "datasets" / "owner" / "foxvid-input-abc"
        mount.mkdir(parents=True)
        frame = b"synthetic frame"
        manifest = json.dumps({"nonce": "n1"}).encode()
        (mount / "frame-000000.png").write_bytes(frame)
        (mount / "foxvid-input.json").write_bytes(manifest)
        self.mount = mount
        self.expected = {"nonce": "n1", "files": [
            {"name": "frame-000000.png", "bytes": len(frame), "sha256": hashlib.sha256(frame).hexdigest()},
            {"name": "foxvid-input.json", "bytes": len(manifest), "sha256": hashlib.sha256(manifest).hexdigest()},
        ]}

    def tearDown(self):
        import shutil
        shutil.rmtree(self.root)

    def test_mounted_bytes_are_verified_by_nonce_and_hash(self):
        report = self.worker["verify_input"](self.expected, self.root)
        self.assertTrue(report["verified"])
        self.assertEqual([f["sha256"] for f in report["files"]], [f["sha256"] for f in self.expected["files"]])

    def test_wrong_hash_extra_file_and_missing_mount_fail(self):
        (self.mount / "frame-000000.png").write_bytes(b"altered frame!!")
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            self.worker["verify_input"](self.expected, self.root)
        (self.mount / "extra.txt").write_text("x")
        with self.assertRaisesRegex(RuntimeError, "inventory"):
            self.worker["verify_input"](self.expected, self.root)
        with self.assertRaisesRegex(RuntimeError, "found 0"):
            self.worker["verify_input"](dict(self.expected, nonce="other"), self.root)


class LtxBatchRecoveryTests(unittest.TestCase):
    def test_a_failed_clip_is_recorded_and_the_others_are_kept(self):
        import json
        import tempfile

        worker = runpy.run_path(str(Path(__file__).resolve().parents[1] / "worker/run.py"))
        scope = worker["render_ltx"].__globals__
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.device_count.return_value = 2
        torch.cuda.max_memory_allocated.return_value = 1
        torch.cuda.max_memory_reserved.return_value = 2
        torch.cuda.get_device_capability.return_value = (7, 5)
        torch.version.cuda = "12"
        torch.__version__ = "fixture"
        torch.cuda.get_device_properties.return_value = Mock(total_memory=16)
        torch.cuda.get_device_properties.return_value.name = "T4"
        torch.device.side_effect = lambda name: Mock(type="cuda", name=name)
        spec = {"width": 288, "height": 192, "frames": 17, "fps": 24, "batch": True,
                "weights": "w", "code_revision": "c",
                "input": {"frames": [{"index": 0, "file": "frame-000000.png", "width": 432,
                                      "height": 288, "sha256": "a"}]},
                "clips": [{"output": f"clip-0{n}.mp4", "mode": "first", "seed": n, "prompt": "p",
                           "conditioning": [{"frame": 0, "image": 0, "sha256": "a", "strength": 1.0}]}
                          for n in (1, 2, 3)]}
        rendered = []

        def render(_spec, clip, *_args):
            if clip["seed"] == 2:
                raise RuntimeError("CUDA out of memory (fixture)")
            rendered.append(clip["seed"])
            return "video", {"denoising_seconds": 1.0}, {"cuda_peak_allocated_bytes": 1}

        def write(_video, output, _fps):
            Path(output).write_bytes(b"mp4 " + output.name.encode())

        with tempfile.TemporaryDirectory() as scratch, \
                patch.dict(sys.modules, torch=torch), \
                patch.dict(scope, verify_input=lambda _e: {"verified": True, "mount": "m", "files": []},
                           attached_model=lambda _w: Path("root"), ltx_layout=lambda _r: {},
                           install_ltx=lambda _s: None,
                           load_ltx=lambda *_a: (None, None, {}, {"prompts_encoded": 2,
                                                                  "model_loading_wall_seconds": 3.0}),
                           render_ltx_clip=render, write_mp4=write, verify_mp4=lambda *_a: None,
                           version=lambda _n: "x"):
            work = Path(scratch)
            worker["render_ltx"](spec, work)
            manifest = json.loads((work / "manifest.json").read_text())
            self.assertEqual(rendered, [1, 3])
            self.assertEqual([c["status"] for c in manifest["clips"]], ["ok", "failed", "ok"])
            self.assertEqual(manifest["status"], "partial")
            self.assertIn("out of memory", manifest["clips"][1]["error"])
            self.assertFalse((work / "clip-02.mp4").exists())
            self.assertEqual(len(manifest["clips"][0]["sha256"]), 64)
            self.assertEqual(manifest["timings"]["model_loading_wall_seconds"], 3.0)
            # A single clip still fails the job.
            single = dict(spec, batch=False, clips=[spec["clips"][1]])
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                worker["render_ltx"](single, work)
