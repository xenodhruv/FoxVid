import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from prototype import load_renderer, prepare_t5_shard


class NativeLinear(torch.nn.Linear):
    @classmethod
    def from_config(cls, config):
        return cls(config["width"], config["width"], bias=False)

    def load_state_dict(self, weights, **options):
        prefix = self.prefix
        return super().load_state_dict(
            {key.removeprefix(prefix): value for key, value in weights.items()
             if key.startswith(prefix)}, **options)


class Vae(NativeLinear):
    prefix = "vae."


class Dit(NativeLinear):
    prefix = "model.diffusion_model."


class Scheduler:
    @classmethod
    def from_config(cls, config):
        return config


class CountedOpen:
    def __init__(self):
        self.opens = 0
        self.reads = []

    def __call__(self, path, **options):
        self.opens += 1
        inner = safe_open(path, **options)
        reads = self.reads

        class Reader:
            def __enter__(self):
                self.handle = inner.__enter__()
                return self

            def __exit__(self, *args):
                return inner.__exit__(*args)

            def keys(self):
                return self.handle.keys()

            def metadata(self):
                return self.handle.metadata()

            def get_tensor(self, key):
                reads.append(key)
                return self.handle.get_tensor(key)

        return Reader()


class PrototypeTests(unittest.TestCase):
    def test_t5_cast_preserves_wo_keys_shapes_and_runtime_values(self):
        with TemporaryDirectory(dir=Path.cwd()) as scratch:
            source, target = (Path(scratch) / name for name in ("source.safetensors", "target.safetensors"))
            original = {
                "shared.weight": torch.tensor([[0.12345, -1.25], [3.0, 100.03]]),
                "encoder.block.0.wo.weight": torch.tensor([[0.12345, 1.0]]),
            }
            save_file(original, source, metadata={"format": "pt"})
            self.assertEqual(prepare_t5_shard(source, target, original), 16)
            result = load_file(target)
            self.assertEqual(set(result), set(original))
            for key, tensor in original.items():
                expected = tensor if ".wo." in key else tensor.half()
                torch.testing.assert_close(result[key], expected, rtol=0, atol=0)

    def test_refuses_mismatched_index_and_half_overflow(self):
        with TemporaryDirectory(dir=Path.cwd()) as scratch:
            source, target = (Path(scratch) / name for name in ("source.safetensors", "target.safetensors"))
            save_file({"shared.weight": torch.tensor([70000.0])}, source)
            with self.assertRaisesRegex(ValueError, "names"):
                prepare_t5_shard(source, target, {"wrong"})
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                prepare_t5_shard(source, target, {"shared.weight"})
            self.assertFalse(target.exists())

    def test_combined_open_preserves_outputs_and_reads_each_weight_once(self):
        with TemporaryDirectory(dir=Path.cwd()) as scratch:
            path = Path(scratch) / "native.safetensors"
            weights = {
                "vae.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16),
                "model.diffusion_model.weight": torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.float16),
            }
            config = {"vae": {"width": 2}, "transformer": {"width": 2}, "scheduler": {"x": 1}}
            save_file(weights, path, metadata={"config": json.dumps(config)})
            counter = CountedOpen()
            vae, dit, scheduler, _ = load_renderer(
                path, Vae, Dit, Scheduler, "cpu", torch.float32, open_checkpoint=counter)
            self.assertEqual(counter.opens, 1)
            self.assertCountEqual(counter.reads, weights)
            self.assertEqual(scheduler, config["scheduler"])
            baseline_vae = Vae.from_config(config["vae"])
            baseline_vae.load_state_dict(load_file(path))
            with torch.device("meta"):
                baseline_dit = Dit.from_config(config["transformer"])
            baseline_dit.load_state_dict(load_file(path), assign=True)
            x = torch.tensor([[1.25, -0.25]])
            torch.testing.assert_close(vae(dit(x)), baseline_vae(baseline_dit.float()(x)), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
