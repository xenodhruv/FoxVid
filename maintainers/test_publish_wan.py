import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from publish_wan import REPO, REVISION, PublicationError, compare, fingerprint, require_cpu


class PublicationTests(unittest.TestCase):
    def test_refuses_a_local_runtime(self):
        with patch.dict(os.environ, {"KAGGLE_KERNEL_RUN_TYPE": ""}):
            with self.assertRaisesRegex(PublicationError, "interactive Kaggle notebook"):
                require_cpu()

    def test_verifies_git_and_lfs_fingerprints(self):
        data = b"small model publishing fixture"
        path = Path(f".foxvid-test-{uuid4().hex}")
        path.write_bytes(data)
        self.addCleanup(path.unlink)
        sha256 = hashlib.sha256(data).hexdigest()
        expected = {"size": len(data), "sha256": sha256}
        git_blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False)
        local = SimpleNamespace(size=len(data), lfs=None, blob_id=git_blob.hexdigest(), rfilename="config")
        upstream_lfs = SimpleNamespace(size=len(data), lfs=SimpleNamespace(sha256=sha256), rfilename="shard")
        self.assertEqual(fingerprint(path, local), expected)
        self.assertEqual(fingerprint(path, upstream_lfs), expected)
        upstream_lfs.lfs.sha256 = "0" * 64
        with self.assertRaisesRegex(PublicationError, "Digest mismatch"):
            fingerprint(path, upstream_lfs)

    def test_comparison_requires_mount_checks_and_exact_inventory(self):
        destination = "fixture/model/pytorch/diffusers"
        files = {"model_index.json": {"size": 12, "sha256": "a" * 64}}
        manifest = {"source": REPO, "revision": REVISION, "destination": destination, "files": files}
        report = {"format": 3, "status": "ok", "package": f"{destination}/1",
                  "upstream_source": REPO, "expected_upstream_revision": REVISION, "files": files,
                  "checks": {"model_access": "kaggle_managed_mount", "model_hub_offline": True,
                             "cpu_prompt_encoding": "bfloat16", "cpu_render_models_loaded": True,
                             "mp4_frames_decoded": 17}}
        manifest_path = Mock()
        manifest_path.read_text.return_value = json.dumps(manifest)
        report_path = Mock()
        report_path.read_text.return_value = json.dumps(report)
        with patch("builtins.print"):
            compare(manifest_path, report_path)
        report["checks"]["model_hub_offline"] = False
        report_path.read_text.return_value = json.dumps(report)
        with self.assertRaises(PublicationError):
            compare(manifest_path, report_path)
        report["checks"]["model_hub_offline"] = True
        report["files"] = {"model_index.json": {"size": 12, "sha256": "b" * 64}}
        report_path.read_text.return_value = json.dumps(report)
        with self.assertRaises(PublicationError):
            compare(manifest_path, report_path)
