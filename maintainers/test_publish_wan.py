import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from publish_wan import PublicationError, fingerprint, require_cpu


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
