import hashlib
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock

from h3_probe import loopback_request, prepare_graph, run_graph, verify_mount

PROMPT_ID = "c634aa1e-855a-4537-91b9-227ca5ac9df6"


class ProbeTests(unittest.TestCase):
    def test_loopback_transport_serializes_post_and_refuses_redirect(self):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", "https://example.invalid/")
                self.end_headers()

            def log_message(self, *_):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                port = server.server_port
                payload = {"prompt": {"1": {}}}
                self.assertEqual(loopback_request(port, "POST", "/prompt", payload, 1), payload)
                with self.assertRaisesRegex(RuntimeError, "HTTP 302"):
                    loopback_request(port, "GET", "/history/id", None, 1)
            finally:
                server.shutdown()
                thread.join()

    def test_pinned_assets_and_mount_integrity(self):
        manifest = json.loads(Path(__file__).with_name("h3_assets.json").read_bytes())
        profiles = manifest["profiles"]
        self.assertEqual(sum(x["bytes"] for x in profiles["tp2_fl2va"]), 53_844_840_488)
        self.assertEqual(sum(x["bytes"] for x in profiles["quifox_stream_fl2va"]), 23_674_414_792)
        with TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            (root / "model").write_bytes(b"stub")
            asset = dict(path="model", bytes=4, sha256=hashlib.sha256(b"stub").hexdigest())
            self.assertEqual(verify_mount(root, [asset], full_hash=True)["model"], root / "model")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_mount(root, [dict(asset, sha256="bad")], full_hash=True)
            with self.assertRaisesRegex(ValueError, "Invalid mounted asset path"):
                verify_mount(root, [dict(asset, path="../model")])

    def test_endpoint_graph_and_digest(self):
        raw = json.dumps({"1": {"class_type": "fixture", "inputs": {
            "prompt": "", "first": "", "last": "", "seed": 0, "prefix": "",
        }}}).encode()
        slots = {k: ("1", k) for k in ("prompt", "first", "last", "seed", "prefix")}
        args = dict(prompt="test", first="frame-000000.png", last="frame-000123.png",
                    seed=42, job="job-1")
        digest = hashlib.sha256(raw).hexdigest()
        self.assertEqual(prepare_graph(raw, digest, slots, **args)["1"]["inputs"]["seed"], 42)
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            prepare_graph(raw + b" ", digest, slots, **args)
        with self.assertRaisesRegex(ValueError, "conditioning mode"):
            prepare_graph(raw, digest, slots, **dict(args, last=None))
        with self.assertRaisesRegex(ValueError, "basename"):
            prepare_graph(raw, digest, slots, **dict(args, first="../private.png"))

    def test_headless_poll_returns_only_owned_mp4(self):
        with TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            output = root / "job-1" / "h3_00001_.mp4"
            output.parent.mkdir()
            output.write_bytes(b"fixture")
            item = dict(type="output", subfolder="job-1", filename=output.name)
            terminal = {"status": {"completed": True, "status_str": "success"},
                        "outputs": {"11": {"videos": [item]}}}
            observations = [{"prompt_id": PROMPT_ID}, {}, {PROMPT_ID: terminal}]
            request = Mock(side_effect=observations)
            self.assertEqual(run_graph(request, {}, root, "11", "job-1", seconds=1, poll_seconds=0), output)
            self.assertEqual([call.args[0] for call in request.call_args_list], ["POST", "GET", "GET"])
            item["subfolder"] = ".."
            request = Mock(side_effect=observations)
            with self.assertRaisesRegex(ValueError, "output path"):
                run_graph(request, {}, root, "11", "job-1", seconds=1, poll_seconds=0)

    def test_failure_and_timeout_issue_no_retry(self):
        error = {PROMPT_ID: {"status": {"status_str": "error"}}}
        request = Mock(side_effect=[{"prompt_id": PROMPT_ID}, error])
        with self.assertRaisesRegex(RuntimeError, "execution failed"):
            run_graph(request, {}, ".", "11", "job-1", seconds=1, poll_seconds=0)
        self.assertEqual(request.call_count, 2)
        untouched = Mock()
        with self.assertRaises(TimeoutError):
            run_graph(untouched, {}, ".", "11", "job-1", seconds=0)
        untouched.assert_not_called()


if __name__ == "__main__":
    unittest.main()
