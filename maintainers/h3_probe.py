"""FV-019 mount and headless transport prototype. No provider submission."""

import hashlib
import http.client
import json
from pathlib import Path
import re
import time
from uuid import UUID


def verify_mount(root, assets, *, full_hash=False):
    """Check an allowlisted attachment. Hash the full package only at preflight."""
    root = Path(root).resolve(strict=True)
    found = {}
    for asset in assets:
        name = asset["path"]
        parts = name.split("/")
        if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", p) or p in (".", "..") for p in parts):
            raise ValueError("Invalid mounted asset path")
        path = root.joinpath(*parts).resolve(strict=True)
        if name in found or not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Invalid mounted asset")
        if path.stat().st_size != asset["bytes"]:
            raise ValueError(f"Unexpected size for {name}")
        if full_hash:
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != asset["sha256"]:
                    raise ValueError(f"Unexpected SHA-256 for {name}")
        found[name] = path
    return found


def prepare_graph(raw, digest, slots, *, prompt, first, last, seed, job):
    """Bind private inputs to an operator-reviewed, immutable local API graph."""
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Unreviewed H3 workflow")
    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 8000:
        raise ValueError("Invalid prompt")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Invalid seed")
    if not re.fullmatch(r"[a-z0-9-]{1,80}", job):
        raise ValueError("Invalid job label")
    expected = {"prompt", "first", "seed", "prefix"} | ({"last"} if last is not None else set())
    if set(slots) != expected:
        raise ValueError("Workflow slots do not match the conditioning mode")
    for name in (first,) if last is None else (first, last):
        if not isinstance(name, str) or not re.fullmatch(r"frame-[0-9]{6}\.png", name):
            raise ValueError("Expected a verified staged PNG basename")
    values = dict(prompt=prompt, first=first, last=last, seed=seed, prefix=job + "/h3")
    graph = json.loads(raw)
    if len({(node, field) for node, field in slots.values()}) != len(slots):
        raise ValueError("Workflow slots overlap")
    for name, (node, field) in slots.items():
        inputs = graph[node]["inputs"]
        if field not in inputs or type(inputs[field]) is not type(values[name]):
            raise ValueError(f"Invalid slot for {name}")
        inputs[field] = values[name]
    return graph


def loopback_request(port, method, path, payload, timeout):
    """Use only the worker's loopback service, without proxies or redirects."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, None if payload is None else json.dumps(payload),
                     {"Content-Type": "application/json"})
        reply = conn.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"Local H3 engine returned HTTP {reply.status}")
        max_bytes = 4 * 1024 * 1024
        raw = reply.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError("Oversized H3 engine response")
        return json.loads(raw)
    finally:
        conn.close()


def run_graph(request, graph, output_root, output_node, job, *, seconds, poll_seconds=2):
    """Submit once. The worker supervisor owns process-group shutdown on failure."""
    if not re.fullmatch(r"[a-z0-9-]{1,80}", job):
        raise ValueError("Invalid job label")
    deadline = time.monotonic() + seconds

    def call(method, path, body=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("H3 request exceeded its deadline")
        return request(method, path, body, min(remaining, 10))

    result = call("POST", "/prompt", {"prompt": graph})
    if result.get("node_errors"):
        raise RuntimeError("H3 workflow failed validation")
    prompt_id = str(UUID(result["prompt_id"]))
    while True:
        entry = call("GET", f"/history/{prompt_id}").get(prompt_id)
        if entry:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError("H3 workflow execution failed")
            if status.get("completed"):
                if status.get("status_str") != "success":
                    raise RuntimeError("Unexpected terminal H3 status")
                files = entry["outputs"][output_node]
                candidates = [item for key in ("videos", "gifs", "images")
                              for item in files.get(key, []) if item["filename"].endswith(".mp4")]
                if len(candidates) != 1:
                    raise RuntimeError("Expected one H3 MP4")
                item = candidates[0]
                if (item.get("type") != "output" or item.get("subfolder") != job
                        or not re.fullmatch(r"h3[A-Za-z0-9_-]*\.mp4", item["filename"])):
                    raise ValueError("Unexpected H3 output path")
                root = Path(output_root).resolve(strict=True)
                output = (root / job / item["filename"]).resolve(strict=True)
                if output.parent != root / job or not output.is_file() or output.stat().st_size == 0:
                    raise ValueError("Invalid H3 output file")
                return output
        time.sleep(max(0, min(poll_seconds, deadline - time.monotonic())))
