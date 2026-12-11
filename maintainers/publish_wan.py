"""One-time publication of the official Wan Diffusers files from Kaggle CPU."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
SLUG = "foxvid-wan2-1-t2v-1-3b"
VARIATION = "diffusers"
COMPONENTS = {"scheduler", "tokenizer", "text_encoder", "transformer", "vae"}
LICENSE_URL = "https://raw.githubusercontent.com/Wan-Video/Wan2.1/main/LICENSE.txt"
SECRET = "FOXVID_PUBLISH_TOKEN"
SCRATCH = Path("/kaggle/temp")
REPORT = Path("/kaggle/working/foxvid-publication.json")


class PublicationError(Exception):
    pass


def require_cpu():
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "").lower() != "interactive":
        raise PublicationError("Open a temporary interactive Kaggle notebook with Accelerator set to None.")
    if os.environ.get("TPU_NAME") or list(Path("/dev").glob("accel*")) or Path("/dev/nvidia0").exists():
        raise PublicationError("An accelerator device is visible. Restart the session on CPU.")
    if shutil.which("nvidia-smi"):
        probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        if "GPU " in probe.stdout:
            raise PublicationError("A GPU is visible. Restart the session on CPU.")


@contextmanager
def quiet_provider():
    """Suppress provider HTTP diagnostics that may include signed URLs."""
    previous = logging.root.manager.disable
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        logging.disable(logging.CRITICAL)
        try:
            yield
        finally:
            logging.disable(previous)


@contextmanager
def publisher_token():
    from kaggle_secrets import UserSecretsClient

    with quiet_provider():
        token = UserSecretsClient().get_secret(SECRET)
    if not token:
        raise PublicationError(f"Attach the {SECRET} secret to this notebook.")
    previous = os.environ.get("KAGGLE_API_TOKEN")
    os.environ["KAGGLE_API_TOKEN"] = token
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("KAGGLE_API_TOKEN", None)
        else:
            os.environ["KAGGLE_API_TOKEN"] = previous


def destination(owner):
    from kagglehub.clients import build_kaggle_client
    from kagglesdk.models.types.model_api_service import ApiGetModelRequest

    request = ApiGetModelRequest()
    request.owner_slug = owner
    request.model_slug = SLUG
    with quiet_provider(), build_kaggle_client() as client:
        model = client.models.model_api_client.get_model(request)
    if model.ref != f"{owner}/{SLUG}" or not model.id or model.is_private:
        raise PublicationError("Kaggle did not confirm the exact public destination. No weights were sent.")
    return model


def source_files():
    from huggingface_hub import HfApi

    api = HfApi()
    model = api.model_info(REPO, revision=REVISION, files_metadata=True, token=False)
    encoder = api.model_info("google/umt5-xxl", token=False)
    if (model.sha != REVISION or model.private or model.gated
            or model.card_data.get("license") != "apache-2.0"
            or encoder.card_data.get("license") != "apache-2.0"):
        raise PublicationError("Upstream revision, visibility, or licence did not match.")

    serving, notices = {}, {}
    for file in model.siblings:
        path = PurePosixPath(file.rfilename)
        if path.is_absolute() or ".." in path.parts:
            raise PublicationError("Upstream file inventory contains an unsafe path.")
        if path.parts[0] in COMPONENTS or str(path) == "model_index.json":
            serving[str(path)] = file
        elif len(path.parts) == 1 and path.name.upper().startswith(("LICENSE", "NOTICE", "COPYING", "README")):
            notices[str(path)] = file
    if ({"model_index.json"} - serving.keys()
            or {PurePosixPath(name).parts[0] for name in serving} - {"model_index.json"} != COMPONENTS
            or not all(file.size is not None and (file.lfs or file.blob_id)
                       for file in (serving | notices).values())):
        raise PublicationError("The official file inventory is incomplete.")
    return serving, notices


def fingerprint(path, upstream):
    size = path.stat().st_size
    if size != upstream.size:
        raise PublicationError(f"Size mismatch for {upstream.rfilename}.")
    digest = hashlib.sha256()
    git_blob = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            if not upstream.lfs:
                git_blob.update(chunk)
    actual = digest.hexdigest()
    if upstream.lfs:
        matches = actual == upstream.lfs.sha256
    else:
        matches = git_blob.hexdigest() == upstream.blob_id
    if not matches:
        raise PublicationError(f"Digest mismatch for {upstream.rfilename}.")
    return {"size": size, "sha256": actual}


def stage_model(working, serving, notices, handle):
    from huggingface_hub import hf_hub_download

    stage = working / "model"
    stage.mkdir()
    if not any(name.upper().startswith("LICENSE") for name in notices):
        with urlopen(LICENSE_URL, timeout=30) as response:
            license_text = response.read(64 * 1024).decode()
        if "Apache License" not in license_text or "4. Redistribution." not in license_text:
            raise PublicationError("Could not verify the official licence text.")
        (stage / "LICENSE.txt").write_text(license_text, encoding="utf-8")

    inventory = {}
    for name, upstream in sorted((serving | notices).items()):
        with quiet_provider():
            path = Path(hf_hub_download(REPO, name, revision=REVISION, token=False, local_dir=stage))
        verified = fingerprint(path, upstream)
        if name in serving:
            inventory[name] = verified

    (stage / "FOXVID-ATTRIBUTION.txt").write_text(
        "Original model by the Wan-AI developers (Alibaba Wan Team).\n"
        f"Source: https://huggingface.co/{REPO}/tree/{REVISION}\n"
        "Text encoder and tokenizer derive from Google's UMT5-XXL: "
        "https://huggingface.co/google/umt5-xxl\n"
        "FoxVid hosts an independent redistribution of the upstream serving files. "
        "FoxVid has not modified the model weights. See the included Apache 2.0 licence.\n",
        encoding="utf-8",
    )
    evidence = {"source": REPO, "revision": REVISION, "destination": handle, "files": inventory}
    manifest = json.dumps(evidence, indent=2) + "\n"
    (stage / "foxvid-upstream.json").write_text(manifest, encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(manifest, encoding="utf-8")
    shutil.rmtree(stage / ".cache", ignore_errors=True)
    return stage


def run_remote(action, owner):
    require_cpu()
    handle = f"{owner}/{SLUG}/pytorch/{VARIATION}"
    with publisher_token():
        model = destination(owner)
    version = next((v.version_number for v in model.instances if v.slug == VARIATION), None)
    if action == "check":
        serving, _ = source_files()
        print(json.dumps({"destination": handle, "public": True, "existing_version": version,
                          "serving_bytes": sum(file.size for file in serving.values())}))
        return
    if version is not None:
        raise PublicationError("The variation already exists. Inspect it without uploading again.")

    SCRATCH.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="foxvid-publish-", dir=SCRATCH) as temp:
        working = Path(temp)
        os.environ["HF_HOME"] = str(working / "hf-cache")
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        serving, notices = source_files()
        sizes = [file.size for file in (serving | notices).values()]
        if shutil.disk_usage(working).free < sum(sizes) + max(sizes):
            raise PublicationError("Insufficient Kaggle scratch space to stage the official files.")
        print("Staging and verifying the pinned source on Kaggle CPU.", flush=True)
        stage = stage_model(working, serving, notices, handle)
        print("Source checksums verified. Uploading the public variation.", flush=True)
        with publisher_token():
            if any(v.slug == VARIATION for v in destination(owner).instances):
                raise PublicationError("The variation now exists. No upload was sent.")
            try:
                import kagglehub

                with quiet_provider():
                    kagglehub.model_upload(handle, str(stage), license_name="Apache 2.0")
            except Exception:
                raise PublicationError(
                    "KaggleHub did not acknowledge the upload. Inspect the Models page before any retry."
                ) from None
    print(json.dumps({"status": "uploaded", "destination": handle, "manifest": str(REPORT)}))


def compare(manifest_path, report_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    handle = report.get("package", "")
    base, _, version = handle.rpartition("/")
    required_checks = {"model_access": "kaggle_managed_mount", "model_hub_offline": True,
                       "cpu_prompt_encoding": "bfloat16", "cpu_render_models_loaded": True,
                       "mp4_frames_decoded": 17}
    if (manifest.get("source") != REPO or manifest.get("revision") != REVISION
            or report.get("format") != 3 or report.get("status") != "ok"
            or report.get("expected_upstream_revision") != REVISION
            or report.get("upstream_source") != REPO or report.get("checks") != required_checks
            or base != manifest.get("destination") or not re.fullmatch(r"[1-9][0-9]*", version)
            or not manifest.get("files") or manifest["files"] != report.get("files")):
        raise PublicationError("The mounted CPU preflight does not match the verified source manifest.")
    print(json.dumps({"status": "verified", "package": handle, "revision": REVISION,
                      "files": len(manifest["files"])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("check", "publish"):
        command = commands.add_parser(name)
        command.add_argument("--owner", required=True)
        if name == "publish":
            command.add_argument("--public-confirmed", required=True, action="store_true",
                                 help="Acknowledge you checked the public model from a signed-out browser.")
    verify = commands.add_parser("compare")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("preflight", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "compare":
            compare(args.manifest, args.preflight)
        else:
            if not re.fullmatch(r"[a-z0-9_][a-z0-9_-]{0,99}", args.owner):
                raise PublicationError("Invalid Kaggle owner slug.")
            run_remote(args.action, args.owner)
    except PublicationError as error:
        parser.exit(1, f"{error}\n")
    except Exception as error:
        parser.exit(1, f"{args.action} failed ({type(error).__name__}). "
                    "Check the account, secret, or connection before retrying.\n")


if __name__ == "__main__":
    main()
