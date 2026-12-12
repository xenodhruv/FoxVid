use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn state_path() -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("foxvid-cli-{}-{nonce}", std::process::id()))
}

fn cli(state: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_foxvid"));
    command
        .args(["--owner", "fixture-owner", "--state-dir"])
        .arg(state)
        .env("FOXVID_KAGGLE", state.join("provider-must-not-run"));
    command
}

#[test]
fn preflight_dry_run_pins_public_model_on_cpu_without_creating_state() {
    let state = state_path();
    let package = "fixture-owner/fixture-model/pytorch/official/7";
    let output = cli(&state)
        .args(["preflight", "--weights", package, "--dry-run"])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let metadata = &result["metadata"];
    assert_eq!(result["status"], "prepared");
    assert_eq!(result["kernel"], "fixture-owner/foxvid");
    assert_eq!(metadata["model_sources"], serde_json::json!([package]));
    assert_eq!(metadata["dataset_sources"], serde_json::json!([]));
    assert_eq!(metadata["kernel_sources"], serde_json::json!([]));
    assert_eq!(metadata["is_private"], true);
    assert_eq!(metadata["enable_gpu"], false);
    assert_eq!(metadata["enable_tpu"], false);
    assert!(!state.exists());
}

#[test]
fn tpu_diagnostic_preview_excludes_image_pins_and_model_sources() {
    let state = state_path();
    let result = cli(&state)
        .args(["tpu-diagnostic", "--dry-run"])
        .output()
        .unwrap();
    assert!(result.status.success());
    let plan: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(plan["metadata"]["kernel_type"], "notebook");
    assert_eq!(plan["metadata"]["enable_tpu"], true);
    assert_eq!(plan["metadata"]["enable_gpu"], false);
    assert_eq!(plan["metadata"]["enable_internet"], false);
    assert!(plan["metadata"].get("docker_image").is_none());
    assert!(plan["notebook"]["metadata"].get("kaggle").is_none());
    assert_eq!(plan["metadata"]["model_sources"], serde_json::json!([]));
    assert_eq!(plan["timeout_seconds"], 300);
    assert_eq!(plan["job_spec"]["accelerator"], "TpuV5E8");
    assert!(!state.exists());
}

#[test]
fn generation_dry_run_reports_accelerator_and_execution_limit() {
    let state = state_path();
    let output = cli(&state)
        .args([
            "generate",
            "--owner",
            "fixture-owner",
            "--prompt",
            "rain",
            "--width",
            "256",
            "--height",
            "160",
            "--frames",
            "17",
            "--steps",
            "12",
            "--timeout-seconds",
            "780",
            "--dry-run",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["timeout_seconds"], 780);
    assert_eq!(result["job_spec"]["accelerator"], "NvidiaTeslaT4");
    assert_eq!(result["job_spec"]["fps"], 16);
    assert_eq!(result["job_spec"]["flow_shift"], 3.0);
    assert_eq!(result["job_spec"]["guidance"], 5.0);
    assert_eq!(result["metadata"]["enable_gpu"], true);
    assert_eq!(result["metadata"]["enable_tpu"], false);
    assert!(!state.exists());
}

#[test]
fn diagnostic_reuses_existing_notebook_and_keeps_source_ownership() {
    let fixture = KaggleFixture::new();
    let mode = "normal";
    fixture.call(mode, &["tpu-diagnostic", "--confirm-new-notebook"], false);
    fixture.call(mode, &["smoke", "--confirm-new-notebook"], true);
    assert_eq!(fixture.call(mode, &["tpu-diagnostic"], true)["version"], 2);
    assert_eq!(
        fixture.call(mode, &["notebook-check"], true)["status"],
        "ready_to_reuse"
    );
    let path = fixture.0.join("remote/run.ipynb");
    let mut notebook: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let source = notebook["cells"][0]["source"].as_str().unwrap();
    notebook["cells"][0]["source"] =
        serde_json::json!(source.split_inclusive('\n').collect::<Vec<_>>());
    fs::write(&path, serde_json::to_vec(&notebook).unwrap()).unwrap();
    fixture.call(mode, &["notebook-check"], true);
    let source = &mut notebook["cells"][0]["source"];
    source[1] = serde_json::json!("# changed\n");
    fs::write(&path, serde_json::to_vec(&notebook).unwrap()).unwrap();
    assert_eq!(
        fixture.call(mode, &["notebook-check"], false)["code"],
        "notebook_ownership_unverified"
    );
}

#[test]
fn unknown_model_is_a_structured_local_error() {
    let state = state_path();
    let output = cli(&state)
        .args(["generate", "--model", "unknown-fixture", "--prompt", "rain"])
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let error: Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(error["code"], "unknown_model");
    assert_eq!(error["details"]["model"], "unknown-fixture");
    assert!(!state.exists());
}

struct KaggleFixture(PathBuf);

impl KaggleFixture {
    fn new() -> Self {
        let fixture = Self(state_path());
        fs::create_dir(&fixture.0).unwrap();
        fs::create_dir(fixture.0.join("remote")).unwrap();
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kaggle.rs");
        let output = Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
            .arg("--edition=2024")
            .arg(source)
            .arg("-o")
            .arg(fixture.provider())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        fixture
    }

    fn provider(&self) -> PathBuf {
        self.0
            .join(format!("mock-kaggle{}", std::env::consts::EXE_SUFFIX))
    }

    fn call(&self, mode: &str, args: &[&str], success: bool) -> Value {
        let output = cli(&self.0.join(mode))
            .args(args)
            .env("FOXVID_KAGGLE", self.provider())
            .env("FOXVID_FIXTURE_MODE", mode)
            .env("FOXVID_FIXTURE_REMOTE", self.0.join("remote"))
            .output()
            .unwrap();
        assert_eq!(
            output.status.success(),
            success,
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(if success {
            &output.stdout
        } else {
            &output.stderr
        })
        .unwrap()
    }
}

impl Drop for KaggleFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn first_creation_uses_owner_inventory_and_requires_draft_confirmation() {
    let fixture = KaggleFixture::new();
    let mode = "absent";
    assert_eq!(
        fixture.call(mode, &["notebook-check"], true)["status"],
        "not_listed"
    );
    assert_eq!(
        fixture.call(mode, &["smoke"], false)["code"],
        "notebook_creation_confirmation_required"
    );
    assert!(!fixture.0.join("remote/run.py").exists());
    assert_eq!(
        fixture.call(mode, &["smoke", "--confirm-new-notebook"], true)["version"],
        1
    );
    // Kaggle denies all version-qualified pulls in this fixture. Reuse relies
    // on the positively identified latest source and numeric notebook ID.
    let reused = fixture.call(mode, &["smoke"], true);
    assert_eq!(reused["version"], 2);
    let job = reused["job_id"].as_str().unwrap();
    assert_eq!(fixture.call(mode, &["logs", job], true)["logs"], "12/12 █");
    fs::remove_file(fixture.0.join("remote/run.py")).unwrap();
    assert_eq!(
        fixture.call(mode, &["smoke", "--confirm-new-notebook"], false)["code"],
        "notebook_history_unavailable"
    );
}

#[test]
fn forbidden_reads_block_when_inventory_or_account_evidence_is_missing() {
    let fixture = KaggleFixture::new();
    for (mode, code) in [
        ("exact_match", "notebook_access_denied"),
        ("prior_match", "previous_notebook_exists"),
        ("bad_pagination", "notebook_listing_incomplete"),
        ("list_denied", "kaggle_access_denied"),
        ("unauthenticated", "kaggle_authentication_required"),
        ("expired", "kaggle_authentication_required"),
        ("wrong_owner", "kaggle_owner_mismatch"),
    ] {
        let result = fixture.call(mode, &["smoke", "--confirm-new-notebook"], false);
        assert_eq!(result["code"], code, "{mode}");
    }
    assert!(!fixture.0.join("remote/run.py").exists());
}

#[test]
fn historical_probe_fetch_distinguishes_cpu_completion_and_preserves_prior_evidence() {
    let fixture = KaggleFixture::new();
    let dir = fixture.0.join("history/job-a");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("job.json"), r#"{"job_id":"job-a","kernel":"fixture-owner/foxvid","kind":"tpu_probe","spec":{"accelerator":"TpuV5E8"}}"#).unwrap();
    fs::write(
        dir.join("submitted"),
        "Kernel version 5 successfully pushed.",
    )
    .unwrap();
    let remote = fixture.0.join("remote/probe.json");
    let report = r#"{"format":1,"job_id":"job-a","kind":"tpu_probe","requested":"TpuV5E8","status":"no_tpu_allocated"}"#;
    fs::write(&remote, report).unwrap();
    let destination = fixture.0.join("requested.json");
    let path = destination.to_str().unwrap();
    let custom = ["fetch", "job-a", "--output", path];
    fs::write(dir.join("intent"), "5").unwrap();
    let metadata = dir.join("kernel-metadata.json");
    fs::write(
        &metadata,
        r#"{"id":"fixture-owner/foxvid","code_file":"run.py"}"#,
    )
    .unwrap();
    fixture.call(
        "history",
        &["fetch", "job-a", "--output", path, "--keep-diagnostics"],
        true,
    );
    assert!(metadata.exists());
    assert!(!dir.join("artifacts/probe.json").exists());
    fixture.call("history", &custom, true);
    assert!(!metadata.exists());
    assert!(dir.join("intent").exists());
    fs::write(&destination, "original").unwrap();
    assert_eq!(
        fixture.call("history", &custom, false)["code"],
        "output_exists"
    );
    assert_eq!(fs::read_to_string(destination).unwrap(), "original");
    assert_eq!(
        fixture.call("history", &["prune", "job-a", "--confirm"], false)["code"],
        "prune_blocked"
    );
    let args = ["fetch", "job-a"];
    let result = fixture.call("history", &args, true);
    assert_eq!(result["probe_status"], "no_tpu_allocated");
    fs::write(remote, report.replace("job-a", "job-b")).unwrap();
    assert_eq!(
        fixture.call("history", &args, false)["code"],
        "invalid_probe_report"
    );
    assert_eq!(
        fs::read_to_string(dir.join("artifacts/probe.json")).unwrap(),
        report
    );
}

#[test]
fn interrupted_submission_cannot_be_abandoned_after_a_denied_version_read() {
    let fixture = KaggleFixture::new();
    let mode = "interrupted";
    let result = fixture.call(mode, &["smoke", "--confirm-new-notebook"], false);
    assert_eq!(result["code"], "submission_unconfirmed");
    let job = result["details"]["job_id"].as_str().unwrap();
    assert_eq!(
        fixture.call(mode, &["status", job], false)["code"],
        "notebook_version_unverified"
    );
    assert_eq!(
        fixture.call(mode, &["cleanup", job, "--confirm"], false)["code"],
        "notebook_version_unverified"
    );
    assert!(fixture.0.join(mode).join(job).join("intent").is_file());
}

#[test]
fn legacy_cleanup_cannot_record_a_listed_notebook_as_absent() {
    let fixture = KaggleFixture::new();
    let id = "foxvid-video-123456-1";
    let manifest = serde_json::json!({
        "job_id": id, "kernel": format!("fixture-owner/{id}"), "kind": "smoke", "spec": {}
    });
    for mode in ["legacy_listed", "legacy_absent"] {
        let dir = fixture.0.join(mode).join(id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("job.json"), manifest.to_string()).unwrap();
        fs::write(
            dir.join("submitted"),
            "Kernel version 1 successfully pushed.",
        )
        .unwrap();
    }
    assert_eq!(
        fixture.call(
            "legacy_listed",
            &["cleanup", id, "--acknowledge-absent"],
            false
        )["code"],
        "notebook_access_denied"
    );
    assert_eq!(
        fixture.call("legacy_absent", &["cleanup", id], false)["code"],
        "notebook_absence_unverified"
    );
    assert_eq!(
        fixture.call(
            "legacy_absent",
            &["cleanup", id, "--acknowledge-absent"],
            true
        )["evidence"],
        "user_confirmed"
    );
}

/// Synthetic 64x48 pattern: quadrants, a diagonal and a border. No real artwork.
fn synthetic_png(path: &Path, alpha: bool) {
    let (width, height) = (64u32, 48u32);
    let channels = if alpha { 4 } else { 3 };
    let mut data = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let border = x == 0 || y == 0 || x == width - 1 || y == height - 1;
            let pixel = if border || x * height == y * width {
                [0, 0, 0]
            } else {
                match (x < width / 2, y < height / 2) {
                    (true, true) => [230, 40, 40],
                    (false, true) => [40, 200, 60],
                    (true, false) => [40, 80, 230],
                    (false, false) => [250, 220, 40],
                }
            };
            data.extend_from_slice(&pixel);
            if alpha {
                data.push(if x < 4 { 0 } else { 255 });
            }
        }
    }
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(if alpha {
        png::ColorType::Rgba
    } else {
        png::ColorType::Rgb
    });
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .add_text_chunk("Author".into(), "private-artist".into())
        .unwrap();
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&data).unwrap();
    writer.finish().unwrap();
    assert_eq!(data.len(), (width * height * channels) as usize);
    fs::write(path, out).unwrap();
}

fn worker_report(fixture: &KaggleFixture, mode: &str, job: &str, tamper: bool) {
    let spec: Value =
        serde_json::from_slice(&fs::read(fixture.0.join(mode).join(job).join("job.json")).unwrap())
            .unwrap();
    let input = &spec["spec"]["input"];
    let mut files = input["files"].clone();
    if tamper {
        files[0]["sha256"] = serde_json::json!("0".repeat(64));
    }
    let report = serde_json::json!({"status": "ok", "kind": "cpu-transport",
        "input": {"verified": true, "nonce": input["nonce"], "files": files}});
    fs::write(fixture.0.join("remote/smoke.json"), report.to_string()).unwrap();
}

#[test]
fn image_validation_happens_before_any_provider_call() {
    let state = state_path();
    fs::create_dir(&state).unwrap();
    let bad = state.join("bad.png");
    fs::write(&bad, b"\x89PNG\r\n\x1a\ntruncated").unwrap();
    let alpha = state.join("alpha.png");
    synthetic_png(&alpha, true);
    let big = state.join("big.png");
    fs::write(&big, vec![0u8; 32 * 1024 * 1024 + 1]).unwrap();
    for (path, extra, code) in [
        (&bad, &[][..], "image_invalid"),
        (&alpha, &[][..], "image_alpha_requires_background"),
        (&big, &[][..], "image_too_large"),
        (
            &alpha,
            &["--background", "ffffff", "--pad-to", "32x32"][..],
            "image_exceeds_target",
        ),
    ] {
        let output = cli(&state)
            .args(["smoke", "--image"])
            .arg(path)
            .args(extra)
            .output()
            .unwrap();
        let error: Value = serde_json::from_slice(&output.stderr).unwrap();
        assert_eq!(error["code"], code);
    }
    let output = cli(&state)
        .args([
            "smoke",
            "--dry-run",
            "--background",
            "ffffff",
            "--pad-to",
            "96x64",
            "--image",
        ])
        .arg(&alpha)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
    let input = &plan["job_spec"]["input"];
    let dataset = input["dataset"].as_str().unwrap();
    assert!(dataset.starts_with("fixture-owner/foxvid-input-"));
    assert_eq!(
        plan["metadata"]["dataset_sources"],
        serde_json::json!([format!("{dataset}/1")])
    );
    assert_eq!(plan["metadata"]["enable_internet"], false);
    assert_eq!(plan["metadata"]["enable_gpu"], false);
    assert_eq!(plan["metadata"]["model_sources"], serde_json::json!([]));
    assert_eq!(plan["timeout_seconds"], 300);
    assert_eq!(input["frames"][0]["width"], 96);
    let ops: Vec<_> = input["frames"][0]["transforms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["op"].as_str().unwrap())
        .collect();
    assert_eq!(ops, ["alpha_composite", "pad"]);
    assert!(
        !plan.to_string().contains("alpha.png"),
        "source path leaked into job spec"
    );
    assert!(!state.join("provider-must-not-run").exists());
    let _ = fs::remove_dir_all(state);
}

#[test]
fn private_input_round_trip_verifies_binding_and_cleans_only_its_dataset() {
    round_trip("input", "provider_delete_then_404");
    round_trip(
        "input_absent_403",
        "provider_delete_then_denied_read_and_owner_inventory_absent",
    );
}

fn round_trip(mode: &str, evidence: &str) {
    let fixture = KaggleFixture::new();
    let source = fixture.0.join("artwork.png");
    synthetic_png(&source, false);
    let original = fs::read(&source).unwrap();
    let image = source.to_str().unwrap();
    fixture.call(mode, &["smoke", "--confirm-new-notebook"], true);
    let submitted = fixture.call(mode, &["smoke", "--image", image], true);
    assert_eq!(submitted["version"], 2);
    let job = submitted["job_id"].as_str().unwrap();
    let dir = fixture.0.join(mode).join(job);
    let receipt: Value =
        serde_json::from_slice(&fs::read(dir.join("dataset.json")).unwrap()).unwrap();
    assert_eq!(receipt["private"], true);
    assert_eq!(receipt["version"], 1);
    assert_eq!(receipt["dataset_id"], 91);
    // Uploaded bytes are metadata-free and the notebook source carries no pixels.
    let uploaded = fs::read(fixture.0.join("remote/dataset/frame-000000.png")).unwrap();
    assert!(!uploaded.windows(14).any(|w| w == b"private-artist"));
    let notebook = fs::read_to_string(fixture.0.join("remote/run.py")).unwrap();
    assert!(!notebook.contains("artwork.png") && !notebook.contains("IDAT"));

    // Inputs are retained before a verified result is saved.
    assert_eq!(
        fixture.call(mode, &["cleanup", job], false)["code"],
        "input_retained"
    );
    worker_report(&fixture, mode, job, true);
    assert_eq!(
        fixture.call(mode, &["fetch", job], false)["code"],
        "input_unverified"
    );
    worker_report(&fixture, mode, job, false);
    assert_eq!(
        fixture.call(mode, &["fetch", job], true)["input_verified"],
        true
    );

    let preview = fixture.call(mode, &["cleanup", job], true);
    assert_eq!(preview["status"], "dry_run");
    assert!(fixture.0.join("remote/dataset").is_dir());
    let deleted = fixture.call(mode, &["cleanup", job, "--confirm"], true);
    assert_eq!(deleted["status"], "deleted");
    assert_eq!(deleted["evidence"], evidence);
    assert!(!dir.join("input").exists());
    assert!(dir.join("dataset.json").is_file());
    let again = fixture.call(mode, &["cleanup", job, "--confirm"], true);
    assert_eq!(again["status"], "already_deleted");
    assert_eq!(
        fs::read_to_string(fixture.0.join("remote/deletions")).unwrap(),
        "1"
    );
    assert_eq!(fs::read(&source).unwrap(), original, "user artwork changed");
}

#[test]
fn unsafe_or_ambiguous_datasets_are_never_attached_or_deleted() {
    let fixture = KaggleFixture::new();
    let source = fixture.0.join("art.png");
    synthetic_png(&source, false);
    let image = source.to_str().unwrap();
    for (mode, code) in [
        ("input_public", "dataset_not_private"),
        ("input_version2", "dataset_version_mismatch"),
        ("input_tamper", "dataset_hash_mismatch"),
        ("input_collision", "dataset_collision"),
        ("input_create_fails", "dataset_create_failed"),
        ("input_interrupted", "dataset_creation_unconfirmed"),
        ("input_wrong_url", "dataset_identity_mismatch"),
        ("input_denied", "dataset_status_denied"),
        ("wrong_owner", "kaggle_owner_mismatch"),
    ] {
        let remote = fixture.0.join("remote");
        let _ = fs::remove_dir_all(&remote);
        fs::create_dir(&remote).unwrap();
        fixture.call(
            mode,
            &["smoke", "--confirm-new-notebook"],
            mode != "wrong_owner",
        );
        let error = fixture.call(mode, &["smoke", "--image", image], false);
        assert_eq!(error["code"], code, "{mode}");
        assert!(
            !remote.join("pushed-metadata.json").exists(),
            "{mode} pushed"
        );
        let Some(job) = error["details"]["job_id"].as_str() else {
            continue;
        };
        assert!(
            !fixture.0.join(mode).join(job).join("intent").exists(),
            "{mode}"
        );
        // Without explicit discard, nothing is removed.
        assert_eq!(
            fixture.call(mode, &["cleanup", job, "--confirm"], false)["code"],
            "input_retained"
        );
        let discard = ["cleanup", job, "--confirm", "--discard-input"];
        match mode {
            "input_interrupted" | "input_public" => {
                // Recovered by nonce and hashes, then deleted.
                assert_eq!(fixture.call(mode, &discard, true)["status"], "deleted");
            }
            "input_collision" | "input_wrong_url" => {
                assert_eq!(
                    fixture.call(mode, &discard, false)["code"],
                    "dataset_quarantined"
                );
            }
            "input_create_fails" => {
                assert_eq!(
                    fixture.call(mode, &discard, false)["code"],
                    "dataset_creation_pending"
                );
            }
            "input_denied" => {
                assert_eq!(
                    fixture.call(mode, &discard, false)["code"],
                    "dataset_status_denied"
                );
                assert!(remote.join("dataset").is_dir());
            }
            _ => {
                assert_eq!(fixture.call(mode, &discard, false)["code"], code, "{mode}");
                assert!(remote.join("dataset").is_dir(), "{mode} deleted");
            }
        }
    }
}

#[test]
fn rejected_attachment_and_lagging_reads_keep_the_input() {
    let fixture = KaggleFixture::new();
    let source = fixture.0.join("art.png");
    synthetic_png(&source, false);
    let image = source.to_str().unwrap();
    let mode = "input_invalid_source";
    fixture.call(mode, &["smoke", "--confirm-new-notebook"], true);
    let error = fixture.call(mode, &["smoke", "--image", image], false);
    assert_eq!(error["code"], "input_not_attached");
    let job = error["details"]["job_id"].as_str().unwrap();
    // The version exists, so it is recorded and the input is kept until discarded.
    assert!(fixture.0.join(mode).join(job).join("submitted").is_file());
    assert_eq!(
        fixture.call(mode, &["cleanup", job, "--confirm"], false)["code"],
        "input_retained"
    );
    // A ready status followed by a 404 metadata read is never absence.
    fs::write(fixture.0.join("remote/metadata-404"), "").unwrap();
    let discard = ["cleanup", job, "--confirm", "--discard-input"];
    assert_eq!(
        fixture.call(mode, &discard, false)["code"],
        "dataset_unverified"
    );
    assert!(fixture.0.join("remote/dataset").is_dir());
    fs::remove_file(fixture.0.join("remote/metadata-404")).unwrap();
    assert_eq!(fixture.call(mode, &discard, true)["status"], "deleted");
}

#[test]
fn image_to_video_requests_are_checked_locally_before_the_registry() {
    let state = state_path();
    fs::create_dir_all(&state).unwrap();
    let keyframe = state.join("keyframe.png");
    synthetic_png(&keyframe, false);
    let image = keyframe.to_str().unwrap();
    let ltx = [
        "generate",
        "--model",
        "ltx-video-2b-distilled",
        "--prompt",
        "she blinks",
    ];
    let error = |extra: &[&str]| -> Value {
        let output = cli(&state).args(ltx).args(extra).output().unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        serde_json::from_slice(&output.stderr).unwrap()
    };
    assert_eq!(error(&[])["code"], "image_mismatch");
    assert_eq!(
        error(&["--image", image])["code"],
        "keyframe_aspect_mismatch"
    );
    assert!(
        error(&["--image", image, "--pad-to", "72x48", "--steps", "8"])["error"]
            .as_str()
            .unwrap()
            .contains("fixed distilled schedule")
    );
    assert!(
        error(&["--image", image, "--pad-to", "72x48", "--frames", "48"])["error"]
            .as_str()
            .unwrap()
            .contains("8n+1")
    );
    let output = cli(&state)
        .args(ltx)
        .args([
            "--image",
            image,
            "--pad-to",
            "72x48",
            "--background",
            "ffffff",
        ])
        .args(["--timeout-seconds", "900", "--dry-run"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
    let spec = &plan["job_spec"];
    assert_eq!(spec["adapter"], "ltx-native");
    assert_eq!(
        (spec["width"].clone(), spec["height"].clone()),
        (576.into(), 384.into())
    );
    assert_eq!(
        (spec["frames"].clone(), spec["fps"].clone()),
        (49.into(), 24.into())
    );
    assert!(spec["steps"].is_null() && spec["guidance"].is_null());
    assert_eq!(
        spec["code_revision"],
        "50f0aef1297574a4b29acbdb874e3a363a6d5f2e"
    );
    assert_eq!(spec["input"]["frames"][0]["width"], 72);
    assert_eq!(
        plan["metadata"]["dataset_sources"][0],
        spec["input"]["attachment"]
    );
    assert_eq!(plan["metadata"]["model_sources"][0], spec["weights"]);
    assert_eq!(plan["metadata"]["enable_gpu"], true);
    assert_eq!(plan["timeout_seconds"], 900);
    let wan = cli(&state)
        .args(["generate", "--prompt", "rain", "--image", image])
        .output()
        .unwrap();
    let wan: Value = serde_json::from_slice(&wan.stderr).unwrap();
    assert_eq!(wan["code"], "image_mismatch");
    assert!(!state.join("provider-must-not-run").exists());
    assert_eq!(fs::read_dir(&state).unwrap().count(), 1, "no job state");
    fs::remove_dir_all(&state).unwrap();
}

#[test]
fn models_lists_wan_and_ltx() {
    let state = state_path();
    let output = cli(&state).arg("models").output().unwrap();
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let ids: Vec<_> = result["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["wan-2.1-1.3b", "ltx-video-2b-distilled"]);
    assert_eq!(result["models"][1]["mode"], "image-to-video");
    assert_eq!(result["models"][1]["defaults"]["fps"], 24);
    assert!(!state.exists());
}

fn sized_png(path: &Path, width: u32, height: u32, shade: u8) {
    let data = (0..width * height)
        .flat_map(|i| [shade, (i % 251) as u8, 255 - shade])
        .collect::<Vec<_>>();
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&data).unwrap();
    writer.finish().unwrap();
    fs::write(path, out).unwrap();
}

#[test]
fn keyframe_requests_are_validated_and_deduplicated_locally() {
    let state = state_path();
    fs::create_dir_all(&state).unwrap();
    let (start, middle, end, small) = (
        state.join("start.png"),
        state.join("middle.png"),
        state.join("end.png"),
        state.join("small.png"),
    );
    sized_png(&start, 72, 48, 10);
    sized_png(&middle, 72, 48, 120);
    sized_png(&end, 72, 48, 240);
    sized_png(&small, 36, 24, 50);
    let run = |extra: &[&str]| {
        cli(&state)
            .args([
                "generate",
                "--model",
                "ltx-video-2b-distilled",
                "--prompt",
                "she smiles",
                "--image",
                start.to_str().unwrap(),
            ])
            .args(extra)
            .output()
            .unwrap()
    };
    let error = |extra: &[&str]| -> Value {
        let output = run(extra);
        assert_eq!(output.status.code(), Some(1), "{extra:?}");
        serde_json::from_slice(&output.stderr).unwrap()
    };
    let mid = format!("24={}", middle.display());
    let end_arg = end.to_str().unwrap();
    let output = run(&["--end", end_arg, "--keyframe", &mid, "--dry-run"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
    let spec = &plan["job_spec"];
    let clip = &spec["clips"][0];
    assert_eq!(clip["mode"], "keyframes");
    assert_eq!(clip["output"], "video.mp4");
    let frames: Vec<_> = clip["conditioning"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["frame"].as_u64().unwrap(), c["image"].as_u64().unwrap()))
        .collect();
    assert_eq!(frames, [(0, 0), (24, 1), (48, 2)]);
    let names: Vec<_> = spec["input"]["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "frame-000000.png",
            "frame-000001.png",
            "frame-000002.png",
            "foxvid-input.json"
        ]
    );
    for (c, frame) in clip["conditioning"]
        .as_array()
        .unwrap()
        .iter()
        .zip(spec["input"]["frames"].as_array().unwrap())
    {
        assert_eq!(c["sha256"], frame["sha256"]);
    }
    assert!(spec["batch"].is_null());
    // The same file as start and end is uploaded once.
    let looped = run(&["--end", start.to_str().unwrap(), "--dry-run"]);
    let looped: Value = serde_json::from_slice(&looped.stdout).unwrap();
    assert_eq!(looped["job_spec"]["clips"][0]["mode"], "first-last");
    assert_eq!(
        looped["job_spec"]["input"]["frames"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    for (extra, code) in [
        (
            vec!["--keyframe".to_owned(), format!("0={}", middle.display())],
            "keyframe_index_invalid",
        ),
        (
            vec!["--keyframe".to_owned(), format!("48={}", middle.display())],
            "keyframe_index_invalid",
        ),
        (
            vec![
                "--keyframe".to_owned(),
                mid.clone(),
                "--keyframe".to_owned(),
                mid.clone(),
            ],
            "keyframe_index_invalid",
        ),
        (
            vec!["--end".to_owned(), small.display().to_string()],
            "keyframe_size_mismatch",
        ),
    ] {
        let extra: Vec<&str> = extra.iter().map(String::as_str).collect();
        assert_eq!(error(&extra)["code"], code, "{extra:?}");
    }
    assert!(!state.join("provider-must-not-run").exists());
    assert_eq!(fs::read_dir(&state).unwrap().count(), 4, "no job state");
    fs::remove_dir_all(&state).unwrap();
}

fn write_batch(dir: &Path, clips: usize) -> PathBuf {
    for (name, shade) in [("start.png", 10), ("middle.png", 120), ("end.png", 240)] {
        sized_png(&dir.join(name), 72, 48, shade);
    }
    let all = [
        serde_json::json!({"prompt": "she looks", "seed": 7, "image": "start.png"}),
        serde_json::json!({"prompt": "she smiles", "seed": 7, "image": "start.png", "end": "end.png"}),
        serde_json::json!({"prompt": "she smiles", "seed": 7, "image": "start.png",
            "keyframes": {"24": "middle.png"}, "end": "end.png"}),
    ];
    let batch = serde_json::json!({
        "pad_to": "72x48", "clips": (0..clips).map(|i| all[i % 3].clone()).collect::<Vec<_>>(),
    });
    let path = dir.join("batch.json");
    fs::write(&path, batch.to_string()).unwrap();
    path
}

#[test]
fn batch_plans_one_job_with_shared_inputs_and_bounded_clips() {
    let state = state_path();
    fs::create_dir_all(&state).unwrap();
    let file = write_batch(&state, 3);
    let output = cli(&state)
        .args(["batch", "--dry-run"])
        .arg(&file)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
    let spec = &plan["job_spec"];
    assert_eq!(spec["batch"], true);
    assert_eq!(plan["timeout_seconds"], 900);
    assert_eq!(spec["model"], "ltx-video-2b-distilled");
    let clips = spec["clips"].as_array().unwrap();
    let modes: Vec<_> = clips.iter().map(|c| c["mode"].as_str().unwrap()).collect();
    assert_eq!(modes, ["first", "first-last", "keyframes"]);
    let outputs: Vec<_> = clips
        .iter()
        .map(|c| c["output"].as_str().unwrap())
        .collect();
    assert_eq!(outputs, ["clip-01.mp4", "clip-02.mp4", "clip-03.mp4"]);
    assert_eq!(spec["input"]["files"].as_array().unwrap().len(), 4);
    assert!(spec["prompt"].is_null());
    assert!(
        !plan.to_string().contains("start.png"),
        "source path leaked"
    );
    for (clips, mutate, code) in [
        (5, None, "batch_invalid"),
        (1, Some(("extra", serde_json::json!(1))), "batch_invalid"),
    ] {
        let file = write_batch(&state, clips);
        if let Some((key, value)) = mutate {
            let mut batch: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
            batch[key] = value;
            fs::write(&file, batch.to_string()).unwrap();
        }
        let output = cli(&state)
            .args(["batch", "--dry-run"])
            .arg(&file)
            .output()
            .unwrap();
        let error: Value = serde_json::from_slice(&output.stderr).unwrap();
        assert_eq!(error["code"], code);
    }
    assert!(!state.join("provider-must-not-run").exists());
    fs::remove_dir_all(&state).unwrap();
}

#[test]
fn batch_recovers_verified_clips_from_a_failed_run_after_a_transient_status_403() {
    use sha2::{Digest, Sha256};
    let fixture = KaggleFixture::new();
    let mode = "batch_error_status_403_once";
    let file = write_batch(&fixture.0, 3);
    fixture.call(mode, &["smoke", "--confirm-new-notebook"], true);
    // The fresh dataset answers 403 once although the owner lists it; submission waits it out.
    let submitted = fixture.call(mode, &["batch", file.to_str().unwrap()], true);
    assert!(fixture.0.join("remote/status-denied-once").exists());
    assert_eq!(submitted["version"], 2);
    let job = submitted["job_id"].as_str().unwrap();
    let spec: Value =
        serde_json::from_slice(&fs::read(fixture.0.join(mode).join(job).join("job.json")).unwrap())
            .unwrap();
    let input = &spec["spec"]["input"];
    let outputs = fixture.0.join("remote/outputs");
    fs::create_dir(&outputs).unwrap();

    // No manifest: nothing to recover.
    assert_eq!(
        fixture.call(mode, &["fetch", job], false)["code"],
        "job_failed"
    );

    let clip = |name: &str, body: &[u8]| {
        fs::write(outputs.join(name), body).unwrap();
        format!("{:x}", Sha256::digest(body))
    };
    let first = clip("clip-01.mp4", b"first clip bytes");
    let third = clip("clip-03.mp4", b"third clip bytes");
    let manifest = |third_hash: &str| {
        serde_json::json!({
            "job": {"job_id": job}, "status": "partial", "output": null,
            "input": {"verified": true, "nonce": input["nonce"], "files": input["files"]},
            "clips": [
                {"output": "clip-01.mp4", "status": "ok", "sha256": first},
                {"output": "clip-02.mp4", "status": "failed", "error": "OutOfMemoryError: fixture"},
                {"output": "clip-03.mp4", "status": "ok", "sha256": third_hash},
            ]
        })
        .to_string()
    };
    fs::write(outputs.join("manifest.json"), manifest(&"0".repeat(64))).unwrap();
    assert_eq!(
        fixture.call(mode, &["fetch", job], false)["code"],
        "invalid_manifest"
    );
    fs::write(outputs.join("manifest.json"), manifest(&third)).unwrap();
    let fetched = fixture.call(mode, &["fetch", job], true);
    assert_eq!(fetched["status"], "partial");
    assert_eq!(fetched["provider_status"], "error");
    assert_eq!(fetched["input_verified"], true);
    let statuses: Vec<_> = fetched["clips"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["status"].as_str().unwrap())
        .collect();
    assert_eq!(statuses, ["ok", "failed", "ok"]);
    let artifacts = fixture.0.join(mode).join(job).join("artifacts");
    assert_eq!(
        fs::read(artifacts.join("clip-03.mp4")).unwrap(),
        b"third clip bytes"
    );
    assert!(!artifacts.join("clip-02.mp4").exists());
    // The shared input dataset is then cleaned up as for a single clip.
    assert_eq!(
        fixture.call(mode, &["cleanup", job, "--confirm"], true)["status"],
        "deleted"
    );
    assert!(!fixture.0.join("remote/dataset").exists());
}
