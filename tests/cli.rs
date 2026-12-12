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
