use serde_json::Value;
use std::{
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
