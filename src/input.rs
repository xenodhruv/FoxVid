//! Private per-job Kaggle dataset carrying one normalized still.
//!
//! Lifecycle: plan (local, no provider call) -> intent file -> create -> bounded
//! readiness -> exact-version verification -> receipt. Cleanup is separate and
//! requires a resolved job, a fresh ownership check and confirmation.

use crate::Result;
use crate::image::{Prepared, frame_file, sha256_hex};
use crate::kaggle;
use crate::lifecycle::{
    Job, JobError, Scratch, http_status, needs_login, path_str, provider_error, write_synced,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    hash::{BuildHasher, RandomState},
    io::ErrorKind,
    path::Path,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub(crate) const MANIFEST_FILE: &str = "foxvid-input.json";
const VERSION: u64 = 1;
const READY_TIMEOUT: Duration = Duration::from_secs(180);
const POLL: Duration = Duration::from_secs(5);
/// A listed dataset answered one 403 right after creation (FV-014). Persistent denial is
/// still an error, so the wait for it is short.
const DENIED_RETRIES: u32 = 4;

fn nonce() -> String {
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|t| t.as_nanos())
        .unwrap_or_default();
    // RandomState keys come from the operating system's random source.
    (0..2)
        .map(|i| {
            format!(
                "{:016x}",
                RandomState::new().hash_one((seed, std::process::id(), i))
            )
        })
        .collect()
}

/// Build the dataset identity and manifest for one or more distinct images. Calls no provider.
pub(crate) fn plan(owner: &str, images: &[Prepared]) -> Value {
    let nonce = nonce();
    let slug = format!("foxvid-input-{}", &nonce[..16]);
    let frames = images
        .iter()
        .enumerate()
        .map(|(index, image)| {
            let mut frame = image.frame.clone();
            frame["index"] = json!(index);
            frame["file"] = json!(frame_file(index));
            frame
        })
        .collect::<Vec<_>>();
    let manifest = manifest(&nonce, &frames);
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).expect("serializable manifest");
    let mut files = images
        .iter()
        .zip(&frames)
        .map(|(image, frame)| json!({"name": frame["file"], "bytes": image.png.len(), "sha256": frame["sha256"]}))
        .collect::<Vec<_>>();
    files.push(json!({"name": MANIFEST_FILE, "bytes": manifest_bytes.len(), "sha256": sha256_hex(&manifest_bytes)}));
    json!({
        "dataset": format!("{owner}/{slug}"),
        "version": VERSION,
        "attachment": format!("{owner}/{slug}/{VERSION}"),
        "nonce": nonce,
        "files": files,
        "frames": frames,
    })
}

fn manifest(nonce: &str, frames: &[Value]) -> Value {
    json!({"format": 1, "kind": "foxvid-input", "nonce": nonce, "frames": frames})
}

fn manifest_bytes(input: &Value) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec_pretty(&manifest(
        input["nonce"].as_str().ok_or("Input nonce missing")?,
        input["frames"].as_array().ok_or("Input frames missing")?,
    ))?)
}

fn dataset(input: &Value) -> Result<(&str, &str)> {
    input["dataset"]
        .as_str()
        .and_then(|reference| reference.split_once('/'))
        .ok_or_else(|| "Input dataset reference missing".into())
}

fn expected_files(input: &Value) -> Result<BTreeMap<String, (u64, String)>> {
    input["files"]
        .as_array()
        .ok_or("Input files missing")?
        .iter()
        .map(|file| {
            Ok((
                file["name"]
                    .as_str()
                    .ok_or("Invalid input file")?
                    .to_owned(),
                (
                    file["bytes"].as_u64().ok_or("Invalid input size")?,
                    file["sha256"]
                        .as_str()
                        .ok_or("Invalid input hash")?
                        .to_owned(),
                ),
            ))
        })
        .collect()
}

fn error(
    job: &Job,
    code: &'static str,
    message: impl Into<String>,
    details: Value,
) -> Box<dyn std::error::Error> {
    JobError::boxed(
        code,
        message,
        json!({"job_id": job.job_id, "dataset": job.spec["input"]["dataset"], "provider": details}),
    )
}

/// Persist intent, create the private dataset and verify it at its exact version.
pub(crate) fn create(state: &Path, job: &Job, owner: &str, images: &[Prepared]) -> Result<Value> {
    let input = &job.spec["input"];
    let (account, slug) = dataset(input)?;
    if account != owner {
        return Err("Input dataset owner differs from the job owner".into());
    }
    let dir = job.dir(state);
    let staging = dir.join("input");
    fs::create_dir(&staging)?;
    for (index, image) in images.iter().enumerate() {
        fs::write(staging.join(frame_file(index)), &image.png)?;
    }
    fs::write(staging.join(MANIFEST_FILE), manifest_bytes(input)?)?;
    let title = format!("FoxVid input {}", &slug[slug.len() - 8..]);
    fs::write(
        staging.join("dataset-metadata.json"),
        serde_json::to_vec_pretty(&json!({
            "id": input["dataset"], "title": title,
            "licenses": [{"name": "unknown"}],
            "description": "Temporary private FoxVid job input. Delete after retrieval.",
        }))?,
    )?;
    write_synced(
        &dir.join("dataset-intent"),
        input["dataset"].as_str().unwrap_or_default(),
    )?;
    let output = kaggle(&["datasets", "create", "-p", path_str(&staging)?, "-q"]).map_err(|e| {
        match provider_error(e, "create_input_dataset").downcast::<JobError>() {
            Ok(known) => known as Box<dyn std::error::Error>,
            Err(other) => error(
                job,
                "dataset_creation_unconfirmed",
                format!("Dataset creation could not be confirmed ({other}). Run cleanup to reconcile it."),
                Value::Null,
            ),
        }
    })?;
    if output.contains("already in use") {
        write_synced(&dir.join("dataset-quarantine"), &output)?;
        return Err(error(
            job,
            "dataset_collision",
            "The generated dataset slug already exists. FoxVid never reuses it.",
            json!({"output": output}),
        ));
    }
    let acknowledged = output.contains("Your private Dataset is being created");
    let reference = input["dataset"].as_str().unwrap_or_default();
    let address = output.split_whitespace().last().unwrap_or_default();
    if acknowledged
        && !address
            .trim_end_matches('/')
            .ends_with(&format!("/{reference}"))
    {
        write_synced(&dir.join("dataset-quarantine"), &output)?;
        return Err(error(
            job,
            "dataset_identity_mismatch",
            "Kaggle acknowledged a dataset at an unexpected address. Inspect your Kaggle datasets manually.",
            json!({"output": output}),
        ));
    }
    if !acknowledged {
        return Err(error(
            job,
            "dataset_create_failed",
            "Kaggle did not acknowledge a private dataset",
            json!({"output": output}),
        ));
    }
    let started = Instant::now();
    let mut denied = 0;
    loop {
        let remote = match inspect(state, job, owner) {
            Ok(remote) => remote,
            // Follow-up reads can lag a fresh ready status, and a fresh dataset that the
            // owner inventory already lists can briefly answer 403. Retry within the bound.
            Err(e)
                if started.elapsed() < READY_TIMEOUT
                    && e.downcast_ref::<JobError>().is_some_and(|e| {
                        e.code == "dataset_unverified"
                            || (e.code == "dataset_status_denied" && {
                                denied += 1;
                                denied <= DENIED_RETRIES
                            })
                    }) =>
            {
                thread::sleep(POLL);
                continue;
            }
            Err(e) => return Err(e),
        };
        match remote {
            Remote::Verified(receipt) => {
                write_synced(&dir.join("dataset.json"), &receipt.to_string())?;
                if receipt["private"] != true {
                    return Err(error(
                        job,
                        "dataset_not_private",
                        "The input dataset is not private and was not attached. Delete it now with foxvid cleanup JOB --discard-input --confirm.",
                        Value::Null,
                    ));
                }
                return Ok(receipt);
            }
            Remote::Pending(status) if started.elapsed() < READY_TIMEOUT => {
                let _ = status;
                thread::sleep(POLL);
            }
            Remote::Pending(status) => {
                return Err(error(
                    job,
                    "dataset_not_ready",
                    "The input dataset did not become ready in time. It is preserved. Run cleanup later.",
                    json!({"status": status}),
                ));
            }
            // Fresh datasets can be briefly invisible. Keep polling within the bound.
            Remote::Absent(_) if started.elapsed() < READY_TIMEOUT => thread::sleep(POLL),
            Remote::Absent(_) => {
                return Err(error(
                    job,
                    "dataset_creation_unconfirmed",
                    "Kaggle acknowledged creation but the dataset is not visible. Run cleanup later.",
                    Value::Null,
                ));
            }
        }
    }
}

pub(crate) enum Remote {
    Verified(Value),
    Pending(String),
    /// Evidence: a provider 404 or a provider-reported deleted state.
    Absent(&'static str),
}

fn read(args: &[&str], operation: &str) -> Result<Option<String>> {
    match kaggle(args) {
        Ok(output) => Ok(Some(output)),
        Err(e) if http_status(e.as_ref()) == Some(404) && !needs_login(e.as_ref()) => Ok(None),
        Err(e) => Err(provider_error(e, operation)),
    }
}

/// Read a dataset's status. Absence needs a 404, or a denied read together
/// with a complete authenticated owner inventory that lacks the exact reference.
/// Kaggle answers 403 for private slugs that do not exist.
fn status_or_absence(
    owner: &str,
    args: &[&str],
    operation: &str,
) -> Result<std::result::Result<String, &'static str>> {
    match kaggle(args) {
        Ok(output) => Ok(Ok(output)),
        Err(e) if needs_login(e.as_ref()) => Err(provider_error(e, operation)),
        Err(e) => match http_status(e.as_ref()) {
            Some(404) => Ok(Err("provider_404")),
            Some(403) if !owner_lists(owner, args[2])? => {
                Ok(Err("denied_read_and_owner_inventory_absent"))
            }
            // Listed by the owner yet unreadable: seen right after creation (FV-014). The
            // dataset is present, so this is never absence; callers decide whether to wait.
            Some(403) => Err(JobError::boxed(
                "dataset_status_denied",
                "Kaggle denied the dataset status read although the dataset is listed in your inventory. It is preserved. Retry later.",
                json!({"operation": operation, "http_status": 403, "reference": args[2]}),
            )),
            _ => Err(provider_error(e, operation)),
        },
    }
}

// Same pagination contract as the notebook inventory. Anything malformed is inconclusive.
fn owner_lists(owner: &str, reference: &str) -> Result<bool> {
    let incomplete = || {
        JobError::boxed(
            "dataset_listing_incomplete",
            "Kaggle's dataset inventory could not be fully read. Inspect Your Work before retrying.",
            json!({"owner": owner}),
        )
    };
    let mut cursor = None::<String>;
    let mut seen = std::collections::HashSet::new();
    loop {
        let mut args = vec![
            "datasets",
            "list",
            "--mine",
            "--page-size",
            "100",
            "--format",
            "json(ref)",
        ];
        if let Some(token) = &cursor {
            args.extend(["--page-token", token]);
        }
        let output = kaggle(&args).map_err(|e| provider_error(e, "list_owned_datasets"))?;
        let (token, body) = match output.strip_prefix("Next Page Token = ") {
            Some(rest) => {
                let (token, body) = rest.split_once('\n').ok_or_else(&incomplete)?;
                let token = token.trim().to_owned();
                if token.is_empty() || !seen.insert(token.clone()) || seen.len() > 1000 {
                    return Err(incomplete());
                }
                (Some(token), body.trim())
            }
            None => (None, output.as_str()),
        };
        let rows: Vec<Value> = if body == "No datasets found" {
            Vec::new()
        } else {
            serde_json::from_str(body).map_err(|_| incomplete())?
        };
        for row in rows {
            let listed = row["ref"].as_str().ok_or_else(&incomplete)?;
            if !listed.starts_with(&format!("{owner}/")) {
                return Err(incomplete());
            }
            if listed == reference {
                return Ok(true);
            }
        }
        cursor = token;
        if cursor.is_none() {
            return Ok(false);
        }
    }
}

/// Read the dataset and verify owner, privacy, exact version, inventory and
/// hashes. A 404 is absence. Any denied read is an error, never absence.
pub(crate) fn inspect(state: &Path, job: &Job, owner: &str) -> Result<Remote> {
    let input = &job.spec["input"];
    let reference = input["dataset"].as_str().ok_or("Input dataset missing")?;
    let (_, slug) = dataset(input)?;
    let status = match status_or_absence(
        owner,
        &[
            "datasets",
            "status",
            reference,
            "--format",
            "json(status,current_version_number)",
        ],
        "read_input_dataset_status",
    )? {
        Ok(status) => status,
        Err(evidence) => return Ok(Remote::Absent(evidence)),
    };
    let status: Value =
        serde_json::from_str(status.lines().last().unwrap_or_default()).map_err(|_| {
            error(
                job,
                "dataset_unverified",
                "Unrecognized dataset status response",
                json!({"output": status}),
            )
        })?;
    let state_name = status["status"].as_str().unwrap_or_default().to_owned();
    if state_name == "deleted" {
        return Ok(Remote::Absent("provider_status_deleted"));
    }
    if state_name != "ready" {
        if state_name == "failed" {
            return Err(error(
                job,
                "dataset_unverified",
                "Kaggle reports the input dataset as unusable",
                status,
            ));
        }
        return Ok(Remote::Pending(state_name));
    }
    if status["current_version_number"].as_u64() != Some(VERSION) {
        return Err(error(
            job,
            "dataset_version_mismatch",
            "The input dataset is not at its single bound version. It is preserved for inspection.",
            status,
        ));
    }
    let scratch = Scratch::new(state, owner)?;
    let unverified = || {
        error(
            job,
            "dataset_unverified",
            "Kaggle reported the dataset ready but a follow-up read returned 404. It is treated as present.",
            Value::Null,
        )
    };
    read(
        &[
            "datasets",
            "metadata",
            reference,
            "-p",
            path_str(&scratch.0)?,
        ],
        "read_input_dataset_metadata",
    )?
    .ok_or_else(unverified)?;
    let metadata: Value =
        serde_json::from_slice(&fs::read(scratch.0.join("dataset-metadata.json"))?)?;
    let info = metadata.get("info").unwrap_or(&metadata);
    let id = info["datasetId"].as_u64().filter(|id| *id > 0);
    if info["ownerUser"] != owner || info["datasetSlug"] != slug || id.is_none() {
        return Err(error(
            job,
            "dataset_ownership_unverified",
            "The dataset identity differs from this job",
            Value::Null,
        ));
    }
    let download = scratch.0.join("download");
    fs::create_dir(&download)?;
    let exact = format!("{reference}/{VERSION}");
    read(
        &[
            "datasets",
            "download",
            &exact,
            "-p",
            path_str(&download)?,
            "--unzip",
            "--force",
            "-q",
        ],
        "download_input_dataset",
    )?
    .ok_or_else(unverified)?;
    let expected = expected_files(input)?;
    let mut found = BTreeMap::new();
    for entry in fs::read_dir(&download)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            return Err(error(
                job,
                "dataset_inventory_mismatch",
                "Unexpected entry in the input dataset",
                Value::Null,
            ));
        }
        let bytes = fs::read(entry.path())?;
        found.insert(
            entry.file_name().to_string_lossy().into_owned(),
            (bytes.len() as u64, sha256_hex(&bytes)),
        );
    }
    if found != expected {
        let mismatch = if found.keys().eq(expected.keys()) {
            "dataset_hash_mismatch"
        } else {
            "dataset_inventory_mismatch"
        };
        return Err(error(
            job,
            mismatch,
            "The input dataset differs from what this job uploaded. It is preserved.",
            Value::Null,
        ));
    }
    Ok(Remote::Verified(json!({
        "dataset": reference, "dataset_id": id, "version": VERSION, "private": info["isPrivate"] == true,
        "owner": owner, "files": input["files"], "verified_at_ms": SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64,
    })))
}

pub(crate) fn receipt(state: &Path, job: &Job) -> Result<Option<Value>> {
    match fs::read(job.dir(state).join("dataset.json")) {
        Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Check a retrieved smoke report or render manifest against the job's input binding.
pub(crate) fn check_report(job: &Job, report: &Value) -> Result<()> {
    let input = &job.spec["input"];
    let verified = &report["input"];
    let files = |value: &Value| -> Option<Vec<(String, String)>> {
        value
            .as_array()?
            .iter()
            .map(|f| {
                Some((
                    f["name"].as_str()?.to_owned(),
                    f["sha256"].as_str()?.to_owned(),
                ))
            })
            .collect()
    };
    if verified["verified"] != true
        || verified["nonce"] != input["nonce"]
        || files(&verified["files"]).is_none()
        || files(&verified["files"]) != files(&input["files"])
    {
        return Err(error(
            job,
            "input_unverified",
            "The worker did not verify the mounted input bytes",
            Value::Null,
        ));
    }
    Ok(())
}

pub(crate) fn record_verified(state: &Path, job: &Job) -> Result<()> {
    write_synced(
        &job.dir(state).join("input-verified"),
        "worker_verified_mounted_sha256",
    )
}

/// Remove the local staging copy after verified remote deletion. The receipt and
/// hashes stay with the job. The caller's original file is never touched.
fn remove_staging(state: &Path, job: &Job) -> Result<()> {
    let staging = job.dir(state).join("input");
    let listed = expected_files(&job.spec["input"])?;
    let names = listed
        .keys()
        .map(String::as_str)
        .chain([MANIFEST_FILE, "dataset-metadata.json"]);
    for name in names {
        if name.contains(['/', '\\']) || name.starts_with('.') {
            return Err("Invalid input file name in the job binding".into());
        }
        match fs::remove_file(staging.join(name)) {
            Err(e) if e.kind() != ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
    }
    match fs::remove_dir(&staging) {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

const CREATION_GRACE: Duration = Duration::from_secs(600);

fn recent_intent(dir: &Path) -> Result<bool> {
    match fs::metadata(dir.join("dataset-intent")) {
        Ok(meta) => Ok(meta
            .modified()?
            .elapsed()
            .map_or(true, |age| age < CREATION_GRACE)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

/// Resolution decided by the caller: why the job no longer needs its input.
pub(crate) fn cleanup(
    state: &Path,
    job: &Job,
    owner: &str,
    resolution: &str,
    confirm: bool,
) -> Result<Value> {
    let dir = job.dir(state);
    let reference = &job.spec["input"]["dataset"];
    let base = json!({"job_id": job.job_id, "dataset": reference, "resolution": resolution});
    let with = |mut value: Value, extra: Value| {
        for (k, v) in extra.as_object().into_iter().flatten() {
            value[k] = v.clone();
        }
        value
    };
    if let Ok(evidence) = fs::read_to_string(dir.join("dataset-deleted")) {
        return Ok(with(
            base,
            json!({"status": "already_deleted", "evidence": evidence}),
        ));
    }
    if let Ok(output) = fs::read_to_string(dir.join("dataset-quarantine")) {
        return Err(error(
            job,
            "dataset_quarantined",
            "Creation returned a collision or an unexpected address. FoxVid will not touch a dataset it cannot attribute. Inspect Kaggle manually.",
            json!({"output": output}),
        ));
    }
    let recorded = receipt(state, job)?;
    let remote = inspect(state, job, owner)?;
    match (&remote, &recorded) {
        (Remote::Absent(evidence), None) if recent_intent(&dir)? => {
            return Err(error(
                job,
                "dataset_creation_pending",
                "Creation was requested recently and the dataset may still appear. Rerun cleanup in ten minutes.",
                json!({"evidence": evidence}),
            ));
        }
        (Remote::Absent(evidence), _) => {
            if confirm {
                write_synced(&dir.join("dataset-deleted"), evidence)?;
                remove_staging(state, job)?;
            }
            return Ok(with(
                base,
                json!({"status": if confirm {"already_absent"} else {"dry_run"},
                "action": "record_absent_input_dataset", "evidence": evidence}),
            ));
        }
        (Remote::Pending(status), _) => {
            return Err(error(
                job,
                "dataset_not_ready",
                "The input dataset is still processing. It is preserved.",
                json!({"status": status}),
            ));
        }
        (Remote::Verified(current), Some(previous))
            if current["dataset_id"] != previous["dataset_id"] =>
        {
            return Err(error(
                job,
                "dataset_ownership_unverified",
                "The dataset ID differs from the recorded receipt",
                Value::Null,
            ));
        }
        (Remote::Verified(current), None) if confirm => {
            // Interrupted creation recovered by the job's random nonce and hashes.
            write_synced(&dir.join("dataset.json"), &current.to_string())?;
        }
        _ => {}
    }
    if !confirm {
        return Ok(with(
            base,
            json!({"status": "dry_run", "action": "delete_private_input_dataset"}),
        ));
    }
    let name = reference.as_str().ok_or("Input dataset missing")?;
    let output = kaggle(&["datasets", "delete", name, "--yes"])
        .map_err(|e| provider_error(e, "delete_input_dataset"))?;
    if !output.contains("deleted successfully") {
        return Err(error(
            job,
            "dataset_delete_unconfirmed",
            "Kaggle did not acknowledge deletion",
            json!({"output": output}),
        ));
    }
    let evidence = match status_or_absence(
        owner,
        &["datasets", "status", name],
        "verify_input_dataset_deleted",
    ) {
        Ok(Err("provider_404")) => Some("provider_delete_then_404"),
        Ok(Err(_)) => Some("provider_delete_then_denied_read_and_owner_inventory_absent"),
        Ok(Ok(status)) if status.trim() == "deleted" => Some("provider_delete_then_status_deleted"),
        _ => None,
    };
    match evidence {
        Some(evidence) => {
            write_synced(&dir.join("dataset-deleted"), evidence)?;
            remove_staging(state, job)?;
            Ok(with(
                base,
                json!({"status": "deleted", "evidence": evidence}),
            ))
        }
        None => Ok(with(
            base,
            json!({"status": "deletion_unverified",
            "next": "Kaggle acknowledged deletion but a follow-up read did not return 404. Rerun cleanup later."}),
        )),
    }
}
