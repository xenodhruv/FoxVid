use crate::{Result, WORKER, kaggle, slug};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs::{self, File, OpenOptions},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub(crate) const NOTEBOOK: &str = "foxvid";
const PREVIOUS_NOTEBOOK: &str = "foxvid-video";
const MARKER: &str = "# FoxVid managed job: ";

#[derive(Debug)]
pub(crate) struct JobError {
    pub(crate) code: &'static str,
    pub(crate) details: Value,
    message: String,
}

impl std::fmt::Display for JobError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for JobError {}

#[derive(Deserialize)]
pub(crate) struct Job {
    pub(crate) kernel: String,
    pub(crate) job_id: String,
    pub(crate) kind: String,
    spec: Value,
}

impl Job {
    pub(crate) fn legacy(&self) -> bool {
        self.kernel.ends_with(&format!("/{}", self.job_id))
    }

    fn owner(&self) -> &str {
        self.kernel.split_once('/').expect("validated kernel").0
    }

    fn dir(&self, state: &Path) -> PathBuf {
        state.join(&self.job_id)
    }

    fn error(
        &self,
        code: &'static str,
        message: impl Into<String>,
        details: Value,
    ) -> Box<dyn std::error::Error> {
        Box::new(JobError {
            code,
            message: message.into(),
            details: json!({
                "job_id": self.job_id, "kernel": self.kernel, "provider": details,
            }),
        })
    }

    fn artifact(&self) -> (&str, &str) {
        match self.kind.as_str() {
            "smoke" => ("smoke.json", r"^smoke\.json$"),
            "preflight" => ("preflight.json", r"^preflight\.json$"),
            _ => ("video.mp4", r"^(video\.mp4|manifest\.json)$"),
        }
    }
}

pub(crate) fn read_job(state: &Path, id: &str) -> Result<Job> {
    if !slug(id) {
        return Err("Invalid local job ID".into());
    }
    let path = state.join(id).join("job.json");
    let bytes = fs::read(&path)
        .map_err(|error| format!("Cannot read job {id} at {} ({error})", path.display()))?;
    let job: Job = serde_json::from_slice(&bytes)?;
    let (owner, name) = job
        .kernel
        .split_once('/')
        .ok_or("Invalid kernel reference")?;
    let legacy = name == id
        && name.strip_prefix("foxvid-video-").is_some_and(|suffix| {
            suffix.split_once('-').is_some_and(|(millis, pid)| {
                millis.parse::<u128>().is_ok() && pid.parse::<u32>().is_ok()
            })
        });
    if job.job_id != id
        || !slug(owner)
        || (name != NOTEBOOK && name != PREVIOUS_NOTEBOOK && !legacy)
    {
        return Err("Invalid local job manifest".into());
    }
    Ok(job)
}

fn jobs(state: &Path) -> Result<Vec<Job>> {
    let mut jobs = Vec::new();
    for entry in fs::read_dir(state)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() || !entry.path().join("job.json").is_file() {
            continue;
        }
        let name = entry.file_name();
        jobs.push(read_job(
            state,
            name.to_str().ok_or("Invalid job directory name")?,
        )?);
    }
    Ok(jobs)
}

fn owner_lock(state: &Path, owner: &str) -> Result<File> {
    fs::create_dir_all(state)?;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(state.join(format!(".{owner}.lock")))?;
    lock.try_lock().map_err(|error| JobError {
        code: "notebook_locked",
        message: format!("Could not acquire the FoxVid notebook lock for {owner} ({error})"),
        details: json!({"owner": owner}),
    })?;
    Ok(lock)
}

// A probe reuses one scratch directory under the owner lock, including after a crash.
struct Scratch(PathBuf);

impl Scratch {
    fn new(state: &Path, owner: &str) -> Result<Self> {
        let dir = state.join(format!(".{owner}.probe"));
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct RemoteNotebook {
    id: u64,
    source: String,
}

fn not_found(error: &dyn std::error::Error) -> bool {
    let message = error.to_string();
    message.contains("404 Client Error")
        || message.contains("404 Not Found")
        || message.lines().any(|line| line.trim() == "404")
}

fn pull(state: &Path, owner: &str, kernel: &str) -> Result<Option<RemoteNotebook>> {
    let scratch = Scratch::new(state, owner)?;
    if let Err(error) = kaggle(&["kernels", "pull", kernel, "-p", path_str(&scratch.0)?, "-m"]) {
        return if not_found(error.as_ref()) {
            Ok(None)
        } else {
            Err(error)
        };
    }
    let metadata: Value =
        serde_json::from_slice(&fs::read(scratch.0.join("kernel-metadata.json"))?)?;
    let slug = kernel.split('/').take(2).collect::<Vec<_>>().join("/");
    if (metadata["id"] != slug && metadata["id"] != kernel) || metadata["is_private"] != true {
        return Err(format!("{kernel} is outside the private FoxVid notebook scope").into());
    }
    let id = metadata["id_no"]
        .as_u64()
        .filter(|id| *id > 0)
        .ok_or("Kaggle did not return the notebook's numeric ID")?;
    let name = metadata["code_file"]
        .as_str()
        .and_then(|name| {
            Path::new(name)
                .file_name()
                .filter(|filename| *filename == name)
        })
        .ok_or("Invalid Kaggle code filename")?;
    let source = fs::read_to_string(scratch.0.join(name))?;
    Ok(Some(RemoteNotebook { id, source }))
}

fn path_str(path: &Path) -> Result<&str> {
    path.to_str()
        .ok_or_else(|| "FoxVid paths must be valid Unicode".into())
}

fn same_source(state: &Path, job: &Job, remote: &RemoteNotebook) -> Result<bool> {
    let local = fs::read_to_string(job.dir(state).join("run.py"))?;
    Ok(local.lines().eq(remote.source.lines()))
}

fn submitted_version(output: &str) -> Option<u32> {
    output.lines().find_map(|line| {
        let (version, _) = line
            .strip_prefix("Kernel version ")?
            .split_once(" successfully pushed.")?;
        version.parse::<u32>().ok().filter(|version| *version > 0)
    })
}

fn read_submission(state: &Path, job: &Job) -> Result<Option<u32>> {
    match fs::read_to_string(job.dir(state).join("submitted")) {
        Ok(output) => submitted_version(&output).map(Some).ok_or_else(|| {
            job.error(
                "submission_unconfirmed",
                "Saved submission lacks a Kaggle version",
                Value::Null,
            )
        }),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn intent(state: &Path, job: &Job) -> Result<Option<u32>> {
    read_intent(&job.dir(state).join("intent"))
}

fn read_intent(path: &Path) -> Result<Option<u32>> {
    match fs::read_to_string(path) {
        Ok(version) => Ok(Some(version.trim().parse()?)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn save_submission(state: &Path, job: &Job, output: &str) -> Result<()> {
    let dir = job.dir(state);
    write_synced(&dir.join("submitted.tmp"), output)?;
    fs::rename(dir.join("submitted.tmp"), dir.join("submitted"))?;
    Ok(())
}

fn write_synced(path: &Path, content: &str) -> Result<()> {
    let mut file = File::create(path)?;
    file.write_all(content.as_bytes())?;
    file.sync_all()?;
    Ok(())
}

// Caller holds the owner lock. Compare code at the predicted version before
// recording a recovered submission. An unqualified status can't prove identity.
fn recover(state: &Path, job: &Job) -> Result<u32> {
    if let Some(version) = read_submission(state, job)? {
        return Ok(version);
    }
    let pending = intent(state, job)?;
    let abandoned = read_intent(&job.dir(state).join("abandoned-intent"))?;
    if let Some(version) = pending.or(abandoned) {
        let reference = format!("{}/{version}", job.kernel);
        if let Some(remote) = pull(state, job.owner(), &reference)?
            && same_source(state, job, &remote)?
        {
            save_submission(
                state,
                job,
                &format!(
                    "Kernel version {version} successfully pushed. Recovered by matching Kaggle source."
                ),
            )?;
            return Ok(version);
        }
    }
    Err(job.error("submission_unconfirmed", format!(
        "Kaggle submission for {} could not be confirmed. Check the notebook before retrying or use cleanup to preview recovery.",
        job.job_id
    ), Value::Null))
}

pub(crate) fn version(state: &Path, job: &Job) -> Result<u32> {
    if let Some(version) = read_submission(state, job)? {
        return Ok(version);
    }
    let _lock = owner_lock(state, job.owner())?;
    recover(state, job)
}

struct RunStatus {
    status: String,
    output: String,
}

impl RunStatus {
    fn terminal(&self) -> bool {
        matches!(
            self.status.as_str(),
            "complete"
                | "error"
                | "failed"
                | "cancelled"
                | "canceled"
                | "cancel_acknowledged"
                | "timeout"
                | "timed_out"
        )
    }
}

fn remote_status(kernel: &str) -> Result<RunStatus> {
    let output = kaggle(&["kernels", "status", kernel])?;
    let prefix = format!("{kernel} has status \"");
    let status = output
        .lines()
        .find_map(|line| {
            let raw = line.strip_prefix(&prefix)?.strip_suffix('"')?;
            Some(raw.rsplit('.').next()?.to_ascii_lowercase())
        })
        .ok_or("Kaggle returned an unrecognized status response")?;
    Ok(RunStatus { status, output })
}

pub(crate) fn status(state: &Path, job: &Job, logs: bool) -> Result<Value> {
    let version = version(state, job)?;
    let reference = format!("{}/{version}", job.kernel);
    let mut result = json!({"job_id": job.job_id, "kernel": job.kernel, "version": version});
    if logs {
        result["logs"] = json!(kaggle(&["kernels", "logs", &reference])?);
    } else {
        let run = remote_status(&reference)?;
        result["status"] = json!(run.status);
        result["provider_output"] = json!(run.output);
    }
    Ok(result)
}

fn ensure_idle(job: &Job, kernel: &str) -> Result<RunStatus> {
    let run = remote_status(kernel)?;
    if !run.terminal() {
        return Err(job.error(
            "notebook_busy",
            format!("{kernel} has a nonterminal Kaggle run ({})", run.status),
            json!({"status": run.status, "reference": kernel}),
        ));
    }
    Ok(run)
}

fn discover(state: &Path, owner: &str, kernel: &str) -> Result<(Option<u64>, u32)> {
    let Some(remote) = pull(state, owner, kernel)? else {
        if pull(state, owner, &format!("{owner}/{PREVIOUS_NOTEBOOK}"))?.is_some() {
            return Err("An earlier foxvid-video notebook still exists. Preserve its needed outputs and resolve it in Kaggle before creating foxvid.".into());
        }
        return Ok((None, 1));
    };
    let id = remote
        .source
        .lines()
        .next()
        .and_then(|line| line.strip_prefix(MARKER))
        .ok_or("The existing foxvid notebook is not managed by this FoxVid state directory")?;
    let job = read_job(state, id)?;
    if job.kernel != kernel || !same_source(state, &job, &remote)? {
        return Err("The existing notebook was changed outside this FoxVid state directory".into());
    }
    let version = recover(state, &job)?;
    ensure_idle(&job, kernel)?;
    let next = version.checked_add(1).ok_or("Kaggle version overflow")?;
    if pull(state, owner, &format!("{kernel}/{next}"))?.is_some() {
        return Err("Kaggle has a newer version than FoxVid recorded. Inspect the notebook before submitting.".into());
    }
    Ok((Some(remote.id), next))
}

pub(crate) fn check_legacy_bundle(state: &Path, job: &Job) -> Result<()> {
    let live =
        pull(state, job.owner(), &job.kernel)?.ok_or("Legacy preflight notebook is missing")?;
    if !same_source(state, job, &live)? || ensure_idle(job, &job.kernel)?.status != "complete" {
        return Err("The legacy preflight notebook no longer matches the prepared run".into());
    }
    let current = read_submission(state, job)?.ok_or("Legacy preflight was never submitted")?;
    let unexpected = format!(
        "{}/{}",
        job.kernel,
        current.checked_add(1).ok_or("Kaggle version overflow")?
    );
    if pull(state, job.owner(), &unexpected)?.is_some() {
        return Err("Legacy preflight has a newer version. Use a private saved bundle.".into());
    }
    Ok(())
}

pub(crate) fn submit(
    state: &Path,
    owner: Option<String>,
    mut spec: Value,
    dry_run: bool,
) -> Result<Value> {
    let owner = owner
        .filter(|value| slug(value))
        .ok_or("Set --owner or FOXVID_OWNER to your Kaggle username")?;
    let millis = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let job_id = format!("job-{millis}-{}", std::process::id());
    let kernel = format!("{owner}/{NOTEBOOK}");
    spec["job_id"] = json!(job_id);
    let kind = spec["kind"].as_str().ok_or("Job kind missing")?;
    let attachments = |key: &str| spec[key].as_str().into_iter().collect::<Vec<_>>();
    let mut metadata = json!({
        "id": kernel, "title": NOTEBOOK, "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": true,
        "enable_gpu": spec["device"] == "gpu", "enable_tpu": spec["device"] == "tpu",
        "enable_internet": kind == "preflight" || spec["device"] == "tpu"
            || (kind == "generate" && spec["distribution"] != "private"),
        "model_sources": attachments("weights"),
        "kernel_sources": attachments("prepared_kernel"),
        "dataset_sources": attachments("prepared_dataset"),
    });
    if dry_run {
        return Ok(
            json!({"job_id": job_id, "kernel": kernel, "status": "prepared", "metadata": metadata}),
        );
    }

    let _lock = owner_lock(state, &owner)?;
    for previous in jobs(state)?
        .into_iter()
        .filter(|job| job.owner() == owner && !job.legacy())
    {
        if intent(state, &previous)?.is_some() && read_submission(state, &previous)?.is_none() {
            recover(state, &previous)?;
        }
    }
    let (notebook_id, expected_version) = discover(state, &owner, &kernel)?;
    if let Some(id) = notebook_id {
        metadata["id_no"] = json!(id);
    }
    if let Some(prepared) = spec["prepared_job_id"].as_str() {
        let prepared = read_job(state, prepared)?;
        if prepared.owner() != owner {
            return Err("Prepared bundles must belong to the rendering account".into());
        }
        if let Some(dataset) = spec["prepared_dataset"].as_str() {
            verify_dataset_report(state, &owner, dataset, &prepared)?;
        } else if spec["prepared_kernel"].is_string() {
            check_legacy_bundle(state, &prepared)?;
        } else {
            let version =
                read_submission(state, &prepared)?.ok_or("Preflight submission is unconfirmed")?;
            if remote_status(&format!("{}/{version}", prepared.kernel))?.status != "complete" {
                return Err("The prepared CPU run is no longer marked complete".into());
            }
        }
    }
    let job = Job {
        kernel,
        job_id,
        kind: kind.into(),
        spec,
    };
    let dir = job.dir(state);
    fs::create_dir(&dir)?;
    fs::write(
        dir.join("kernel-metadata.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    let literal = serde_json::to_string(&serde_json::to_string(&job.spec)?)?;
    write_synced(
        &dir.join("run.py"),
        &format!(
            "{MARKER}{}\nJOB_SPEC_JSON = {literal}\n\n{WORKER}",
            job.job_id
        ),
    )?;
    write_synced(
        &dir.join("job.json"),
        &json!({"job_id": job.job_id, "kernel": job.kernel, "kind": job.kind, "spec": job.spec})
            .to_string(),
    )?;
    write_synced(&dir.join("intent"), &expected_version.to_string())?;

    let timeout = match job.kind.as_str() {
        "smoke" => "120",
        "preflight" => "3600",
        _ if job.spec["device"] == "gpu" => "600",
        _ => "1800",
    };
    let mut args = vec![
        "kernels",
        "push",
        "-p",
        path_str(&dir)?,
        "--timeout",
        timeout,
    ];
    if let Some(accelerator) = job.spec["accelerator"].as_str() {
        args.extend(["--accelerator", accelerator]);
    }
    let response = kaggle(&args).map_err(|error|
        job.error("submission_unconfirmed", format!("Kaggle push could not be confirmed ({error}). Check this job's status before retrying."), Value::Null))?;
    let version = submitted_version(&response).ok_or_else(|| {
        job.error(
            "submission_unconfirmed",
            "Kaggle did not acknowledge a version. Check this job's status before retrying.",
            json!({"output": response}),
        )
    })?;
    save_submission(state, &job, &response)?;
    Ok(
        json!({"job_id": job.job_id, "kernel": job.kernel, "version": version, "status": "submitted", "provider_output": response}),
    )
}

fn verify_dataset_report(state: &Path, owner: &str, dataset: &str, prepared: &Job) -> Result<()> {
    let scratch = Scratch::new(state, owner)?;
    kaggle(&[
        "datasets",
        "download",
        dataset,
        "-f",
        "preflight.json",
        "-p",
        path_str(&scratch.0)?,
        "--unzip",
    ])?;
    let read_report =
        |path: &Path| -> Result<Value> { Ok(serde_json::from_slice(&fs::read(path)?)?) };
    let remote = read_report(&scratch.0.join("preflight.json"))?;
    let local = read_report(&prepared.dir(state).join("artifacts").join("preflight.json"))?;
    if remote != local || remote["job_id"] != prepared.job_id {
        return Err("The attached dataset does not match the fetched preflight report".into());
    }
    Ok(())
}

pub(crate) fn fetch(
    state: &Path,
    job: &Job,
    output: Option<PathBuf>,
    wait: Option<Duration>,
) -> Result<Value> {
    let version = version(state, job)?;
    let reference = format!("{}/{version}", job.kernel);
    let started = Instant::now();
    loop {
        let run = remote_status(&reference)?;
        if run.status == "complete" {
            break;
        }
        let details = json!({"status": run.status, "version": version, "output": run.output});
        if run.terminal() {
            return Err(job.error(
                "job_failed",
                format!(
                    "Kaggle ended this job with status {}. Check logs.",
                    run.status
                ),
                details,
            ));
        }
        match wait.and_then(|limit| limit.checked_sub(started.elapsed())) {
            Some(remaining) if !remaining.is_zero() => {
                thread::sleep(remaining.min(Duration::from_secs(5)))
            }
            _ => {
                return Err(job.error(
                    "artifacts_not_ready",
                    format!(
                        "Artifacts are not ready. Kaggle status is {}. Fetch again or use --wait.",
                        run.status
                    ),
                    details,
                ));
            }
        }
    }
    let (expected, pattern) = job.artifact();
    let _lock = owner_lock(state, job.owner())?;
    let dir = job.dir(state).join("artifacts");
    let scratch = Scratch::new(state, job.owner())?;
    fs::create_dir_all(&dir)?;
    kaggle(&[
        "kernels",
        "output",
        &reference,
        "-p",
        path_str(&scratch.0)?,
        "--force",
        "--file-pattern",
        pattern,
    ])?;
    let required = if job.kind == "generate" {
        &[expected, "manifest.json"][..]
    } else {
        &[expected][..]
    };
    for name in required {
        require_artifact(job, &scratch.0.join(name), version)?;
    }
    for name in required {
        fs::rename(scratch.0.join(name), dir.join(name))?;
    }
    let artifact = dir.join(expected);
    let result = match output {
        Some(destination) if destination != artifact => {
            let mut input = File::open(&artifact)?;
            let mut target = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&destination)?;
            if let Err(error) = std::io::copy(&mut input, &mut target) {
                drop(target);
                let _ = fs::remove_file(&destination);
                return Err(error.into());
            }
            destination
        }
        _ => artifact,
    };
    Ok(
        json!({"job_id": job.job_id, "kernel": job.kernel, "version": version, "output": result, "artifacts_directory": dir}),
    )
}

fn require_artifact(job: &Job, path: &Path, version: u32) -> Result<()> {
    if !usable_file(path)? {
        return Err(job.error(
            "artifact_missing",
            format!(
                "Kaggle reports completion but did not return a usable {}. Check logs.",
                path.file_name().unwrap_or_default().to_string_lossy()
            ),
            json!({"version": version}),
        ));
    }
    Ok(())
}

fn usable_file(path: &Path) -> Result<bool> {
    match fs::metadata(path) {
        Ok(file) => Ok(file.is_file() && file.len() > 0),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn cleanup(
    state: &Path,
    job: &Job,
    confirm: bool,
    discard_bundle: bool,
) -> Result<Value> {
    let _lock = owner_lock(state, job.owner())?;
    let dir = job.dir(state);
    let version = if let Some(version) = read_submission(state, job)? {
        version
    } else if let Some(expected) = intent(state, job)? {
        let reference = format!("{}/{expected}", job.kernel);
        if pull(state, job.owner(), &reference)?.is_some() {
            let version = recover(state, job)?;
            return Ok(
                json!({"job_id": job.job_id, "status": "submission_recovered", "version": version}),
            );
        }
        if pull(state, job.owner(), &job.kernel)?.is_some() {
            ensure_idle(job, &job.kernel)?;
        }
        if confirm {
            // Keep any audit data. Only the unresolved submission guard is retired.
            fs::rename(dir.join("intent"), dir.join("abandoned-intent"))?;
        }
        return Ok(json!({
            "job_id": job.job_id, "kernel": job.kernel,
            "status": if confirm { "intent_abandoned" } else { "dry_run" },
            "action": "abandon_unconfirmed_intent", "expected_version": expected,
            "requires": "Confirm only after checking that the interrupted submission has stopped and did not create a run.",
        }));
    } else {
        if dir.join("abandoned-intent").is_file() {
            return Ok(json!({"job_id": job.job_id, "status": "intent_abandoned"}));
        }
        if confirm {
            fs::remove_dir_all(&dir)?;
        }
        return Ok(
            json!({"job_id": job.job_id, "status": if confirm { "cleaned" } else { "dry_run" },
            "action": "remove_unsubmitted_local_files"}),
        );
    };

    if !job.legacy() {
        return Err(job.error("notebook_retained", "Kaggle deletes whole notebooks. The reusable notebook and all its versions are retained.", Value::Null));
    }
    let Some(remote) = pull(state, job.owner(), &job.kernel)? else {
        return Ok(json!({"job_id": job.job_id, "kernel": job.kernel, "status": "already_absent"}));
    };
    let next = version.checked_add(1).ok_or("Kaggle version overflow")?;
    if !same_source(state, job, &remote)?
        || pull(state, job.owner(), &format!("{}/{next}", job.kernel))?.is_some()
    {
        return Err(job.error(
            "notebook_ownership_unverified",
            "The legacy notebook differs from the one FoxVid submitted",
            Value::Null,
        ));
    }
    let run = ensure_idle(job, &job.kernel)?;
    if job.kind == "preflight" {
        if !discard_bundle {
            return Err(job.error("bundle_retained", "Legacy preflight may contain reusable weights and wheels. Confirm it is no longer needed with --discard-bundle.", Value::Null));
        }
        for other in jobs(state)?
            .iter()
            .filter(|other| other.spec["prepared_kernel"] == job.kernel)
        {
            if read_submission(state, other)?.is_some() || intent(state, other)?.is_some() {
                let version = recover(state, other)?;
                ensure_idle(other, &format!("{}/{version}", other.kernel))?;
            }
        }
    }
    let artifacts = dir.join("artifacts");
    let saved = usable_file(&artifacts.join(job.artifact().0))?
        && (job.kind != "generate" || usable_file(&artifacts.join("manifest.json"))?);
    if run.status == "complete" && !saved {
        return Err(job.error(
            "artifacts_not_saved",
            "Fetch the completed result before deleting the legacy notebook",
            Value::Null,
        ));
    }
    if confirm {
        let output = kaggle(&["kernels", "delete", &job.kernel, "--yes"])?;
        if !output.contains("deleted successfully") {
            return Err(job.error(
                "cleanup_unconfirmed",
                "Kaggle did not acknowledge notebook deletion",
                json!({"output": output}),
            ));
        }
    }
    Ok(
        json!({"job_id": job.job_id, "kernel": job.kernel, "version": version,
        "status": if confirm { "deleted" } else { "dry_run" }, "action": "delete_legacy_notebook"}),
    )
}
