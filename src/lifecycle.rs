use crate::{Result, WORKER, image::Prepared, input, kaggle, slug};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashSet,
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

impl JobError {
    pub(crate) fn boxed(
        code: &'static str,
        message: impl Into<String>,
        details: Value,
    ) -> Box<dyn std::error::Error> {
        Box::new(Self {
            code,
            message: message.into(),
            details,
        })
    }
}

#[derive(Deserialize)]
pub(crate) struct Job {
    pub(crate) kernel: String,
    pub(crate) job_id: String,
    pub(crate) kind: String,
    pub(crate) spec: Value,
}

impl Job {
    pub(crate) fn legacy(&self) -> bool {
        self.kernel.ends_with(&format!("/{}", self.job_id))
    }

    /// A multi-clip generation job: outputs clip-NN.mp4 and a manifest with per-clip status.
    pub(crate) fn batch(&self) -> bool {
        self.kind == "generate" && self.spec["batch"] == true
    }

    fn owner(&self) -> &str {
        self.kernel.split_once('/').expect("validated kernel").0
    }

    pub(crate) fn dir(&self, state: &Path) -> PathBuf {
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
            "tpu_probe" | "tpu_diagnostic" => ("probe.json", r"^probe\.json$"),
            _ if self.batch() => ("manifest.json", r"^(clip-\d{2}\.mp4|manifest\.json)$"),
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

// Never claim a pre-existing directory, even after an interrupted operation.
pub(crate) struct Scratch(pub(crate) PathBuf);

impl Scratch {
    pub(crate) fn new(state: &Path, owner: &str) -> Result<Self> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = state.join(format!(".{owner}.{}.{nonce}.probe", std::process::id()));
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

fn diagnostic_cell(notebook: &str) -> Result<String> {
    let document: Value = serde_json::from_str(notebook)?;
    let cells = document["cells"]
        .as_array()
        .ok_or("Missing notebook cells")?;
    if cells.len() != 1 || cells[0]["cell_type"] != "code" {
        return Err("Expected one diagnostic code cell".into());
    }
    match &cells[0]["source"] {
        Value::String(source) => Ok(source.clone()),
        Value::Array(lines) => lines
            .iter()
            .map(|line| line.as_str().ok_or("Invalid cell source".into()))
            .collect(),
        _ => Err("Invalid cell source".into()),
    }
}

pub(crate) fn http_status(error: &dyn std::error::Error) -> Option<u16> {
    let message = error.to_string();
    for (status, reason) in [
        (401, "Unauthorized"),
        (403, "Forbidden"),
        (404, "Not Found"),
    ] {
        if message.contains(&format!("{status} Client Error"))
            || message.contains(&format!("{status} {reason}"))
            || message
                .lines()
                .any(|line| line.trim() == status.to_string())
        {
            return Some(status);
        }
    }
    if message.contains("Permission 'kernels.get' was denied") {
        return Some(403);
    }
    None
}

pub(crate) fn needs_login(error: &dyn std::error::Error) -> bool {
    let message = error.to_string();
    message.contains("Authentication required to call the Kaggle API")
        || message.contains("Invalid credentials!")
}

pub(crate) fn provider_error(
    error: Box<dyn std::error::Error>,
    operation: &str,
) -> Box<dyn std::error::Error> {
    let status = http_status(error.as_ref());
    if status == Some(401) || needs_login(error.as_ref()) {
        return JobError::boxed(
            "kaggle_authentication_required",
            "Kaggle authentication failed. Run `uvx --with six kaggle auth login --force` and reconcile pending submissions before retrying.",
            json!({"operation": operation, "http_status": status}),
        );
    }
    match status {
        Some(403) => JobError::boxed(
            "kaggle_access_denied",
            "Kaggle denied this operation. Check the signed-in account and its permissions.",
            json!({"operation": operation, "http_status": 403}),
        ),
        _ => error,
    }
}

enum NotebookRead {
    Found(RemoteNotebook),
    Unavailable(u16),
}

fn pull(state: &Path, owner: &str, kernel: &str) -> Result<NotebookRead> {
    let scratch = Scratch::new(state, owner)?;
    if let Err(error) = kaggle(&["kernels", "pull", kernel, "-p", path_str(&scratch.0)?, "-m"]) {
        return match http_status(error.as_ref()) {
            Some(status @ (403 | 404)) if !needs_login(error.as_ref()) => {
                Ok(NotebookRead::Unavailable(status))
            }
            _ => Err(provider_error(error, "pull_notebook")),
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
    let source = if metadata["kernel_type"] == "notebook" {
        diagnostic_cell(&source)?
    } else {
        source
    };
    Ok(NotebookRead::Found(RemoteNotebook { id, source }))
}

fn pull_version(state: &Path, owner: &str, reference: &str) -> Result<Option<RemoteNotebook>> {
    match pull(state, owner, reference)? {
        NotebookRead::Found(remote) => Ok(Some(remote)),
        NotebookRead::Unavailable(404) => Ok(None),
        NotebookRead::Unavailable(status) => Err(JobError::boxed(
            "notebook_version_unverified",
            "Kaggle denied the exact version lookup. Check the version in Kaggle before retrying or cleaning up.",
            json!({"reference": reference, "http_status": status}),
        )),
    }
}

pub(crate) fn require_authenticated_owner(owner: &str) -> Result<()> {
    let config = kaggle(&["config", "view"])
        .map_err(|error| provider_error(error, "check_authenticated_owner"))?;
    let field = |name: &str| {
        config.lines().find_map(|line| {
            let (key, value) = line.trim().strip_prefix("- ")?.split_once(':')?;
            (key == name).then(|| value.trim())
        })
    };
    if !matches!(
        field("auth_method"),
        Some("OAUTH" | "ACCESS_TOKEN" | "LEGACY_API_KEY")
    ) {
        return Err(JobError::boxed(
            "kaggle_identity_unverified",
            "Kaggle did not report an authenticated identity. Use the current Kaggle CLI and check `kaggle config view`.",
            json!({"expected_owner": owner}),
        ));
    }
    if field("username") != Some(owner) {
        return Err(JobError::boxed(
            "kaggle_owner_mismatch",
            "The authenticated Kaggle account does not match --owner. Check `kaggle config view`.",
            json!({"expected_owner": owner}),
        ));
    }
    Ok(())
}

// Kaggle prints the cursor before the projected JSON. A successful empty page
// is the literal "Not found". Missing or malformed page data is inconclusive.
fn owned_notebooks(owner: &str) -> Result<HashSet<String>> {
    let mut found = HashSet::new();
    let mut cursors = HashSet::new();
    let mut cursor = None::<String>;
    let incomplete = || {
        JobError::boxed(
            "notebook_listing_incomplete",
            "Kaggle's notebook inventory could not be fully read. Update the Kaggle CLI and inspect Your Work before retrying.",
            json!({"owner": owner}),
        )
    };
    loop {
        let mut args = vec![
            "kernels",
            "list",
            "--mine",
            "--page-size",
            "100",
            "--sort-by",
            "dateCreated",
            "--format",
            "json(ref)",
        ];
        if let Some(token) = &cursor {
            args.extend(["--page-token", token]);
        }
        let output =
            kaggle(&args).map_err(|error| provider_error(error, "list_owned_notebooks"))?;
        let (token, body) = if let Some(token_and_body) = output.strip_prefix("Next Page Token = ")
        {
            let (token, body) = token_and_body.split_once('\n').ok_or_else(&incomplete)?;
            let token = token.trim();
            if token.is_empty() || !cursors.insert(token.to_string()) || cursors.len() > 1000 {
                return Err(incomplete());
            }
            (Some(token.to_string()), body.trim())
        } else {
            (None, output.as_str())
        };
        let rows: Vec<Value> = if body == "Not found" {
            Vec::new()
        } else {
            serde_json::from_str(body).map_err(|_| incomplete())?
        };
        if token.is_none() && cursor.is_none() && rows.len() >= 100 {
            return Err(incomplete());
        }
        for row in rows {
            let reference = row["ref"].as_str().ok_or_else(&incomplete)?;
            let (account, name) = reference.split_once('/').ok_or_else(&incomplete)?;
            if account != owner || !slug(name) || !found.insert(reference.to_owned()) {
                return Err(incomplete());
            }
        }
        cursor = token;
        if cursor.is_none() {
            return Ok(found);
        }
    }
}

pub(crate) fn path_str(path: &Path) -> Result<&str> {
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

pub(crate) fn write_synced(path: &Path, content: &str) -> Result<()> {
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
        if let Some(remote) = pull_version(state, job.owner(), &reference)?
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
    let output = kaggle(&["kernels", "status", kernel])
        .map_err(|error| provider_error(error, "read_notebook_status"))?;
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
        result["logs"] = json!(
            kaggle(&["kernels", "logs", &reference]).map_err(|e| provider_error(e, "read_logs"))?
        );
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
    require_authenticated_owner(owner)?;
    let remote = match pull(state, owner, kernel)? {
        NotebookRead::Found(remote) => remote,
        NotebookRead::Unavailable(status) => {
            let notebooks = owned_notebooks(owner)?;
            if notebooks.contains(kernel) {
                return Err(JobError::boxed(
                    "notebook_access_denied",
                    "The exact notebook is listed, but Kaggle would not return its source. Inspect it in Kaggle before retrying.",
                    json!({"kernel": kernel, "http_status": status}),
                ));
            }
            let previous = format!("{owner}/{PREVIOUS_NOTEBOOK}");
            if notebooks.contains(&previous)
                || matches!(pull(state, owner, &previous)?, NotebookRead::Found(_))
            {
                return Err(JobError::boxed(
                    "previous_notebook_exists",
                    "An earlier foxvid-video notebook still exists. Preserve its needed outputs and resolve it in Kaggle before creating foxvid.",
                    json!({"kernel": previous}),
                ));
            }
            for job in jobs(state)?.into_iter().filter(|job| job.kernel == kernel) {
                if read_submission(state, &job)?.is_some() {
                    return Err(JobError::boxed(
                        "notebook_history_unavailable",
                        "FoxVid recorded versions for this slug but could not find the notebook. Inspect or restore it before reusing the slug.",
                        json!({"kernel": kernel}),
                    ));
                }
            }
            return Ok((None, 1));
        }
    };
    let unverified = || {
        JobError::boxed(
            "notebook_ownership_unverified",
            "The notebook does not match a job in this FoxVid state directory. Inspect it in Kaggle before retrying.",
            json!({"kernel": kernel}),
        )
    };
    let id = remote
        .source
        .lines()
        .next()
        .and_then(|line| line.strip_prefix(MARKER))
        .ok_or_else(&unverified)?;
    let job = read_job(state, id).map_err(|_| unverified())?;
    if job.kernel != kernel || !same_source(state, &job, &remote)? {
        return Err(unverified());
    }
    let version = recover(state, &job)?;
    ensure_idle(&job, kernel)?;
    let next = version.checked_add(1).ok_or("Kaggle version overflow")?;
    Ok((Some(remote.id), next))
}

fn reconcile_pending(state: &Path, owner: &str) -> Result<()> {
    for previous in jobs(state)?
        .into_iter()
        .filter(|job| job.owner() == owner && !job.legacy())
    {
        if intent(state, &previous)?.is_some() && read_submission(state, &previous)?.is_none() {
            recover(state, &previous)?;
        }
    }
    Ok(())
}

pub(crate) fn notebook_check(state: &Path, owner: Option<&str>) -> Result<Value> {
    let owner = owner
        .filter(|value| slug(value))
        .ok_or("Set --owner or FOXVID_OWNER to your Kaggle username")?;
    let kernel = format!("{owner}/{NOTEBOOK}");
    let _lock = owner_lock(state, owner)?;
    reconcile_pending(state, owner)?;
    let (id, _) = discover(state, owner, &kernel)?;
    Ok(match id {
        Some(_) => json!({"kernel": kernel, "status": "ready_to_reuse"}),
        None => json!({"kernel": kernel, "status": "not_listed",
                       "next": "Check Kaggle Your Work for foxvid and foxvid-video, including drafts. Use --confirm-new-notebook only if both are absent."}),
    })
}

pub(crate) fn submit(
    state: &Path,
    owner: Option<String>,
    mut spec: Value,
    dry_run: bool,
    confirm_new: bool,
    images: &[Prepared],
) -> Result<Value> {
    let owner = owner
        .filter(|value| slug(value))
        .ok_or("Set --owner or FOXVID_OWNER to your Kaggle username")?;
    let millis = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let job_id = format!("job-{millis}-{}", std::process::id());
    let kernel = format!("{owner}/{NOTEBOOK}");
    spec["job_id"] = json!(job_id);
    let kind = spec["kind"].as_str().ok_or("Job kind missing")?;
    let diagnostic = kind == "tpu_diagnostic";
    let has_images = !images.is_empty();
    if has_images != spec["input"].is_object()
        || (has_images && kind != "smoke" && kind != "generate")
    {
        return Err("Image input is only supported by the transport smoke and generation".into());
    }
    let timeout = match kind {
        "smoke" if has_images => 300,
        "smoke" => 120,
        "preflight" => 3600,
        _ => spec["timeout_seconds"]
            .as_u64()
            .ok_or("Job timeout missing")?,
    };
    let attachments = |key: &str| spec[key].as_str().into_iter().collect::<Vec<_>>();
    let mut metadata = json!({
        "id": kernel, "title": NOTEBOOK, "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": true,
        "enable_gpu": spec["device"] == "gpu", "enable_tpu": spec["device"] == "tpu",
        "enable_internet": kind != "smoke" && !diagnostic,
        "model_sources": attachments("weights"),
        "kernel_sources": [],
        "dataset_sources": spec["input"]["attachment"].as_str().into_iter().collect::<Vec<_>>(),
    });
    let notebook = diagnostic.then(|| {
        let code = include_str!("../maintainers/tpu_editor_probe.py");
        json!({
            "nbformat":4, "nbformat_minor":4,
            "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
            "cells":[{"cell_type":"code","execution_count":null,"metadata":{},"outputs":[],
                "source":format!("{MARKER}{job_id}\nDIAGNOSTIC_JOB = {job_id:?}\n{code}")}]
        })
    });
    if diagnostic {
        metadata["code_file"] = json!("run.ipynb");
        metadata["kernel_type"] = json!("notebook");
    }
    if dry_run {
        let mut preview = json!({
            "job_id": job_id, "kernel": kernel, "status": "prepared",
            "metadata": metadata, "job_spec": spec, "timeout_seconds": timeout,
        });
        if let Some(notebook) = notebook {
            preview["notebook"] = notebook;
        }
        return Ok(preview);
    }

    let _lock = owner_lock(state, &owner)?;
    reconcile_pending(state, &owner)?;
    let (notebook_id, expected_version) = discover(state, &owner, &kernel)?;
    if let Some(id) = notebook_id {
        metadata["id_no"] = json!(id);
    } else if diagnostic {
        return Err("TPU diagnostic requires an existing verified managed notebook".into());
    } else if !confirm_new {
        return Err(JobError::boxed(
            "notebook_creation_confirmation_required",
            "Neither managed slug is listed. Check Kaggle Your Work for foxvid and foxvid-video, including drafts, then pass --confirm-new-notebook if both are absent.",
            json!({"kernel": kernel}),
        ));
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
    let source = if let Some(notebook) = notebook {
        let body = notebook.to_string();
        write_synced(&dir.join("run.ipynb"), &body)?;
        diagnostic_cell(&body)?
    } else {
        format!(
            "{MARKER}{}\nJOB_SPEC_JSON = {literal}\n\n{WORKER}",
            job.job_id
        )
    };
    write_synced(&dir.join("run.py"), &source)?;
    write_synced(
        &dir.join("job.json"),
        &json!({"job_id": job.job_id, "kernel": job.kernel, "kind": job.kind, "spec": job.spec})
            .to_string(),
    )?;
    if has_images {
        // Keep the job ID on every failure so the dataset can be reconciled.
        input::create(state, &job, &owner, images).map_err(|error| {
            let mut tagged = error.downcast::<JobError>().unwrap_or_else(|other| {
                Box::new(JobError {
                    code: "input_staging_failed",
                    message: other.to_string(),
                    details: Value::Null,
                })
            });
            if !tagged.details.is_object() {
                tagged.details = json!({"provider": tagged.details});
            }
            tagged.details["job_id"] = json!(job.job_id);
            tagged as Box<dyn std::error::Error>
        })?;
    }
    write_synced(&dir.join("intent"), &expected_version.to_string())?;

    let timeout = timeout.to_string();
    let mut args = vec![
        "kernels",
        "push",
        "-p",
        path_str(&dir)?,
        "--timeout",
        &timeout,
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
    if response.contains("not valid dataset sources") {
        return Err(job.error(
            "input_not_attached",
            format!("Kaggle created version {version} but rejected the input attachment. The run will fail without it. Let it end, then discard the input."),
            json!({"output": response}),
        ));
    }
    Ok(
        json!({"job_id": job.job_id, "kernel": job.kernel, "version": version, "status": "submitted", "provider_output": response}),
    )
}

pub(crate) fn fetch(
    state: &Path,
    job: &Job,
    output: Option<PathBuf>,
    wait: Option<Duration>,
    keep_diagnostics: bool,
) -> Result<Value> {
    let version = version(state, job)?;
    let reference = format!("{}/{version}", job.kernel);
    let started = Instant::now();
    let mut failed = None;
    loop {
        let run = remote_status(&reference)?;
        if run.status == "complete" {
            break;
        }
        let details = json!({"status": run.status, "version": version, "output": run.output});
        if run.terminal() && job.batch() {
            // A batch writes each finished clip and its manifest entry as it goes, so a
            // failed run may still hold verified clips. Recovery is attempted below.
            failed = Some(details);
            break;
        }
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
    if let Some(destination) = &output {
        let parent = destination
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .canonicalize()?;
        if parent.starts_with(state.canonicalize()?)
            && !parent.starts_with(dir.canonicalize().unwrap_or_else(|_| dir.clone()))
        {
            return Err(job.error(
                "reserved_output",
                "Choose a path outside FoxVid recovery state",
                Value::Null,
            ));
        }
    }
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
    ])
    .map_err(|e| provider_error(e, "fetch_output"))
    .or_else(|e| {
        if failed.is_some() {
            Ok(String::new())
        } else {
            Err(e)
        }
    })?;
    let unrecoverable = |failed: &Value| {
        job.error(
            "job_failed",
            format!(
                "Kaggle ended this batch with status {} and no verified clip was recovered. Check logs.",
                failed["status"].as_str().unwrap_or_default()
            ),
            failed.clone(),
        )
    };
    if let Some(failed) = &failed
        && !usable_file(&scratch.0.join("manifest.json"))?
    {
        return Err(unrecoverable(failed));
    }
    let required = if job.kind == "generate" && !job.batch() {
        &[expected, "manifest.json"][..]
    } else {
        &[expected][..]
    };
    for name in required {
        require_artifact(job, &scratch.0.join(name), version)?;
    }
    // Only historical reports are supported. Provider completion says nothing about TPU availability.
    let mut response = json!({"job_id": job.job_id, "kernel": job.kernel, "version": version, "artifacts_directory": dir});
    if job.kind == "tpu_probe" || job.kind == "tpu_diagnostic" {
        let report: Value = serde_json::from_reader(File::open(scratch.0.join(expected))?)?;
        if report["format"] != 1
            || report["kind"] != job.kind
            || report["job_id"] != job.job_id
            || report["requested"] != job.spec["accelerator"]
            || !report["status"].is_string()
        {
            return Err(job.error(
                "invalid_probe_report",
                "Probe report does not match this job",
                json!({"version": version}),
            ));
        }
        response["probe_status"] = report["status"].clone();
    }
    if job.kind == "smoke" && job.spec["input"].is_object() {
        let report: Value = serde_json::from_reader(File::open(scratch.0.join(expected))?)?;
        input::check_report(job, &report)?;
        input::record_verified(state, job)?;
        response["input_verified"] = json!(true);
        response["next"] = json!(
            "Preview deletion of the temporary input dataset with foxvid cleanup JOB, then add --confirm."
        );
    }
    if job.kind == "preflight" && !job.legacy() {
        let report: Value = serde_json::from_reader(File::open(scratch.0.join(expected))?)?;
        if report["job_id"] != job.job_id || report["status"] != "ok" {
            return Err(job.error(
                "invalid_preflight",
                "Preflight report does not match this job",
                json!({"version":version}),
            ));
        }
    }
    if job.kind == "generate" {
        let manifest: Value =
            serde_json::from_reader(File::open(scratch.0.join("manifest.json"))?)?;
        let output_matches = if job.batch() {
            manifest["clips"].is_array()
        } else {
            manifest["output"] == expected
        };
        if manifest["job"]["job_id"] != job.job_id || !output_matches {
            return Err(job.error(
                "invalid_manifest",
                "Render manifest does not match this job",
                json!({"version": version}),
            ));
        }
        if job.spec["input"].is_object() {
            input::check_report(job, &manifest)?;
            input::record_verified(state, job)?;
            response["input_verified"] = json!(true);
            response["next"] = json!(
                "Preview deletion of the temporary input dataset with foxvid cleanup JOB, then add --confirm."
            );
        }
        if job.batch() {
            let clips =
                recover_clips(job, &manifest, &scratch.0, &dir, output.as_deref(), version)?;
            let complete = clips.iter().filter(|c| c["status"] == "ok").count();
            if let Some(failed) = &failed
                && complete == 0
            {
                return Err(unrecoverable(failed));
            }
            response["status"] = json!(if complete == clips.len() && failed.is_none() {
                "complete"
            } else {
                "partial"
            });
            if let Some(failed) = &failed {
                response["provider_status"] = failed["status"].clone();
            }
            response["clips"] = json!(clips);
        }
        publish_file(&scratch.0.join("manifest.json"), &dir.join("manifest.json"))?;
    }
    if keep_diagnostics {
        for entry in fs::read_dir(&scratch.0)? {
            let entry = entry?;
            if entry.file_type()?.is_file()
                && entry.path().extension().is_some_and(|ext| ext == "log")
            {
                publish_file(&entry.path(), &dir.join(entry.file_name()))?;
            }
        }
    }
    if job.batch() {
        response["output"] = json!(dir.join("manifest.json"));
    } else {
        let result = output.unwrap_or_else(|| dir.join(expected));
        publish_file(&scratch.0.join(expected), &result)?;
        response["output"] = json!(result);
    }
    if !keep_diagnostics
        && !job.legacy()
        && job.kernel.ends_with("/foxvid")
        && intent(state, job)? == Some(version)
    {
        remove_metadata(state, job, &mut response)?;
    }
    Ok(response)
}

/// Check each clip the worker reports as finished against the job and its recorded
/// SHA-256, then publish it. `output`, when given, is an existing folder for the clips.
fn recover_clips(
    job: &Job,
    manifest: &Value,
    scratch: &Path,
    dir: &Path,
    output: Option<&Path>,
    version: u32,
) -> Result<Vec<Value>> {
    let requested = job.spec["clips"].as_array().ok_or("Batch clips missing")?;
    let reported = manifest["clips"]
        .as_array()
        .ok_or("Manifest clips missing")?;
    if let Some(folder) = output
        && !folder.is_dir()
    {
        return Err(job.error(
            "output_not_folder",
            "For a batch, --output must be an existing folder",
            json!({"path": folder}),
        ));
    }
    let mut result = Vec::new();
    for (index, clip) in requested.iter().enumerate() {
        let name = clip["output"].as_str().ok_or("Clip output missing")?;
        let entry = reported.get(index).filter(|entry| entry["output"] == name);
        let Some(entry) = entry.filter(|entry| entry["status"] == "ok") else {
            result.push(json!({
                "index": index + 1, "output": name,
                "status": entry.map_or(json!("missing"), |e| e["status"].clone()),
                "error": entry.map_or(Value::Null, |e| e["error"].clone()),
            }));
            continue;
        };
        let path = scratch.join(name);
        require_artifact(job, &path, version)?;
        let digest = crate::image::sha256_hex(&fs::read(&path)?);
        if entry["sha256"] != digest.as_str() {
            return Err(job.error(
                "invalid_manifest",
                format!("{name} differs from the SHA-256 recorded by the worker"),
                json!({"version": version}),
            ));
        }
        let destination = output.map_or_else(|| dir.join(name), |folder| folder.join(name));
        publish_file(&path, &destination)?;
        result.push(json!({
            "index": index + 1, "output": destination, "status": "ok",
            "sha256": digest, "mode": clip["mode"], "seed": clip["seed"],
        }));
    }
    Ok(result)
}

fn publish_file(source: &Path, destination: &Path) -> Result<()> {
    // Linking publishes a complete file atomically. Identical retries are safe.
    match fs::hard_link(source, destination) {
        Ok(()) => Ok(()),
        Err(_) if destination.is_file() => {
            let mut a = std::io::BufReader::new(File::open(source)?);
            let mut b = std::io::BufReader::new(File::open(destination)?);
            use std::io::Read;
            let mut left = [0; 16384];
            let mut right = [0; 16384];
            if a.get_ref().metadata()?.len() == b.get_ref().metadata()?.len() {
                loop {
                    let n = a.read(&mut left)?;
                    if n == 0 {
                        return Ok(());
                    }
                    b.read_exact(&mut right[..n])?;
                    if left[..n] != right[..n] {
                        break;
                    }
                }
            }
            Err(JobError::boxed(
                "output_exists",
                "Destination contains different data. Choose another output path.",
                json!({"path":destination}),
            ))
        }
        Err(_) => {
            let mut input = File::open(source)?;
            let mut target = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(destination)?;
            if let Err(error) = std::io::copy(&mut input, &mut target) {
                drop(target);
                let _ = fs::remove_file(destination);
                return Err(error.into());
            }
            Ok(())
        }
    }
}

fn remove_metadata(state: &Path, job: &Job, response: &mut Value) -> Result<()> {
    if job.dir(state).canonicalize()?.parent() != Some(state.canonicalize()?.as_path()) {
        return Err("Job directory escapes state".into());
    }
    let path = job.dir(state).join("kernel-metadata.json");
    if path.is_file() {
        let meta: Value = serde_json::from_reader(File::open(&path)?)?;
        if meta["id"] == job.kernel
            && (meta["code_file"] == "run.py"
                || (job.kind == "tpu_diagnostic" && meta["code_file"] == "run.ipynb"))
        {
            fs::remove_file(path)?;
            response["metadata_removed"] = json!(true);
        }
    }
    Ok(())
}

pub(crate) fn prune(state: &Path, job: &Job, confirm: bool) -> Result<Value> {
    let _lock = owner_lock(state, job.owner())?;
    let version = read_submission(state, job)?.ok_or("Preserve unresolved submission")?;
    let reference = format!("{}/{version}", job.kernel);
    let dir = job.dir(state);
    if !job.kernel.ends_with("/foxvid")
        || intent(state, job)? != Some(version)
        || dir.canonicalize()?.parent() != Some(state.canonicalize()?.as_path())
        || !usable_file(&dir.join("artifacts").join(job.artifact().0))?
        || (job.kind == "generate" && !usable_file(&dir.join("artifacts/manifest.json"))?)
    {
        return Err(job.error(
            "prune_blocked",
            "Require a managed job with matching intent and saved results",
            Value::Null,
        ));
    }
    let (id, next) = discover(state, job.owner(), &job.kernel)?;
    if version >= next.saturating_sub(1) || remote_status(&reference)?.status != "complete" {
        return Err(job.error(
            "prune_blocked",
            "Keep current or incomplete job records",
            Value::Null,
        ));
    }
    let remote = pull_version(state, job.owner(), &reference)?.ok_or("Version unavailable")?;
    if Some(remote.id) != id || !same_source(state, job, &remote)? {
        return Err(job.error(
            "prune_blocked",
            "Notebook source or ID mismatch",
            Value::Null,
        ));
    }
    let mut result = json!({"job_id":job.job_id,"version":version,"action":"remove_superseded_source_and_metadata","status":if confirm {"pruned"} else {"dry_run"}});
    if confirm {
        remove_metadata(state, job, &mut result)?;
        fs::remove_file(dir.join("run.py"))?;
        if job.kind == "tpu_diagnostic" && dir.join("run.ipynb").is_file() {
            fs::remove_file(dir.join("run.ipynb"))?;
        }
    }
    Ok(result)
}

// Caller holds the owner lock. Inputs stay while a run is active or its result
// is unsaved, unless the caller explicitly discards them.
fn cleanup_input(state: &Path, job: &Job, confirm: bool, discard: bool) -> Result<Value> {
    let dir = job.dir(state);
    if dir.join("dataset-deleted").is_file() {
        return input::cleanup(state, job, job.owner(), "recorded", confirm);
    }
    require_authenticated_owner(job.owner())?;
    let retained = |reason: &str| {
        job.error(
            "input_retained",
            format!("{reason} Fetch the result first, or pass --discard-input to delete the input anyway."),
            Value::Null,
        )
    };
    // An abandoned push may still surface. Recover it by exact source first.
    let mut submission = read_submission(state, job)?;
    if submission.is_none() && dir.join("abandoned-intent").is_file() {
        submission = match recover(state, job) {
            Ok(version) => Some(version),
            Err(error) => match error.downcast::<JobError>() {
                Ok(known) if known.code == "submission_unconfirmed" => None,
                Ok(known) => return Err(known),
                Err(other) => return Err(other),
            },
        };
    }
    let resolution = match submission {
        Some(version) => {
            let run = ensure_idle(job, &format!("{}/{version}", job.kernel))?;
            let saved = dir.join("input-verified").is_file();
            match (run.status.as_str(), saved, discard) {
                ("complete", true, _) => "retrieved_and_verified".to_owned(),
                // A failed batch whose finished clips were fetched and verified.
                (status, true, _) if job.batch() => format!("partial_retrieved_after_{status}"),
                (status, _, true) => format!("discarded_after_{status}"),
                (status, _, false) => {
                    return Err(retained(&format!(
                        "The job ended as {status} without a verified saved result."
                    )));
                }
            }
        }
        None if !discard => return Err(retained("The job was never confirmed on Kaggle.")),
        None if dir.join("abandoned-intent").is_file() => {
            ensure_idle(job, &job.kernel)?;
            "discarded_abandoned_submission".to_owned()
        }
        None => "discarded_unsubmitted".to_owned(),
    };
    input::cleanup(state, job, job.owner(), &resolution, confirm)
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
    discard_input: bool,
    acknowledge_absent: bool,
) -> Result<Value> {
    let _lock = owner_lock(state, job.owner())?;
    let dir = job.dir(state);
    let unresolved = read_submission(state, job)?.is_none() && intent(state, job)?.is_some();
    if job.spec["input"].is_object() && !unresolved {
        return cleanup_input(state, job, confirm, discard_input);
    }
    if discard_input {
        return Err(
            "--discard-input applies only to a job with a resolved private input dataset".into(),
        );
    }
    let absence = dir.join("cleanup-absence");
    let absent = |evidence: &str| {
        json!({
            "job_id": job.job_id, "kernel": job.kernel, "status": "already_absent", "evidence": evidence,
        })
    };
    if acknowledge_absent && (!job.legacy() || read_submission(state, job)?.is_none()) {
        return Err("Absence acknowledgement is only for submitted legacy FoxVid notebooks".into());
    }
    let version = if let Some(version) = read_submission(state, job)? {
        version
    } else if let Some(expected) = intent(state, job)? {
        require_authenticated_owner(job.owner())?;
        let reference = format!("{}/{expected}", job.kernel);
        match pull(state, job.owner(), &reference)? {
            NotebookRead::Found(_) => {
                let version = recover(state, job)?;
                return Ok(json!({"job_id": job.job_id, "status": "submission_recovered", "version": version}));
            }
            NotebookRead::Unavailable(status) => match pull(state, job.owner(), &job.kernel)? {
                NotebookRead::Found(_) if status == 404 => {
                    ensure_idle(job, &job.kernel)?;
                }
                NotebookRead::Found(_) => return Err(job.error("notebook_version_unverified",
                    "Kaggle returned the notebook but denied the expected version. Inspect it before abandoning the submission.",
                    json!({"reference": reference, "http_status": status}))),
                NotebookRead::Unavailable(_) => {
                    if owned_notebooks(job.owner())?.contains(&job.kernel) {
                        return Err(job.error("notebook_access_denied",
                            "The notebook is listed but could not be read. Inspect it before abandoning the submission.",
                            json!({"reference": reference, "http_status": status})));
                    }
                }
            },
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
            let allowed = ["kernel-metadata.json", "run.py", "job.json"];
            for item in fs::read_dir(&dir)? {
                let item = item?;
                if !item.file_type()?.is_file()
                    || !allowed.iter().any(|name| item.file_name() == *name)
                {
                    return Err(job.error(
                        "cleanup_blocked",
                        "Unrecognized files in job directory",
                        Value::Null,
                    ));
                }
            }
            if dir.canonicalize()?.parent() != Some(state.canonicalize()?.as_path()) {
                return Err("Job directory escapes state".into());
            }
            for name in allowed {
                let path = dir.join(name);
                if path.is_file() {
                    fs::remove_file(path)?;
                }
            }
            fs::remove_dir(dir)?;
        }
        return Ok(
            json!({"job_id": job.job_id, "status": if confirm { "cleaned" } else { "dry_run" },
            "action": "remove_unsubmitted_local_files"}),
        );
    };

    if !job.legacy() {
        return Err(job.error("notebook_retained", "Kaggle deletes whole notebooks. The reusable notebook and all its versions are retained.", Value::Null));
    }
    match fs::read_to_string(&absence) {
        Ok(evidence) => return Ok(absent(&evidence)),
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    require_authenticated_owner(job.owner())?;
    let remote = match pull(state, job.owner(), &job.kernel) {
        Ok(NotebookRead::Found(remote)) => remote,
        Ok(NotebookRead::Unavailable(status)) => {
            if owned_notebooks(job.owner())?.contains(&job.kernel) {
                return Err(job.error("notebook_access_denied",
                    "The legacy notebook is listed but could not be read. Check permissions and inspect it in Kaggle.",
                    json!({"version": version, "http_status": status})));
            }
            if status == 404 {
                return Ok(absent("provider_404"));
            }
            if acknowledge_absent {
                write_synced(&absence, "user_confirmed")?;
                return Ok(absent("user_confirmed"));
            }
            return Err(job.error("notebook_absence_unverified",
                "Kaggle returned 403. Check which account is signed in and verify the notebook in the browser. If it was deleted, rerun cleanup with --acknowledge-absent.",
                json!({"version": version, "http_status": 403})));
        }
        Err(error) => return Err(error),
    };
    if acknowledge_absent {
        return Err(job.error(
            "notebook_present",
            "Kaggle still returned the notebook. Nothing was deleted.",
            Value::Null,
        ));
    }
    let next = version.checked_add(1).ok_or("Kaggle version overflow")?;
    if !same_source(state, job, &remote)?
        || pull_version(state, job.owner(), &format!("{}/{next}", job.kernel))?.is_some()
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
        write_synced(&absence, "provider_delete")?;
    }
    Ok(
        json!({"job_id": job.job_id, "kernel": job.kernel, "version": version,
        "status": if confirm { "deleted" } else { "dry_run" }, "action": "delete_legacy_notebook"}),
    )
}
