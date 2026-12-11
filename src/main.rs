use clap::{Parser, Subcommand};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    env, fs,
    path::PathBuf,
    process::{Command, ExitCode},
    time::Duration,
};

mod lifecycle;
use lifecycle::{JobError, cleanup, fetch, read_job, status, submit};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const MODEL: &str = include_str!("../models/wan-2.1-1.3b.json");
const WORKER: &str = include_str!("../worker/run.py");

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[arg(long, global = true, env = "FOXVID_OWNER")]
    owner: Option<String>,
    #[arg(
        long,
        global = true,
        env = "FOXVID_STATE_DIR",
        default_value = ".foxvid"
    )]
    state_dir: PathBuf,
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Read your accelerator quota without starting compute.
    Doctor,
    /// List model capabilities and verification status.
    Models,
    /// Submit a private CPU transport test. No model weights are needed.
    Smoke {
        #[arg(long)]
        dry_run: bool,
    },
    /// Prepare and validate the GPU model on a private CPU run.
    Preflight {
        /// Pinned public Kaggle Models package in the Wan Diffusers layout.
        #[arg(long, conflicts_with_all = ["upstream", "private_bundle"])]
        weights: Option<String>,
        /// Validate the pinned public upstream model using temporary remote storage.
        #[arg(long, conflicts_with = "private_bundle")]
        upstream: bool,
        /// Explicitly prepare a private offline bundle from the pinned upstream model.
        #[arg(long)]
        private_bundle: bool,
        #[arg(long)]
        dry_run: bool,
    },
    /// Submit a private text-to-video job and return its job ID.
    Generate {
        #[arg(long, default_value = "wan-2.1-1.3b")]
        model: String,
        #[arg(long, default_value = "gpu", value_parser = ["gpu", "tpu"])]
        device: String,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 512)]
        width: u32,
        #[arg(long, default_value_t = 288)]
        height: u32,
        #[arg(long, default_value_t = 33)]
        frames: u32,
        #[arg(long, default_value_t = 24)]
        steps: u32,
        #[arg(long, default_value_t = 42)]
        seed: u32,
        /// Optional pinned Kaggle weights, formatted owner/slug/framework/variation/version.
        #[arg(long)]
        weights: Option<String>,
        /// Completed CPU preflight ID. Required for GPU submission.
        #[arg(long)]
        prepared: Option<String>,
        /// Private Kaggle dataset holding a saved output bundle from the reusable notebook.
        #[arg(long, requires = "prepared")]
        bundle: Option<String>,
        /// Required for this experimental TPU adapter. A full Vidax Git commit.
        #[arg(long)]
        vidax_revision: Option<String>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Check the status of a submitted job.
    Status { job: String },
    /// Read the logs for a submitted job.
    Logs { job: String },
    /// Retrieve the result, along with the worker's run manifest.
    Fetch {
        job: String,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        wait: bool,
        #[arg(long, requires = "wait")]
        timeout_seconds: Option<u64>,
    },
    /// Preview or confirm cleanup of a legacy notebook or an unsubmitted job.
    Cleanup {
        job: String,
        #[arg(long)]
        confirm: bool,
        /// Confirm that a legacy preflight bundle is no longer needed.
        #[arg(long)]
        discard_bundle: bool,
    },
}

const WAN_SOURCE: &str = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers";
const PREFLIGHT_FORMAT: u32 = 1;

#[derive(Deserialize)]
struct PreflightResult {
    format: u32,
    status: String,
    model_source: String,
    model_revision: String,
    weights: Option<String>,
    job_id: Option<String>,
    #[serde(default)]
    distribution: Option<String>,
}

fn kaggle(args: &[&str]) -> Result<String> {
    let mut command = match env::var_os("FOXVID_KAGGLE") {
        Some(binary) => Command::new(binary),
        None => {
            let mut uvx = Command::new("uvx");
            uvx.args(["--with", "six", "kaggle"]);
            uvx
        }
    };
    let result = command.args(args).output().map_err(|error| {
        format!("Could not start the Kaggle client ({error}). Install uv or set FOXVID_KAGGLE.")
    })?;
    if !result.status.success() {
        let detail = format!(
            "{}\n{}",
            String::from_utf8_lossy(&result.stderr),
            String::from_utf8_lossy(&result.stdout)
        );
        let detail = detail.trim();
        return Err(format!("Kaggle {} failed: {detail}", args.join(" ")).into());
    }
    Ok(String::from_utf8_lossy(&result.stdout).trim().to_owned())
}

fn slug(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 100
        && value
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-' || c == b'_')
}

fn pinned_weights(value: &str) -> bool {
    let parts = value.split('/').collect::<Vec<_>>();
    parts.len() == 5
        && parts[..4]
            .iter()
            .all(|part| part.len() <= 100 && part.split('.').all(slug))
        && parts[4].parse::<u32>().is_ok_and(|version| version > 0)
}

fn run(cli: Cli) -> Result<Value> {
    let registry: Value = serde_json::from_str(MODEL)?;
    let state = &cli.state_dir;
    let result = match cli.action {
        Action::Doctor => json!({"provider": "kaggle", "quota": kaggle(&["quota"])?}),
        Action::Models => json!({"models": [registry]}),
        Action::Smoke { dry_run } => submit(
            state,
            cli.owner,
            json!({"kind": "smoke", "device": "cpu"}),
            dry_run,
        )?,
        Action::Preflight {
            weights,
            upstream,
            private_bundle,
            dry_run,
        } => {
            if weights
                .as_deref()
                .is_some_and(|handle| !pinned_weights(handle))
            {
                return Err("Preflight requires a versioned Kaggle model handle".into());
            }
            let distribution = if weights.is_some() {
                "kaggle"
            } else if upstream {
                "upstream"
            } else if private_bundle {
                "private"
            } else {
                return Err("Pass --weights with a pinned Kaggle Diffusers package or use --upstream. No compatible Kaggle package has been verified yet.".into());
            };
            submit(
                state,
                cli.owner,
                json!({
                    "kind": "preflight", "device": "cpu", "source": WAN_SOURCE,
                    "weights": weights, "distribution": distribution, "format": PREFLIGHT_FORMAT
                }),
                dry_run,
            )?
        }
        Action::Generate {
            model,
            device,
            prompt,
            width,
            height,
            frames,
            steps,
            seed,
            weights,
            prepared,
            bundle,
            vidax_revision,
            dry_run,
        } => {
            if registry["id"] != model {
                return Err(format!("Unknown model {model}. Run foxvid models.").into());
            }
            if prompt.trim().is_empty() || prompt.len() > 8192 {
                return Err("Prompt must contain between 1 and 8192 UTF-8 bytes".into());
            }
            if !(128..=832).contains(&width)
                || !(128..=832).contains(&height)
                || width % 32 != 0
                || height % 32 != 0
                || width * height > 832 * 480
                || !(17..=81).contains(&frames)
                || (frames - 1) % 4 != 0
                || !(1..=50).contains(&steps)
            {
                return Err("Use dimensions in multiples of 32 with at most 832×480 pixels, 17–81 frames of form 4n+1, and 1–50 steps".into());
            }
            if weights
                .as_deref()
                .is_some_and(|handle| !pinned_weights(handle))
            {
                return Err("Weights must be a pinned Kaggle model handle: owner/slug/framework/variation/version".into());
            }
            let (prepared_kernel, prepared_dataset, weights, distribution) = if device == "gpu" {
                if weights.is_some() {
                    return Err("Pass --weights to preflight. GPU generation uses the source that passed preflight.".into());
                }
                let id = prepared
                    .as_deref()
                    .ok_or("Run preflight, fetch its report, then pass --prepared <job-id>")?;
                let job = read_job(state, id)?;
                let _ = lifecycle::version(state, &job)?;
                let path = state.join(id).join("artifacts").join("preflight.json");
                let report: PreflightResult =
                    serde_json::from_slice(&fs::read(&path).map_err(|err| {
                        format!(
                            "Fetch the completed preflight report at {} first: {err}",
                            path.display()
                        )
                    })?)?;
                if job.kind != "preflight"
                    || report.status != "ok"
                    || report.format != PREFLIGHT_FORMAT
                    || report.model_source != WAN_SOURCE
                    || registry["profiles"]["gpu"]["revision"] != report.model_revision
                    || (!job.legacy() && report.job_id.as_deref() != Some(id))
                    || report
                        .weights
                        .as_deref()
                        .is_some_and(|handle| !pinned_weights(handle))
                {
                    return Err(
                        "This CPU preflight did not validate the configured GPU model".into(),
                    );
                }
                let distribution = report.distribution.as_deref().unwrap_or("private");
                match (distribution, bundle) {
                    ("kaggle", None) if report.weights.is_some() => (None, None, report.weights, "kaggle"),
                    ("upstream", None) if report.weights.is_none() => (None, None, None, "upstream"),
                    ("private", Some(dataset)) if !job.legacy()
                        && dataset.split_once('/').is_some_and(|(owner, name)| {
                            cli.owner.as_deref() == Some(owner) && slug(name)
                        }) => (None, Some(dataset), report.weights, "private"),
                    ("private", None) if job.legacy() => (Some(job.kernel), None, report.weights, "private"),
                    ("private", None) => return Err("Save this opt-in offline bundle as a private Kaggle dataset and pass --bundle owner/dataset".into()),
                    _ => return Err("Prepared report and bundle flags do not match. Public preflights use no private dataset.".into()),
                }
            } else {
                if prepared.is_some() {
                    return Err("--prepared and --bundle are for the GPU adapter".into());
                }
                let distribution = if weights.is_some() {
                    "kaggle"
                } else {
                    "upstream"
                };
                (None, None, weights, distribution)
            };
            if device == "tpu"
                && !vidax_revision.as_ref().is_some_and(|revision| {
                    revision.len() == 40 && revision.bytes().all(|c| c.is_ascii_hexdigit())
                })
            {
                return Err("The experimental TPU adapter requires --vidax-revision with a 40-character commit".into());
            }
            let profile = &registry["profiles"][&device];
            submit(
                state,
                cli.owner,
                json!({
                    "kind": "generate", "model": model, "device": device, "prompt": prompt,
                    "width": width, "height": height, "frames": frames, "steps": steps, "seed": seed,
                    "weights": weights, "vidax_revision": vidax_revision,
                    "distribution": distribution,
                    "prepared_kernel": prepared_kernel, "prepared_dataset": prepared_dataset,
                    "prepared_job_id": prepared, "preflight_format": PREFLIGHT_FORMAT,
                    "accelerator": profile["accelerator"], "adapter": profile["adapter"],
                    "source": profile["source"]
                }),
                dry_run,
            )?
        }
        Action::Status { job } => status(state, &read_job(state, &job)?, false)?,
        Action::Logs { job } => status(state, &read_job(state, &job)?, true)?,
        Action::Fetch {
            job,
            output,
            wait,
            timeout_seconds,
        } => {
            let timeout = wait.then(|| Duration::from_secs(timeout_seconds.unwrap_or(1200)));
            fetch(state, &read_job(state, &job)?, output, timeout)?
        }
        Action::Cleanup {
            job,
            confirm,
            discard_bundle,
        } => cleanup(state, &read_job(state, &job)?, confirm, discard_bundle)?,
    };
    Ok(result)
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(result) => {
            println!("{result}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            if let Some(job) = error.downcast_ref::<JobError>() {
                eprintln!(
                    "{}",
                    json!({"error": error.to_string(), "code": job.code, "details": job.details})
                );
                if job.code == "artifacts_not_ready" {
                    return ExitCode::from(3);
                }
            } else {
                eprintln!(
                    "{}",
                    json!({"error": error.to_string(), "code": "foxvid_error"})
                );
            }
            ExitCode::FAILURE
        }
    }
}
