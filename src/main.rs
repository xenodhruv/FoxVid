use clap::{Parser, Subcommand};
use serde_json::{Value, json};
use std::{
    env,
    path::PathBuf,
    process::{Command, ExitCode},
    time::Duration,
};

mod image;
mod input;
mod lifecycle;
use lifecycle::{JobError, cleanup, fetch, notebook_check, read_job, status, submit};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const MODEL: &str = include_str!("../models/wan-2.1-1.3b.json");
const WORKER: &str = include_str!("../worker/run.py");

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[arg(long, global = true, env = "FOXVID_OWNER")]
    owner: Option<String>,
    /// Authorize first creation after checking Kaggle for both managed notebook names and drafts.
    #[arg(long, global = true)]
    confirm_new_notebook: bool,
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
    /// Verify notebook discovery and account access without submitting a job.
    NotebookCheck,
    /// List model capabilities and verification status.
    Models,
    /// Run the maintainer hardware check on an existing private notebook.
    #[command(hide = true)]
    TpuDiagnostic {
        #[arg(long)]
        dry_run: bool,
    },
    /// Submit a private CPU transport test. No model weights are needed.
    Smoke {
        /// Transfer one PNG through a temporary private dataset and verify its bytes remotely.
        /// This tests transport only. It does not animate the image.
        #[arg(long)]
        image: Option<PathBuf>,
        /// Pad the image to WIDTHxHEIGHT. The image is never cropped or scaled.
        #[arg(long, requires = "image", value_parser = image::parse_size)]
        pad_to: Option<(u32, u32)>,
        /// Hex color used for padding and for compositing transparent pixels.
        #[arg(long, requires = "image", value_parser = image::parse_color)]
        background: Option<[u8; 3]>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Validate a candidate public Kaggle model on CPU for registry onboarding.
    Preflight {
        #[arg(long, default_value = "wan-2.1-1.3b")]
        model: String,
        /// Pinned public Kaggle Models candidate in the adapter's expected layout.
        #[arg(long)]
        weights: String,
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
        /// Kaggle execution limit in seconds, excluding queue time.
        #[arg(long, default_value_t = 600, value_parser = clap::value_parser!(u32).range(60..=3600))]
        timeout_seconds: u32,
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
        /// Retain the provider log and submission metadata for diagnosis.
        #[arg(long)]
        keep_diagnostics: bool,
        #[arg(long)]
        wait: bool,
        #[arg(long, requires = "wait")]
        timeout_seconds: Option<u64>,
    },
    /// Preview local cleanup of a completed, superseded managed job.
    Prune {
        job: String,
        #[arg(long)]
        confirm: bool,
    },
    /// Preview or confirm cleanup of a legacy notebook or an unsubmitted job.
    Cleanup {
        job: String,
        #[arg(long)]
        confirm: bool,
        /// Confirm that a legacy preflight bundle is no longer needed.
        #[arg(long)]
        discard_bundle: bool,
        /// Delete a job's private input dataset without a verified saved result.
        #[arg(long)]
        discard_input: bool,
        /// Record a legacy notebook as absent after confirming in the Kaggle browser.
        #[arg(long, conflicts_with_all = ["confirm", "discard_bundle", "discard_input"])]
        acknowledge_absent: bool,
    },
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
    let result = command
        .args(args)
        .env("PYTHONIOENCODING", "utf-8")
        .output()
        .map_err(|error| {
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

fn model_profile<'a>(registry: &'a Value, model: &str, device: &str) -> Result<&'a Value> {
    if registry["id"] != model {
        return Err(JobError::boxed(
            "unknown_model",
            format!("Unknown model {model}. Run foxvid models."),
            json!({"model": model}),
        ));
    }
    registry["profiles"].get(device).ok_or_else(|| {
        JobError::boxed(
            "unsupported_device",
            format!("{model} has no {device} adapter."),
            json!({"model": model, "device": device}),
        )
    })
}

fn registered_weights<'a>(profile: &'a Value, model: &str, device: &str) -> Result<&'a str> {
    let details = json!({"model": model, "device": device});
    if profile["supported"] != true {
        return Err(JobError::boxed(
            "unsupported_device",
            format!("{device} inference is not supported for {model}."),
            details,
        ));
    }
    profile["kaggle_model"]
        .as_str()
        .filter(|handle| pinned_weights(handle))
        .ok_or_else(|| {
            JobError::boxed(
                "model_not_onboarded",
                format!(
                    "{model} has no verified public Kaggle package for {device}. Run foxvid models."
                ),
                details,
            )
        })
}

fn run(cli: Cli) -> Result<Value> {
    let registry: Value = serde_json::from_str(MODEL)?;
    let state = &cli.state_dir;
    let result = match cli.action {
        Action::Doctor => json!({"provider": "kaggle", "quota": kaggle(&["quota"])?}),
        Action::NotebookCheck => notebook_check(state, cli.owner.as_deref())?,
        Action::Models => json!({"models": [registry]}),
        Action::TpuDiagnostic { dry_run } => submit(
            state,
            cli.owner,
            json!({"kind":"tpu_diagnostic","device":"tpu","accelerator":"TpuV5E8","timeout_seconds":300}),
            dry_run,
            false,
            None,
        )?,
        Action::Smoke {
            image: path,
            pad_to,
            background,
            dry_run,
        } => {
            let mut spec = json!({"kind": "smoke", "device": "cpu"});
            let owner = cli.owner.clone().filter(|value| slug(value));
            let prepared = match (&path, &owner) {
                (Some(_), None) => {
                    return Err("Set --owner or FOXVID_OWNER to your Kaggle username".into());
                }
                (Some(path), Some(owner)) => {
                    let source = image::read_source(path)?;
                    let prepared = image::normalize(&source, image::Layout { pad_to, background })?;
                    spec["input"] = input::plan(owner, &prepared);
                    Some(prepared)
                }
                _ => None,
            };
            submit(
                state,
                cli.owner,
                spec,
                dry_run,
                cli.confirm_new_notebook,
                prepared.as_ref(),
            )?
        }
        Action::Preflight {
            model,
            weights,
            dry_run,
        } => {
            let profile = model_profile(&registry, &model, "gpu")?;
            if !pinned_weights(&weights) {
                return Err("Preflight requires a versioned Kaggle model handle: owner/model/framework/variation/version".into());
            }
            submit(
                state,
                cli.owner,
                json!({
                    "kind": "preflight", "device": "cpu", "model": model, "weights": weights,
                    "adapter": profile["adapter"], "source": profile["source"],
                    "upstream_revision": profile["revision"],
                }),
                dry_run,
                cli.confirm_new_notebook,
                None,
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
            timeout_seconds,
            dry_run,
        } => {
            let profile = model_profile(&registry, &model, &device)?;
            let weights = registered_weights(profile, &model, &device)?;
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
                return Err("Use dimensions in multiples of 32 with at most 832x480 pixels, 17 to 81 frames of form 4n+1, and 1 to 50 steps".into());
            }
            submit(
                state,
                cli.owner,
                json!({
                    "kind": "generate", "model": model, "device": device, "prompt": prompt,
                    "width": width, "height": height, "frames": frames, "steps": steps, "seed": seed,
                    "fps": 16, "timeout_seconds": timeout_seconds,
                    "flow_shift": profile["flow_shift"], "guidance": profile["guidance"],
                    "weights": weights, "accelerator": profile["accelerator"],
                    "adapter": profile["adapter"], "source": profile["source"],
                    "upstream_revision": profile["revision"],
                }),
                dry_run,
                cli.confirm_new_notebook,
                None,
            )?
        }
        Action::Status { job } => status(state, &read_job(state, &job)?, false)?,
        Action::Logs { job } => status(state, &read_job(state, &job)?, true)?,
        Action::Fetch {
            job,
            output,
            keep_diagnostics,
            wait,
            timeout_seconds,
        } => {
            let timeout = wait.then(|| Duration::from_secs(timeout_seconds.unwrap_or(1200)));
            fetch(
                state,
                &read_job(state, &job)?,
                output,
                timeout,
                keep_diagnostics,
            )?
        }
        Action::Prune { job, confirm } => {
            lifecycle::prune(state, &read_job(state, &job)?, confirm)?
        }
        Action::Cleanup {
            job,
            confirm,
            discard_bundle,
            discard_input,
            acknowledge_absent,
        } => cleanup(
            state,
            &read_job(state, &job)?,
            confirm,
            discard_bundle,
            discard_input,
            acknowledge_absent,
        )?,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_requires_a_pinned_package_on_a_supported_device() {
        let registry: Value = serde_json::from_str(MODEL).unwrap();
        let model = registry["id"].as_str().unwrap();
        let profile = model_profile(&registry, model, "gpu").unwrap();
        let mut candidate = profile.clone();
        let default = registered_weights(profile, model, "gpu");
        if profile["kaggle_model"].is_null() {
            assert_eq!(
                default.unwrap_err().downcast::<JobError>().unwrap().code,
                "model_not_onboarded"
            );
        }
        candidate["kaggle_model"] = json!("publisher/model/pytorch/official");
        assert!(registered_weights(&candidate, model, "gpu").is_err());
        let pinned = "publisher/model/pytorch/official/1";
        candidate["kaggle_model"] = json!(pinned);
        assert_eq!(
            registered_weights(&candidate, model, "gpu").unwrap(),
            pinned
        );
        candidate["supported"] = json!(false);
        assert_eq!(
            registered_weights(&candidate, model, "tpu")
                .unwrap_err()
                .downcast::<JobError>()
                .unwrap()
                .code,
            "unsupported_device"
        );
    }
}
