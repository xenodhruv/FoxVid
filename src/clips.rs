//! Keyframe conditioning requests and bounded multi-clip batches.
//!
//! Every distinct image is normalized once and uploaded once. A clip refers to
//! images by index and places each at a frame of the generated video: the start
//! image at frame 0, optional intermediate keyframes, and an optional end image
//! at the last frame. Artwork is never cropped or scaled locally.

use crate::Result;
use crate::image::{self, Layout, Prepared};
use crate::lifecycle::JobError;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
};

/// Bound on clips per remote job. The owner-approved benchmark uses three.
pub(crate) const MAX_CLIPS: usize = 4;
/// Bound on intermediate keyframes per clip.
pub(crate) const MAX_KEYFRAMES: usize = 3;

pub(crate) struct ClipRequest {
    pub(crate) prompt: String,
    pub(crate) seed: u32,
    pub(crate) image: Option<PathBuf>,
    pub(crate) end: Option<PathBuf>,
    pub(crate) keyframes: Vec<(u32, PathBuf)>,
}

impl ClipRequest {
    pub(crate) fn mode(&self) -> &'static str {
        match (self.end.is_some(), self.keyframes.is_empty()) {
            (_, false) => "keyframes",
            (true, true) => "first-last",
            (false, true) => "first",
        }
    }
}

fn reject(
    code: &'static str,
    message: impl Into<String>,
    details: Value,
) -> Box<dyn std::error::Error> {
    JobError::boxed(code, message, details)
}

/// Parse `FRAME=PATH`, for example `24=middle.png`.
pub(crate) fn parse_keyframe(value: &str) -> std::result::Result<(u32, PathBuf), String> {
    let (frame, path) = value
        .split_once('=')
        .ok_or("Use FRAME=PATH, for example 24=middle.png")?;
    let frame = frame
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("Keyframe index {frame:?} is not a frame number"))?;
    if path.is_empty() {
        return Err("Keyframe path is empty".into());
    }
    Ok((frame, PathBuf::from(path)))
}

/// The image must already have the output aspect ratio, so the remote side only
/// resamples it and never crops artwork away.
pub(crate) fn check_aspect(frame: &Value, width: u32, height: u32) -> Result<()> {
    let (w, h) = (frame["width"].as_u64(), frame["height"].as_u64());
    match (w, h) {
        (Some(w), Some(h)) if w * u64::from(height) == h * u64::from(width) => Ok(()),
        _ => Err(reject(
            "keyframe_aspect_mismatch",
            format!(
                "The keyframe is {}x{} but the output is {width}x{height}. Use a keyframe with the same aspect ratio, or --pad-to with a matching size.",
                w.unwrap_or(0),
                h.unwrap_or(0)
            ),
            json!({"keyframe": [w, h], "output": [width, height]}),
        )),
    }
}

/// Normalize each distinct image once, validate frame placement and return the
/// clip specs with the deduplicated images they refer to.
pub(crate) fn prepare(
    clips: &[ClipRequest],
    layout: Layout,
    (width, height, frames): (u32, u32, u32),
    supported: &Value,
    outputs: &[String],
) -> Result<(Vec<Value>, Vec<Prepared>)> {
    let mut images: Vec<Prepared> = Vec::new();
    let mut by_hash: HashMap<String, usize> = HashMap::new();
    let mut by_path: HashMap<PathBuf, usize> = HashMap::new();
    let mut add = |path: &Path| -> Result<(usize, Value)> {
        if let Some(index) = by_path.get(path) {
            return Ok((*index, images[*index].frame["sha256"].clone()));
        }
        let prepared = image::normalize(&image::read_source(path)?, layout)?;
        check_aspect(&prepared.frame, width, height)?;
        if let Some(first) = images.first()
            && (first.frame["width"] != prepared.frame["width"]
                || first.frame["height"] != prepared.frame["height"])
        {
            return Err(reject(
                "keyframe_size_mismatch",
                "All keyframes of a job must have the same dimensions after explicit padding.",
                json!({"expected": [first.frame["width"], first.frame["height"]],
                       "found": [prepared.frame["width"], prepared.frame["height"]]}),
            ));
        }
        let hash = prepared.frame["sha256"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        let index = match by_hash.get(&hash) {
            Some(index) => *index,
            None => {
                images.push(prepared);
                by_hash.insert(hash, images.len() - 1);
                images.len() - 1
            }
        };
        by_path.insert(path.to_path_buf(), index);
        Ok((index, images[index].frame["sha256"].clone()))
    };
    let last = frames - 1;
    let mut specs = Vec::new();
    for (clip, output) in clips.iter().zip(outputs) {
        let mode = clip.mode();
        if !supported
            .as_array()
            .is_some_and(|modes| modes.iter().any(|m| m == mode))
        {
            return Err(reject(
                "conditioning_unsupported",
                format!("This model does not support {mode} conditioning."),
                json!({"mode": mode, "supported": supported}),
            ));
        }
        let start = clip.image.as_deref().ok_or("A start image is required")?;
        let mut placed = vec![(0, start)];
        let mut keyframes = clip.keyframes.iter().collect::<Vec<_>>();
        keyframes.sort_by_key(|(frame, _)| *frame);
        if keyframes.len() > MAX_KEYFRAMES {
            return Err(reject(
                "too_many_keyframes",
                format!("Use at most {MAX_KEYFRAMES} intermediate keyframes per clip."),
                json!({"keyframes": keyframes.len()}),
            ));
        }
        for pair in keyframes.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(reject(
                    "keyframe_index_invalid",
                    format!("Frame {} has more than one keyframe.", pair[0].0),
                    json!({"frame": pair[0].0}),
                ));
            }
        }
        for (frame, path) in &keyframes {
            if *frame == 0 || *frame >= last {
                return Err(reject(
                    "keyframe_index_invalid",
                    format!(
                        "Intermediate keyframes must sit between frame 1 and frame {}; use --image for frame 0 and --end for frame {last}.",
                        last - 1
                    ),
                    json!({"frame": frame, "frames": frames}),
                ));
            }
            placed.push((*frame, path.as_path()));
        }
        if let Some(end) = &clip.end {
            placed.push((last, end.as_path()));
        }
        let mut conditioning = Vec::new();
        for (frame, path) in placed {
            let (index, sha256) = add(path)?;
            conditioning.push(json!({
                "frame": frame, "image": index, "strength": 1.0, "sha256": sha256,
            }));
        }
        specs.push(json!({
            "prompt": clip.prompt, "seed": clip.seed, "mode": mode,
            "output": output, "conditioning": conditioning,
        }));
    }
    Ok((specs, images))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BatchFile {
    #[serde(default)]
    pub(crate) model: Option<String>,
    #[serde(default)]
    pub(crate) width: Option<u32>,
    #[serde(default)]
    pub(crate) height: Option<u32>,
    #[serde(default)]
    pub(crate) frames: Option<u32>,
    #[serde(default)]
    pub(crate) pad_to: Option<String>,
    #[serde(default)]
    pub(crate) background: Option<String>,
    #[serde(default)]
    pub(crate) timeout_seconds: Option<u32>,
    pub(crate) clips: Vec<BatchClip>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BatchClip {
    prompt: String,
    #[serde(default)]
    seed: Option<u32>,
    image: PathBuf,
    #[serde(default)]
    end: Option<PathBuf>,
    #[serde(default)]
    keyframes: BTreeMap<String, PathBuf>,
}

/// Read a batch file. Relative image paths resolve against the file's folder.
pub(crate) fn read_batch(path: &Path) -> Result<(BatchFile, Vec<ClipRequest>, Layout)> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("Cannot read batch file {} ({e})", path.display()))?;
    let batch: BatchFile = serde_json::from_str(&text).map_err(|e| {
        reject(
            "batch_invalid",
            format!("The batch file is not valid ({e})"),
            Value::Null,
        )
    })?;
    if batch.clips.is_empty() || batch.clips.len() > MAX_CLIPS {
        return Err(reject(
            "batch_invalid",
            format!("A batch holds 1 to {MAX_CLIPS} clips."),
            json!({"clips": batch.clips.len()}),
        ));
    }
    let base = path.parent().unwrap_or(Path::new("."));
    let resolve = |p: &PathBuf| {
        if p.is_absolute() {
            p.clone()
        } else {
            base.join(p)
        }
    };
    let mut clips = Vec::new();
    for clip in &batch.clips {
        let mut keyframes = Vec::new();
        for (frame, file) in &clip.keyframes {
            let (frame, _) = parse_keyframe(&format!("{frame}=x"))
                .map_err(|e| reject("keyframe_index_invalid", e, json!({"frame": frame})))?;
            keyframes.push((frame, resolve(file)));
        }
        clips.push(ClipRequest {
            prompt: clip.prompt.clone(),
            seed: clip.seed.unwrap_or(42),
            image: Some(resolve(&clip.image)),
            end: clip.end.as_ref().map(resolve),
            keyframes,
        });
    }
    let layout = Layout {
        pad_to: batch
            .pad_to
            .as_deref()
            .map(image::parse_size)
            .transpose()
            .map_err(|e| reject("batch_invalid", e, Value::Null))?,
        background: batch
            .background
            .as_deref()
            .map(image::parse_color)
            .transpose()
            .map_err(|e| reject("batch_invalid", e, Value::Null))?,
    };
    Ok((batch, clips, layout))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyframe_arguments_parse_frame_and_path() {
        assert_eq!(
            parse_keyframe("24=mid.png").unwrap(),
            (24, PathBuf::from("mid.png"))
        );
        assert!(parse_keyframe("mid.png").is_err());
        assert!(parse_keyframe("x=mid.png").is_err());
        assert!(parse_keyframe("24=").is_err());
    }

    #[test]
    fn modes_follow_the_supplied_anchors() {
        let clip = |end: bool, keys: usize| ClipRequest {
            prompt: "p".into(),
            seed: 1,
            image: Some("a.png".into()),
            end: end.then(|| "b.png".into()),
            keyframes: (0..keys)
                .map(|i| (8 * (i as u32 + 1), "k.png".into()))
                .collect(),
        };
        assert_eq!(clip(false, 0).mode(), "first");
        assert_eq!(clip(true, 0).mode(), "first-last");
        assert_eq!(clip(true, 1).mode(), "keyframes");
        assert_eq!(clip(false, 1).mode(), "keyframes");
    }
}
