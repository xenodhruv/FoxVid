//! Local normalization of one supplied still before any provider call.
//!
//! The source file is only read. The output is a new 8-bit RGB PNG without
//! ancillary chunks. Every change to pixel layout is listed in `transforms`.

use crate::Result;
use crate::lifecycle::JobError;
use png::{BitDepth, ColorType, Transformations};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, io::Read, path::Path};

pub(crate) const FRAME_FILE: &str = "frame-000000.png";

/// Dataset file name of the job's `index`-th distinct input image (not a video frame number).
pub(crate) fn frame_file(index: usize) -> String {
    format!("frame-{index:06}.png")
}
pub(crate) const MAX_FILE_BYTES: u64 = 32 * 1024 * 1024;
pub(crate) const MAX_SIDE: u32 = 4096;
pub(crate) const MAX_PIXELS: u64 = 3840 * 2160;

/// Explicit layout requested by the caller. Scaling is never applied.
#[derive(Default, Clone, Copy)]
pub(crate) struct Layout {
    pub(crate) pad_to: Option<(u32, u32)>,
    pub(crate) background: Option<[u8; 3]>,
}

pub(crate) struct Prepared {
    pub(crate) png: Vec<u8>,
    /// Frame record for the input manifest. Contains no paths or names.
    pub(crate) frame: Value,
}

fn reject(code: &'static str, message: impl Into<String>) -> Box<dyn std::error::Error> {
    JobError::boxed(code, message, Value::Null)
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub(crate) fn parse_size(value: &str) -> std::result::Result<(u32, u32), String> {
    let (w, h) = value.split_once('x').ok_or("Use WIDTHxHEIGHT")?;
    let parse = |v: &str| v.parse::<u32>().ok().filter(|v| (1..=MAX_SIDE).contains(v));
    match (parse(w), parse(h)) {
        (Some(w), Some(h)) if u64::from(w) * u64::from(h) <= MAX_PIXELS => Ok((w, h)),
        _ => Err(format!(
            "Use WIDTHxHEIGHT with sides up to {MAX_SIDE} and at most {MAX_PIXELS} pixels"
        )),
    }
}

pub(crate) fn parse_color(value: &str) -> std::result::Result<[u8; 3], String> {
    let hex = value.strip_prefix('#').unwrap_or(value);
    if hex.len() != 6 || !hex.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("Use a six-digit hex color such as 000000".into());
    }
    let channel = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|e| e.to_string());
    Ok([channel(0)?, channel(2)?, channel(4)?])
}

/// Read a bounded PNG file without modifying it.
pub(crate) fn read_source(path: &Path) -> Result<Vec<u8>> {
    let metadata = fs::metadata(path).map_err(|error| {
        reject(
            "image_unreadable",
            format!("Cannot read the image ({error})"),
        )
    })?;
    if !metadata.is_file() {
        return Err(reject("image_unreadable", "The image path is not a file"));
    }
    if metadata.len() > MAX_FILE_BYTES {
        return Err(reject(
            "image_too_large",
            format!("The image exceeds {MAX_FILE_BYTES} bytes"),
        ));
    }
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(MAX_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(reject(
            "image_too_large",
            format!("The image exceeds {MAX_FILE_BYTES} bytes"),
        ));
    }
    Ok(bytes)
}

pub(crate) fn normalize(source: &[u8], layout: Layout) -> Result<Prepared> {
    if !source.starts_with(&[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n']) {
        return Err(reject("image_not_png", "Only PNG images are supported"));
    }
    let invalid = |error: png::DecodingError| {
        reject(
            "image_invalid",
            format!("The PNG could not be decoded ({error})"),
        )
    };
    let mut decoder = png::Decoder::new_with_limits(
        std::io::Cursor::new(source),
        png::Limits {
            bytes: 256 * 1024 * 1024,
        },
    );
    decoder.set_transformations(Transformations::EXPAND | Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(invalid)?;
    let info = reader.info();
    let (width, height) = (info.width, info.height);
    if width > MAX_SIDE || height > MAX_SIDE || u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err(reject(
            "image_too_large",
            format!(
                "Decoded size {width}x{height} exceeds {MAX_SIDE} per side or {MAX_PIXELS} pixels"
            ),
        ));
    }
    if info.animation_control.is_some() {
        return Err(reject(
            "image_animated",
            "Animated PNG is not a single still",
        ));
    }
    if info.srgb.is_none() && (info.icc_profile.is_some() || info.chrm_chunk.is_some()) {
        return Err(reject(
            "image_color_unsupported",
            "The PNG carries a color profile without an sRGB declaration. Convert it to sRGB and remove the profile first.",
        ));
    }
    if let Some(gamma) = info.gama_chunk
        && info.srgb.is_none()
        && !(44000..=47000).contains(&gamma.into_scaled())
    {
        return Err(reject(
            "image_color_unsupported",
            "The PNG declares a non-sRGB gamma. Convert it to sRGB before submission.",
        ));
    }
    let mut transforms = Vec::new();
    let mut dropped = Vec::new();
    for (present, name) in [
        (info.icc_profile.is_some(), "iCCP"),
        (info.srgb.is_some(), "sRGB"),
        (info.gama_chunk.is_some(), "gAMA"),
        (info.chrm_chunk.is_some(), "cHRM"),
    ] {
        if present {
            dropped.push(name);
        }
    }
    match info.bit_depth {
        BitDepth::Sixteen => transforms.push(json!({"op": "bit_depth_16_to_8"})),
        BitDepth::Eight => {}
        _ if info.color_type != ColorType::Indexed => {
            transforms.push(json!({"op": "expand_low_bit_depth"}))
        }
        _ => {}
    }
    match info.color_type {
        ColorType::Indexed => transforms.push(json!({"op": "palette_to_rgb"})),
        ColorType::Grayscale | ColorType::GrayscaleAlpha => {
            transforms.push(json!({"op": "gray_to_rgb"}))
        }
        _ => {}
    }
    let mut buffer = vec![
        0;
        reader.output_buffer_size().ok_or_else(|| reject(
            "image_too_large",
            "Decoded image is too large"
        ))?
    ];
    let frame = reader.next_frame(&mut buffer).map_err(invalid)?;
    reader.finish().map_err(invalid)?;
    let channels = match frame.color_type {
        ColorType::Grayscale => 1,
        ColorType::GrayscaleAlpha => 2,
        ColorType::Rgb => 3,
        ColorType::Rgba => 4,
        ColorType::Indexed => return Err(reject("image_invalid", "Palette was not expanded")),
    };
    if frame.bit_depth != BitDepth::Eight {
        return Err(reject("image_invalid", "Unexpected decoded bit depth"));
    }
    let pixels = (width as usize) * (height as usize);
    let mut rgb = Vec::with_capacity(pixels * 3);
    let mut translucent = false;
    for y in 0..height as usize {
        let row = &buffer[y * frame.line_size..][..width as usize * channels];
        for px in row.chunks_exact(channels) {
            let (color, alpha) = match channels {
                1 => ([px[0]; 3], 255),
                2 => ([px[0]; 3], px[1]),
                3 => ([px[0], px[1], px[2]], 255),
                _ => ([px[0], px[1], px[2]], px[3]),
            };
            if alpha == 255 {
                rgb.extend_from_slice(&color);
                continue;
            }
            translucent = true;
            let Some(background) = layout.background else {
                return Err(reject(
                    "image_alpha_requires_background",
                    "The PNG has transparent pixels. Pass --background to composite them explicitly.",
                ));
            };
            let a = u16::from(alpha);
            for (c, b) in color.iter().zip(background) {
                let mixed = (u16::from(*c) * a + u16::from(b) * (255 - a) + 127) / 255;
                rgb.push(mixed as u8);
            }
        }
    }
    let hex = |c: [u8; 3]| format!("{:02x}{:02x}{:02x}", c[0], c[1], c[2]);
    if translucent {
        transforms.push(json!({"op": "alpha_composite", "background": hex(layout.background.unwrap_or_default())}));
    } else if channels == 2 || channels == 4 {
        transforms.push(json!({"op": "drop_opaque_alpha"}));
    }
    let (mut out_w, mut out_h) = (width, height);
    if let Some((target_w, target_h)) = layout.pad_to
        && (target_w, target_h) != (width, height)
    {
        if target_w < width || target_h < height {
            return Err(reject(
                "image_exceeds_target",
                format!(
                    "The {width}x{height} image does not fit {target_w}x{target_h}. FoxVid never crops or scales artwork."
                ),
            ));
        }
        let Some(background) = layout.background else {
            return Err(reject(
                "image_padding_requires_background",
                "Padding needs an explicit --background color",
            ));
        };
        let (left, top) = ((target_w - width) / 2, (target_h - height) / 2);
        let mut padded = Vec::with_capacity(target_w as usize * target_h as usize * 3);
        for y in 0..target_h {
            for x in 0..target_w {
                if (left..left + width).contains(&x) && (top..top + height).contains(&y) {
                    let i = (((y - top) * width + (x - left)) * 3) as usize;
                    padded.extend_from_slice(&rgb[i..i + 3]);
                } else {
                    padded.extend_from_slice(&background);
                }
            }
        }
        rgb = padded;
        transforms.push(json!({"op": "pad", "left": left, "top": top,
            "right": target_w - width - left, "bottom": target_h - height - top,
            "background": hex(background)}));
        (out_w, out_h) = (target_w, target_h);
    }
    let mut png = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png, out_w, out_h);
        encoder.set_color(ColorType::Rgb);
        encoder.set_depth(BitDepth::Eight);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&rgb)?;
        writer.finish()?;
    }
    let frame = json!({
        "index": 0, "file": FRAME_FILE, "width": out_w, "height": out_h,
        "source_width": width, "source_height": height,
        "bytes": png.len(), "sha256": sha256_hex(&png),
        "transforms": transforms, "dropped_color_metadata": dropped,
    });
    Ok(Prepared { png, frame })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Encode a test PNG, optionally with a text chunk.
    pub(crate) fn encode(
        width: u32,
        height: u32,
        color: ColorType,
        depth: BitDepth,
        data: &[u8],
        text: bool,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(color);
        encoder.set_depth(depth);
        if text {
            encoder
                .add_text_chunk("Author".into(), "private-artist".into())
                .unwrap();
        }
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(data).unwrap();
        writer.finish().unwrap();
        out
    }

    fn code(error: Box<dyn std::error::Error>) -> &'static str {
        error.downcast::<JobError>().unwrap().code
    }

    fn decode(png: &[u8]) -> (png::OutputInfo, Vec<u8>, bool) {
        let decoder = png::Decoder::new(std::io::Cursor::new(png));
        let mut reader = decoder.read_info().unwrap();
        let has_text = !reader.info().uncompressed_latin1_text.is_empty()
            || !reader.info().compressed_latin1_text.is_empty()
            || !reader.info().utf8_text.is_empty();
        let mut buf = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        buf.truncate(info.buffer_size());
        (info, buf, has_text)
    }

    #[test]
    fn rgb_input_keeps_pixels_and_strips_metadata() {
        let pixels: Vec<u8> = (0..4 * 3 * 3).map(|v| v as u8).collect();
        let source = encode(4, 3, ColorType::Rgb, BitDepth::Eight, &pixels, true);
        let prepared = normalize(&source, Layout::default()).unwrap();
        let (info, decoded, has_text) = decode(&prepared.png);
        assert_eq!(
            (info.width, info.height, info.color_type),
            (4, 3, ColorType::Rgb)
        );
        assert_eq!(decoded, pixels);
        assert!(!has_text);
        assert!(!prepared.png.windows(14).any(|w| w == b"private-artist"));
        assert_eq!(prepared.frame["sha256"], sha256_hex(&prepared.png));
        assert_eq!(prepared.frame["transforms"], json!([]));
        // Deterministic output for identical input.
        assert_eq!(
            normalize(&source, Layout::default()).unwrap().png,
            prepared.png
        );
    }

    #[test]
    fn non_srgb_gamma_is_rejected_and_srgb_is_recorded() {
        let encode_with = |gamma: Option<u32>, srgb: bool| {
            let mut out = Vec::new();
            let mut encoder = png::Encoder::new(&mut out, 1, 1);
            encoder.set_color(ColorType::Rgb);
            if let Some(gamma) = gamma {
                encoder.set_source_gamma(png::ScaledFloat::from_scaled(gamma));
            }
            if srgb {
                encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
            }
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&[1, 2, 3]).unwrap();
            writer.finish().unwrap();
            out
        };
        assert_eq!(
            code(
                normalize(&encode_with(Some(100_000), false), Layout::default())
                    .err()
                    .unwrap()
            ),
            "image_color_unsupported"
        );
        let prepared = normalize(&encode_with(None, true), Layout::default()).unwrap();
        assert!(
            prepared.frame["dropped_color_metadata"]
                .as_array()
                .unwrap()
                .contains(&json!("sRGB"))
        );
    }

    #[test]
    fn known_sha256_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn gray_palette_and_sixteen_bit_inputs_become_rgb8() {
        let gray = encode(
            2,
            1,
            ColorType::Grayscale,
            BitDepth::Eight,
            &[10, 200],
            false,
        );
        let (_, pixels, _) = decode(&normalize(&gray, Layout::default()).unwrap().png);
        assert_eq!(pixels, [10, 10, 10, 200, 200, 200]);
        let deep = encode(
            1,
            1,
            ColorType::Rgb,
            BitDepth::Sixteen,
            &[1, 2, 3, 4, 5, 6],
            false,
        );
        let prepared = normalize(&deep, Layout::default()).unwrap();
        assert_eq!(prepared.frame["transforms"][0]["op"], "bit_depth_16_to_8");
        assert_eq!(decode(&prepared.png).1, [1, 3, 5]);
    }

    #[test]
    fn alpha_requires_explicit_background() {
        let opaque = encode(
            1,
            1,
            ColorType::Rgba,
            BitDepth::Eight,
            &[9, 8, 7, 255],
            false,
        );
        let prepared = normalize(&opaque, Layout::default()).unwrap();
        assert_eq!(prepared.frame["transforms"][0]["op"], "drop_opaque_alpha");
        let clear = encode(
            1,
            1,
            ColorType::Rgba,
            BitDepth::Eight,
            &[255, 0, 0, 0],
            false,
        );
        assert_eq!(
            code(normalize(&clear, Layout::default()).err().unwrap()),
            "image_alpha_requires_background"
        );
        let layout = Layout {
            background: Some([0, 0, 255]),
            ..Layout::default()
        };
        assert_eq!(
            decode(&normalize(&clear, layout).unwrap().png).1,
            [0, 0, 255]
        );
    }

    #[test]
    fn padding_is_explicit_and_never_crops() {
        let source = encode(2, 2, ColorType::Rgb, BitDepth::Eight, &[255; 12], false);
        let mut layout = Layout {
            pad_to: Some((4, 2)),
            background: None,
        };
        assert_eq!(
            code(normalize(&source, layout).err().unwrap()),
            "image_padding_requires_background"
        );
        layout.background = Some([0, 0, 0]);
        let prepared = normalize(&source, layout).unwrap();
        let (info, pixels, _) = decode(&prepared.png);
        assert_eq!((info.width, info.height), (4, 2));
        assert_eq!(
            &pixels[..12],
            &[0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0]
        );
        assert_eq!(prepared.frame["transforms"][0]["left"], 1);
        layout.pad_to = Some((1, 2));
        assert_eq!(
            code(normalize(&source, layout).err().unwrap()),
            "image_exceeds_target"
        );
    }

    #[test]
    fn malformed_truncated_and_oversized_inputs_are_rejected() {
        assert_eq!(
            code(normalize(b"GIF89a", Layout::default()).err().unwrap()),
            "image_not_png"
        );
        let source = encode(8, 8, ColorType::Rgb, BitDepth::Eight, &[7; 192], false);
        for cut in [20, 40, source.len() - 13] {
            assert_eq!(
                code(normalize(&source[..cut], Layout::default()).err().unwrap()),
                "image_invalid",
                "cut {cut}"
            );
        }
        let mut corrupt = source.clone();
        let idat = corrupt.windows(4).position(|w| w == b"IDAT").unwrap();
        corrupt[idat + 6] ^= 0xff;
        assert_eq!(
            code(normalize(&corrupt, Layout::default()).err().unwrap()),
            "image_invalid"
        );
        // A header that claims a huge image is rejected before pixel allocation.
        let mut huge = source.clone();
        huge[16..20].copy_from_slice(&5000u32.to_be_bytes());
        let crc = crc32(&huge[12..29]);
        huge[29..33].copy_from_slice(&crc.to_be_bytes());
        assert_eq!(
            code(normalize(&huge, Layout::default()).err().unwrap()),
            "image_too_large"
        );
        assert!(parse_size("4096x4096").is_err());
        assert_eq!(parse_size("576x384"), Ok((576, 384)));
        assert_eq!(parse_color("#00ff10"), Ok([0, 255, 16]));
    }

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = !0u32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
}
